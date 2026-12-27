import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints, ValidationError, field_validator

from claims_workflow.tool_contracts import (Block, ParsedOutput, DocumentOutput, SplitOutput, LinkOutput,
                                            FactOutput, IndexOutput, Validated)
from claims_workflow.contracts import Contract, IntakeResult, RunInput
from claims_workflow.tools.contract_chunks import build_contract_chunks
from claims_workflow.tools.general_terms import partition_contract_lines, select_general_terms, text_digest
from claims_workflow.tools.contract_structure import (
    CLEANING_VERSION, HEADING, NUMBER, attachment_filename, canonical_heading, clean_contract_lines, is_scan_watermark,
)


class ToolFailure(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Parsed(Contract):
    document_id: str
    blocks: tuple[Block, ...]
    gaps: tuple[str, ...] = ()
    parser_version: str | None = None
    total_pages: int | None = None
    missing_pages: tuple[int, ...] = ()
    low_confidence_pages: tuple[int, ...] = ()


class Fact(Contract):
    section: Literal["背景", "起因", "经过", "争议", "诉求"]
    speaker: Literal["承包方陈述", "承包方转述的相对方主张", "己方陈述", "己方转述的对方主张"]
    quote: str = Field(min_length=1)
    summary: str = Field(min_length=1)


TERM_CHARACTERS = r"[\p{Han}A-Za-z0-9·（）()]"
Keyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=24,
                                          pattern=rf"^{TERM_CHARACTERS}+$")]
ResponsibilityKeyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=24,
                                                         pattern=rf"^{TERM_CHARACTERS}+(?:责任|义务)$")]
ObligationKeyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=24,
                                                     pattern=rf"^{TERM_CHARACTERS}+(?:义务|程序)$")]


class EventResponsibility(Contract):
    event_keyword: Keyword = Field(description="中立事件名称，主体分别放在双方字段中。")
    employer_responsibility_keyword: ResponsibilityKeyword
    contractor_obligation_keyword: ObligationKeyword
    quote: str = Field(min_length=1)
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]

    @field_validator("event_keyword", "employer_responsibility_keyword", "contractor_obligation_keyword")
    @classmethod
    def keep_roles_in_their_fields(cls, value: str) -> str:
        if re.search(r"发包(?:人|方)|承包(?:人|方)|我方|对方", value):
            raise ValueError("关键词只保留事件或义务术语，主体由字段及原文确定。")
        return value


class DocumentArgs(Contract):
    document_ids: tuple[str, ...] = Field(min_length=1, max_length=10)


class ArtifactArgs(Contract):
    ref: str


class SplitArgs(ArtifactArgs):
    contract_document_ids: tuple[str, ...] = Field(min_length=1, max_length=10)


class ReadArgs(ArtifactArgs):
    document_id: str
    offset: int = Field(default=0, ge=0)


class FactsArgs(Contract):
    facts: tuple[Fact, ...] = Field(min_length=1)
    event_responsibilities: tuple[EventResponsibility, ...]


class ValidateArgs(Contract):
    result: IntakeResult


@dataclass(frozen=True)
class ToolContext:
    claim: RunInput
    intake_dir: Path
    artifact_dir: Path

    def document(self, document_id: str) -> Path:
        if document_id not in self.claim.document_ids:
            raise ToolFailure("access_denied", "文件不在本事项提交范围内。")
        try:
            matter = UUID(self.claim.matter_id).hex
            document = UUID(document_id).hex
        except ValueError as error:
            raise ToolFailure("invalid_document", "事项或文件 ID 无效。") from error
        folder = self.intake_dir / matter
        paths = [path for path in folder.glob(f"{document}.*") if path.is_file()]
        if len(paths) != 1:
            raise ToolFailure("missing_document", "找不到对应的唯一原件。")
        return paths[0]

    @property
    def scope(self) -> Path:
        # Older receipts implicitly identified the contractor as claimant.
        version = sha256(self.claim.scope_json().encode()).hexdigest()
        return self.artifact_dir / version

    def save(self, kind: str, data) -> str:
        content = json.dumps(data, ensure_ascii=False, sort_keys=True)
        ref = f"{kind}-{sha256(content.encode()).hexdigest()}"
        directory = self.scope
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as temporary:
            path = Path(temporary.name)
            temporary.write(content)
        try:
            path.replace(directory / f"{ref}.json")
        finally:
            path.unlink(missing_ok=True)
        return ref

    def load(self, ref: str, kind: str):
        if not re.fullmatch(rf"{kind}-[0-9a-f]{{64}}", ref):
            raise ToolFailure("invalid_reference", f"需要本事项的 {kind} 产物引用。")
        path = self.scope / f"{ref}.json"
        if not path.is_file():
            raise ToolFailure("unknown_reference", "产物不属于当前输入版本或尚未生成。")
        return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Tool:
    description: str
    arguments: type[BaseModel]
    execute: Callable
    output: type[BaseModel]


class ToolRegistry:
    def __init__(self, tools: dict[str, Tool]):
        self._tools = dict(tools)

    def output_schemas(self):
        return {name: tool.output.model_json_schema(mode="serialization") for name, tool in self._tools.items()}

    def schemas(self) -> dict:
        return {name: {"description": tool.description, "parameters": tool.arguments.model_json_schema()}
                for name, tool in self._tools.items()}

    def invoke(self, name: str, arguments: dict, context: ToolContext) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolFailure("tool_not_allowed", "工具不在当前智能体的白名单中。")
        try:
            validated = tool.arguments.model_validate_json(json.dumps(arguments))
        except ValidationError as error:
            details = "; ".join(f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
                                for item in error.errors(include_input=False))
            raise ToolFailure("invalid_arguments", details) from error
        result = tool.execute(context, validated)
        try:
            checked = tool.output.model_validate_json(json.dumps(result, allow_nan=False))
            return checked.model_dump(mode="json", exclude_unset=True)
        except (ValueError, TypeError) as error:
            raise ToolFailure("invalid_tool_output", f"{name} 返回值不符合 {tool.output.__name__}。") from error


REFERENCE = re.compile(rf"第\s*{NUMBER}\s*[条款]|本条|前述条款|附件\s*[\w一二三四五六七八九十]*")
NUMBERED_REFERENCE_LINE = re.compile(r"^\s*\d+(?:[.．]\d+)+\s*[条款项]\s*[〔【（(]")
CONTRACT_ARTICLE = re.compile(r"^(\d{1,2})[.．]\s+[^\d\s]")


def _article_number(heading: str) -> int | None:
    match = re.fullmatch(rf"第({NUMBER})条", heading)
    if not match:
        return None
    raw = match[1]
    if raw.isdecimal():
        return int(raw)
    digits = dict(zip("零一二三四五六七八九", range(10))) | {"〇": 0, "两": 2}
    total, digit = 0, 0
    for character in raw:
        if character in digits:
            digit = digits[character]
        elif character in "十百千":
            total += (digit or 1) * {"十": 10, "百": 100, "千": 1000}[character]
            digit = 0
        else:
            return None
    return total + digit


def build_frontend_tools(parser, indexer=None, *, reuse_general_terms: bool = True) -> ToolRegistry:
    def parse_document(context: ToolContext, args: DocumentArgs):
        parsed = []
        gaps = []
        for document_id in dict.fromkeys(args.document_ids):
            path = context.document(document_id)
            try:
                document = parser(path, document_id)
            except ToolFailure as error:
                gaps.append(f"{document_id}: {error}")
                continue
            parsed.append(document.model_dump(mode="json"))
            gaps.extend(document.gaps)
        return {"ref": context.save("parsed", parsed), "documents": [
            {"id": document["document_id"], "blocks": len(document["blocks"]),
             "clause_headings": sum(bool(HEADING.match(line)) for block in document["blocks"]
                                     for line in block["text"].splitlines()),
             "preview": "\n".join(block["text"] for block in document["blocks"][:4])[:900]}
            for document in parsed], "gaps": gaps}

    def read_document(context: ToolContext, args: ReadArgs):
        for document in context.load(args.ref, "parsed"):
            if document["document_id"] == args.document_id:
                return {"blocks": [dict(block, text=block["text"][:1500])
                                   for block in document["blocks"][args.offset:args.offset + 5]],
                        "total_blocks": len(document["blocks"])}
        raise ToolFailure("unknown_document", "解析产物中没有此附件。")

    def split_clauses(context: ToolContext, args: SplitArgs):
        clauses = []
        gaps = []
        cleaning = {}
        page_coverage = []
        documents = {document["document_id"]: document for document in context.load(args.ref, "parsed")}
        if not set(args.contract_document_ids) <= documents.keys():
            raise ToolFailure("unknown_document", "指定合同不在该解析产物中。")
        sections = {}
        general_sections = {}
        selected = set(args.contract_document_ids)
        receipt = context.artifact_dir.parent / "receipt.json"
        names = {doc["id"]: doc["filename"] for doc in
                 json.loads(receipt.read_text("utf-8-sig")).get("documents", [])} if receipt.is_file() else {}
        for document_id in dict.fromkeys((*args.contract_document_ids, *documents)):
            document = documents[document_id]
            if attachment_filename(names.get(document_id, "")):
                cleaning[document_id] = {"attachment_file": 1}
                continue
            lines, audit = clean_contract_lines(document["blocks"])
            partitioned = list(partition_contract_lines(lines))
            if document_id not in selected:
                # A separately uploaded general-terms document must take part
                # in comparison even if the tool call selected only the main contract.
                headings = [part for _, _, part, new_part in partitioned if new_part]
                if headings != ["general"]:
                    continue
            page_coverage.append({"document_id": document_id, "total_pages": document.get("total_pages"),
                                  "missing_pages": document.get("missing_pages", []),
                                  "low_confidence_pages": document.get("low_confidence_pages", [])})
            cleaning[document_id] = audit
            sections[document_id] = partitioned
            for line, _, part, new_part in sections[document_id]:
                if part == "general":
                    general = general_sections.setdefault(document_id, [])
                    if new_part or not general:
                        general.append([])
                    if not new_part:
                        general[-1].append(line)

        parts = {part for lines in sections.values() for _, _, part, _ in lines}
        try:
            general_terms = select_general_terms(context.intake_dir, general_sections, parts, page_coverage) if (
                reuse_general_terms) else {"mode": "project"}
        except (KeyError, OSError, TypeError, ValueError):
            general_terms = {"mode": "project" if general_sections else "unbound"}
            gaps.append("默认通用条款库不可读，保留本事项合同正文及其已有条款。")
        for document_id, lines in sections.items():
            current = None
            parents: list[tuple[int, int]] = []
            next_article = 1
            for position, (line, source, part, new_part) in enumerate(lines):
                if part == "general" and general_terms.get("version"):
                    continue
                if part == "attachment":
                    break
                section_kind = "body"
                if new_part and part in {"general", "special"}:
                    next_article = 1
                heading = None if NUMBERED_REFERENCE_LINE.match(line) else HEADING.match(canonical_heading(line))
                article_heading = CONTRACT_ARTICLE.match(line) if part in {"general", "special"} else None
                article_number = None
                if article_heading:
                    number_part = int(article_heading[1])
                    # A missing heading must not prevent later chapters from restoring the tree.
                    # On a jump, require a matching numbered subsection before the next heading.
                    if number_part == next_article or (part == "special" and number_part > next_article and any(
                        re.match(rf"^{number_part}\s*[.．]\s*\d", following)
                        for following, _, following_part, _ in lines[position + 1:position + 5] if following_part == part
                    )):
                        article_number = number_part
                if article_number is not None:
                    next_article = article_number + 1
                section_change = new_part or (current is not None and current["contract_part"] != part)
                if section_change:
                    parents.clear()
                if heading or current is None or section_change:
                    number = re.sub(r"\s+", "", heading[1]).replace("．", ".") if heading else ""
                    level = {"编": 1, "分": 1, "章": 2, "节": 3, "条": 3, "款": 4, "项": 5}.get(number[-1:], 3)
                    if number.startswith(("通用", "专用", "附件")) or section_change:
                        level = 1
                    if number and number[0].isdigit():
                        if number.endswith((".", "．")):
                            level = 4
                        else:
                            level = 2 + number.count(".")
                            article = int(number.split(".", 1)[0])
                            if any(_article_number(clauses[ordinal - 1]["number"]) == article
                                   for _, ordinal in parents):
                                level += 1
                    elif number.startswith(("（", "(")):
                        level = next((depth + 1 for depth, ordinal in reversed(parents)
                                      if not clauses[ordinal - 1]["number"].startswith(("（", "("))), 5)
                    if article_number is not None:
                        level = 2
                    if (not section_change and not number.endswith(("编", "分", "章", "节"))
                            and not number.startswith(("（", "("))
                            and any(clauses[ordinal - 1]["number"].endswith("节") for _, ordinal in parents)):
                        level = max(level + 1, 4)
                    while parents and parents[-1][0] >= level:
                        parents.pop()
                    current = {"document_id": document_id, "ordinal": len(clauses) + 1,
                               "number": number, "level": level, "parent": parents[-1][1] if parents else None,
                               "lines": [], "source": [], "line_sources": [], "section_kind": section_kind,
                               "contract_part": part, "article_number": article_number}
                    clauses.append(current)
                    if number:
                        parents.append((level, current["ordinal"]))
                current["lines"].append(line)
                current["line_sources"].append(source)
                if not current["source"] or current["source"][-1] != source:
                    current["source"].append(source)
        clauses_ref = context.save("clauses", clauses)
        pack = build_contract_chunks(clauses)
        reused_documents = list(general_sections) if general_terms["mode"] == "matched" else []
        cleanup_summary = {
            "excluded_attachment_lines": sum(item.get("attachment_lines", 0) for item in cleaning.values()),
            "excluded_attachment_files": sum(item.get("attachment_file", 0) for item in cleaning.values()),
            "removed_watermark_count": sum(item.get("scan_watermark", 0) for item in cleaning.values()),
            "suspected_watermark_count": sum(item.get("suspected_watermark", 0) for item in cleaning.values()),
        }
        if cleanup_summary["suspected_watermark_count"]:
            gaps.append(f"检测到 {cleanup_summary['suspected_watermark_count']} 处疑似扫描水印，已保留待复核。")
        chunks_ref = context.save("chunks", {"clauses_ref": clauses_ref, "cleaning": cleaning,
                                             "cleaning_version": CLEANING_VERSION, "cleanup_summary": cleanup_summary,
                                             "page_coverage": page_coverage, "general_terms": general_terms,
                                             "reused_general_documents": reused_documents,
                                             "general_text_digests": [text_digest(lines) for sections in general_sections.values()
                                                                      for lines in sections], **pack})
        return {"ref": clauses_ref, "chunks_ref": chunks_ref, "clauses": len(clauses),
                "parent_count": len(pack["parents"]), "child_count": len(pack["children"]),
                "general_terms": general_terms, "cleanup_summary": cleanup_summary, "gaps": gaps}

    def link_references(context: ToolContext, args: ArtifactArgs):
        clauses = context.load(args.ref, "clauses")
        lookup = {}
        for clause in clauses:
            lookup.setdefault((clause["document_id"], clause["number"]), []).append(clause["ordinal"])
        links = []
        for clause in clauses:
            body = "\n".join(clause["lines"])
            if clause["number"]:
                body = HEADING.sub("", body, count=1)
            for ref in dict.fromkeys(REFERENCE.findall(body)):
                if ref == "本条":
                    targets = [clause["ordinal"]]
                else:
                    targets = lookup.get((clause["document_id"], re.sub(r"\s+", "", ref)), [])
                links.append({"source": clause["ordinal"], "mention": ref, "candidates": targets})
        return {"ref": context.save("links", {"clauses_ref": args.ref, "links": links}),
                "unresolved": sum(not link["candidates"] for link in links)}

    def extract_facts(context: ToolContext, args: FactsArgs):
        def locate(quote: str):
            start = context.claim.statement.find(quote)
            if start < 0:
                raise ToolFailure("quote_mismatch", "引用必须逐字对应用户事由。")
            if context.claim.statement.find(quote, start + 1) >= 0:
                raise ToolFailure("ambiguous_quote", "引用重复出现，请提供更长的原文片段。")
            return {"start": start, "end": start + len(quote)}

        facts = [{**fact.model_dump(mode="json"), **locate(fact.quote)} for fact in args.facts]
        records = []
        seen = set()
        for item in args.event_responsibilities:
            keywords = {item.event_keyword, item.employer_responsibility_keyword, item.contractor_obligation_keyword}
            if len(keywords) != 3 or seen.intersection(keywords):
                raise ToolFailure("duplicate_keyword", "每组须有三个不同的术语，各组之间不得用重复术语凑数。")
            seen.update(keywords)
            location = locate(item.quote)
            identity = f"{context.scope.name}:{location['start']}:{location['end']}:{item.event_keyword}"
            records.append({**item.model_dump(mode="json"), **location, "status": "待核",
                            "event_id": "ev-" + sha256(identity.encode()).hexdigest()[:16]})
        gaps = [] if len(records) >= 5 else [f"仅整理出 {len(records)} 组有原文支持的事件线索，未达到五组、十五个关键词的验收标准。"]
        return {
            "ref": context.save("matter", {"facts": facts, "event_responsibilities": records}),
            "facts": len(facts), "event_count": len(records), "keyword_count": len(seen), "gaps": gaps,
        }

    def embed_and_index(context: ToolContext, args: ArtifactArgs):
        chunks = context.load(args.ref, "chunks")
        general_terms = chunks.get("general_terms", {})
        if any(row.get("contract_part") == "attachment" or row.get("section_kind") == "attachment"
               for group in ("parents", "children") for row in chunks.get(group, ())):
            raise ToolFailure("attachment_in_chunks", "旧切块含合同附件，请重新执行 split_clauses。")
        if not chunks["children"] and not general_terms.get("version"):
            raise ToolFailure("empty_clauses", "没有可建立索引的条款。")
        if indexer is None:
            raise ToolFailure("tool_unavailable", "向量和关键词索引服务尚未配置。")
        if any(is_scan_watermark(line) for child in chunks["children"] for line in child["text"].splitlines()):
            raise ToolFailure("stale_contract_cleanup", "条款块仍含可识别扫描水印，请先重新执行条款切分。")
        if chunks["children"]:
            index = indexer(context, args.ref, chunks)
        else:
            index = {"key": f"{context.scope.name}:{args.ref}:none", "dense_variant": "none", "empty_project": True}
        ref = context.save("snapshot", {"clauses_ref": chunks["clauses_ref"], "chunks_ref": args.ref,
                                        "parent_count": len(chunks["parents"]), "child_count": len(chunks["children"]),
                                        "page_coverage": chunks.get("page_coverage", []),
                                        "general_terms": general_terms,
                                        "reused_general_documents": chunks.get("reused_general_documents", []),
                                        "chunk_version": chunks["version"],
                                        "cleaning_version": chunks.get("cleaning_version"), **index})
        return {"ref": ref, "parent_count": len(chunks["parents"]), "child_count": len(chunks["children"])}

    def validate_schema(context: ToolContext, args: ValidateArgs):
        result = args.result
        for ref, kind in ((result.matter_ref, "matter"), (result.parsed_ref, "parsed"),
                          (result.clauses_ref, "clauses"), (result.chunks_ref, "chunks"), (result.links_ref, "links"),
                          (result.contract_snapshot_ref, "snapshot")):
            if ref:
                data = context.load(ref, kind)
                if kind in {"chunks", "links", "snapshot"} and data["clauses_ref"] != result.clauses_ref:
                    raise ToolFailure("inconsistent_references", "互引与索引必须指向同一份条款产物。")
                if kind == "snapshot" and data["chunks_ref"] != result.chunks_ref:
                    raise ToolFailure("inconsistent_references", "索引快照与本次父子块引用不一致。")
        if not args.result.gaps and not (args.result.matter_ref and args.result.contract_snapshot_ref):
            raise ToolFailure("missing_artifact", "缺少事实或合同快照，请登记具体缺口。")
        return {"valid": True}

    return ToolRegistry({
        "parse_document": Tool("解析选定附件，返回原文块的产物引用及缺口。", DocumentArgs, parse_document, ParsedOutput),
        "read_document": Tool("从 parsed 产物读取指定附件的一小段原文。", ReadArgs, read_document, DocumentOutput),
        "split_clauses": Tool("清理目录、页码和可识别水印，按条号建树并返回清理统计。", SplitArgs, split_clauses, SplitOutput),
        "link_references": Tool("根据 clauses 引用识别条款互引和未解析引用。", ArtifactArgs, link_references, LinkOutput),
        "extract_facts": Tool("验证并保存事实及至少五组事件、发包方责任、承包方义务关键词。", FactsArgs, extract_facts, FactOutput),
        "embed_and_index": Tool("用本地稠密模型和 BM25 将合同子块写入索引，发布父子块快照。", ArtifactArgs, embed_and_index, IndexOutput),
        "validate_schema": Tool("检查前台交付的引用、快照和缺口。", ValidateArgs, validate_schema, Validated),
    })
