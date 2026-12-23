import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from claims_workflow.clause_contracts import ClauseConflict, ClauseContext, ClauseEvidence, ClauseHit, ClauseReference, ClauseSource
from claims_workflow.tools.frontend_tools import HEADING, REFERENCE, ToolFailure, _article_number
from claims_workflow.tools.general_terms import load_version


DECIMAL = r"\d+(?:[.．]\d+)+"
NUMBER_REFERENCE = re.compile(rf"第\s*{DECIMAL}\s*[条款项]?|(?:见|按|依据|参照|依照)\s*(?:(?:通用|专用)(?:合同)?条款\s*|本合同\s*)?({DECIMAL})")
QUALIFIED_NUMBER = re.compile(rf"(通用|专用)(?:合同)?条款\s*(第\s*(?:{DECIMAL}|[零〇一二三四五六七八九十百千两\d]+)\s*[条款项]?|{DECIMAL}|\d+[.．])")
INLINE_REFERENCE = re.compile(rf"({DECIMAL})\s*[条款项]\s*[〔【（(]")
ATTACHMENT = re.compile(r"附件\s*[一二三四五六七八九十\dA-Za-z]+")
PRIORITY = re.compile(r"(?:文件|合同|条款|协议).{0,30}(?:优先顺序|解释顺序|效力顺序|先后顺序|为准|优先适用)")
OVERRIDE = re.compile(r"修改|变更|替代|取代|不一致.{0,15}为准")
SAME_GENERAL_CLAUSE = re.compile(r"(?:(?:执行|适用)通用(?:合同)?条款|按通用(?:合同)?条款执行)\s*(?:[。；，;.，]|$)",
                                 re.MULTILINE)
SENTENCE_END = re.compile(r"[。；！？]$")
MAX_EVIDENCE_CHARS = 400
PATH_SEPARATOR = re.compile(r"\s*(?:→|＞|>|／|/)\s*")
PATH_NUMBER = re.compile(rf"^\s*(第\s*(?:{DECIMAL}|[零〇一二三四五六七八九十百千两\d]+)\s*[章节条款项]|"
                         rf"{DECIMAL}|\d+[.．](?=\s|$)|\d+(?=\s|$))")


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).casefold()


def normalized_number(text: str) -> str:
    value = normalized_text(text)
    if match := re.fullmatch(rf"(?:第)?({DECIMAL})(?:条|款|项)?", value):
        return ".".join(str(int(part)) for part in match[1].split("."))
    if value.startswith("第") and value.endswith(("章", "节", "条", "款", "项")):
        number = _article_number(value[:-1] + "条")
        if number is not None:
            return f"第{number}{value[-1]}"
    return value


def path_number(label: str) -> tuple[str, str] | None:
    match = PATH_NUMBER.match(unicodedata.normalize("NFKC", label))
    if not match:
        return None
    token = normalized_text(match[1])
    key = re.sub(r"^第|[章节条款项.]$", "", token)
    if key.isdecimal() or re.fullmatch(DECIMAL, key):
        address = ".".join(str(int(part)) for part in key.split("."))
    elif token.startswith("第"):
        article = _article_number(f"第{key}条")
        if article is None:
            return None
        address = str(article)
    else:
        return None
    lookup = address
    if "." not in address:
        lookup = f"第{address}{token[-1] if token[-1] in '章节条款项' else '条'}"
    return address, lookup


def qualified_path(query: str) -> tuple[str, tuple[str, ...], str] | None:
    parts = PATH_SEPARATOR.split(query.strip())
    scope = re.fullmatch(r"(?:第[一二三123]部分\s*)?(通用|专用)(?:合同)?条款", parts[0])
    if scope is None or len(parts) < 3:
        return None
    parsed = [path_number(part) for part in parts[1:]]
    if any(part is None for part in parsed):
        return None
    return scope[1], tuple(item[0] for item in parsed), parsed[-1][1]


def reference_mentions(text: str) -> tuple[str, ...]:
    words = [match.group(0) for match in REFERENCE.finditer(text)
             if not match.group(0).startswith("附件")]
    words.extend(match[1] or match.group(0) for match in NUMBER_REFERENCE.finditer(text))
    words.extend(re.findall(r"第\s*[零〇一二三四五六七八九十百千两\d]+\s*[章节]", text))
    words.extend(match[2] for match in QUALIFIED_NUMBER.finditer(text))
    words.extend(match[1] for match in INLINE_REFERENCE.finditer(text))
    # Stop at common punctuation and connectors instead of consuming the rest of an OCR line.
    words.extend(match.group() for match in ATTACHMENT.finditer(text))
    return tuple(dict.fromkeys(words))


def _part(path: tuple[str, ...]) -> str | None:
    for title in path:
        match = re.search(r"(通用|专用)(?:合同)?条款", title)
        if match:
            return match[1]
    return None


def _clause_segments(clause: dict, clause_path: tuple[str, ...]):
    locations = clause.get("line_sources")
    parts = []
    sources = []

    def evidence():
        return ClauseEvidence(quote="\n".join(parts), clause_number=clause["number"], path=clause_path,
                              source=tuple(dict.fromkeys(sources)), article_number=clause.get("article_number"))

    for index, line in enumerate(clause["lines"]):
        records = [locations[index]] if locations else clause.get("source", ())
        origin = tuple(ClauseSource.model_validate_json(json.dumps(source)) for source in records)
        sentences = re.split(r"(?<=[。；！？])", line)
        for quote in (sentence[offset:offset + MAX_EVIDENCE_CHARS]
                      for sentence in sentences for offset in range(0, len(sentence), MAX_EVIDENCE_CHARS)):
            quote = quote.strip()
            if not quote:
                continue
            page = origin[0].page if origin else None
            previous_page = sources[-1].page if sources else None
            if parts and (page != previous_page or sum(map(len, parts)) + len(parts) + len(quote) > MAX_EVIDENCE_CHARS):
                yield evidence()
                parts, sources = [], []
            parts.append(quote)
            sources.extend(origin)
            if SENTENCE_END.search(quote):
                yield evidence()
                parts, sources = [], []
    if parts:
        yield evidence()


class ClauseRepository:
    def __init__(self, context, intake, documents: dict[str, str]):
        self.context = context
        self.manifest = context.load(intake.contract_snapshot_ref, "snapshot")
        chunks_ref = self.manifest["chunks_ref"]
        if (intake.chunks_ref != chunks_ref or intake.clauses_ref != self.manifest["clauses_ref"]
                or self.manifest["key"] != f"{context.scope.name}:{chunks_ref}:{self.manifest['dense_variant']}"):
            raise ToolFailure("snapshot_mismatch", "合同索引、条款和父子块的版本不一致。")
        pack = context.load(chunks_ref, "chunks")
        if pack["clauses_ref"] != intake.clauses_ref:
            raise ToolFailure("snapshot_mismatch", "父子块与条款的版本不一致。")
        self.clauses = context.load(intake.clauses_ref, "clauses")
        project_documents = {item["document_id"] for item in pack["parents"]}
        if project_documents - set(context.claim.document_ids):
            raise ToolFailure("snapshot_mismatch", "合同快照含本事项范围以外的文件。")
        self.general_terms = self.manifest.get("general_terms", {})
        if self.general_terms != pack.get("general_terms", {}):
            raise ToolFailure("snapshot_mismatch", "通用条款绑定与父子块版本不一致。")
        self.reused_documents = set(pack.get("reused_general_documents", ()))
        if (self.reused_documents != set(self.manifest.get("reused_general_documents", ()))
                or self.reused_documents - set(context.claim.document_ids)):
            raise ToolFailure("snapshot_mismatch", "复用通用条款的原件范围不一致。")
        parents = pack["parents"]
        children = pack["children"]
        nodes = list(pack.get("nodes", ()))
        self.shared_document = None
        self.gaps = []
        library = None
        if version := self.general_terms.get("version"):
            try:
                candidate = load_version(context.intake_dir, version)
                shared_pack = candidate["pack"]
                shared_parents = shared_pack["parents"]
                shared_children = shared_pack["children"]
                shared_clauses = candidate["clauses"]
                shared_document = candidate["scope"]["document_ids"][0]
                source_name = candidate["source_name"]
                library = candidate
            except (IndexError, KeyError, OSError, TypeError, ValueError):
                self.gaps.append("事项锁定的通用条款库不可读，保留项目合同检索。")
        if library is not None:
            self.shared_document = shared_document
            if self.shared_document in context.claim.document_ids:
                raise ToolFailure("snapshot_mismatch", "共享样本与项目附件标识重复。")
            documents = {**documents, self.shared_document: source_name}
            offset = max((clause["ordinal"] for clause in self.clauses), default=0)
            self.clauses = [*self.clauses, *(
                {**item, "ordinal": item["ordinal"] + offset,
                 "parent": None if item["parent"] is None else item["parent"] + offset}
                for item in shared_clauses
            )]
            parents = [*parents, *(
                {**item, "clause_ordinals": [ordinal + offset for ordinal in item["clause_ordinals"]]}
                for item in shared_parents
            )]
            children = [*children, *shared_children]
            nodes.extend({**node, "ordinal": node["ordinal"] + offset} for node in shared_pack.get("nodes", ()))
        self.nodes = {node["id"]: node for node in nodes}
        self.nodes_by_parent = defaultdict(list)
        for node in sorted(nodes, key=lambda value: value["ordinal"]):
            self.nodes_by_parent[node["parent_id"]].append(node["id"])
        self.child_records = {data["id"]: data for data in children}
        self.children = {key: data["parent_id"] for key, data in self.child_records.items()}
        self.parents = {data["id"]: ClauseHit(
            clause_id=data["id"], document_id=data["document_id"], document_name=documents.get(data["document_id"], data["document_id"]),
            number=data["number"], path=tuple(data["path"]), text=data["text"],
            source=tuple(ClauseSource.model_validate_json(json.dumps(source)) for source in data["source"]),
            section_kind=data.get("section_kind", "body"), contract_part=data.get("contract_part", "unclassified"),
            source_kind="shared_general_terms" if data["document_id"] == self.shared_document else "project",
        ) for data in parents}
        self.parent_for_clause = {number: parent["id"] for parent in parents for number in parent["clause_ordinals"]}
        self.segments = defaultdict(list)
        self.by_number = defaultdict(list)
        paths = {}
        articles = {}
        for clause in self.clauses:
            parent_id = self.parent_for_clause[clause["ordinal"]]
            prefix = paths.get(clause.get("parent"), ())
            clause_path = (*prefix, clause["lines"][0][:90]) if clause["number"] and clause["lines"] else prefix
            paths[clause["ordinal"]] = clause_path
            node_id = f"{clause['document_id']}:{clause['ordinal']}"
            # Shared ordinals are offset only in the repository; the node IDs stay source-scoped.
            if library is not None and clause["document_id"] == self.shared_document:
                node_id = f"{clause['document_id']}:{clause['ordinal'] - offset}"
            self.segments[parent_id].extend(segment.model_copy(update={"node_id": node_id})
                                            for segment in _clause_segments(clause, clause_path))
            if clause["number"]:
                self.by_number[normalized_number(clause["number"])].append(parent_id)
            article = clause.get("article_number") or articles.get(clause.get("parent"))
            if article is not None:
                articles[clause["ordinal"]] = article
                self.by_number[f"第{article}条"].append(parent_id)
                self.by_number[f"第{article}款"].append(parent_id)

        self.priority_ids = tuple(item.clause_id for item in self.parents.values() if PRIORITY.search(normalized_text(item.text)))
        previous = context.load(intake.links_ref, "links") if intake.links_ref else {"links": []}
        if intake.links_ref and previous["clauses_ref"] != intake.clauses_ref:
            raise ToolFailure("snapshot_mismatch", "条款互引与本次快照版本不一致。")
        self.references = self._collect_references(previous["links"])
        self.relations = defaultdict(list)
        for reference in self.references:
            self.relations[reference.source_id].append(reference)
            if reference.status == "resolved" and reference.candidates != (reference.source_id,):
                self.relations[reference.candidates[0]].append(reference)

    @staticmethod
    def read_document_names(directory: Path, document_ids: tuple[str, ...]) -> dict[str, str]:
        path = directory / "receipt.json"
        if not path.is_file():
            return {}
        receipt = json.loads(path.read_text(encoding="utf-8"))
        return {item["id"]: item["filename"] for item in receipt.get("documents", ()) if item["id"] in document_ids}

    def child_evidence(self, child_id: str) -> ClauseEvidence:
        child = self.child_records[child_id]
        return ClauseEvidence(quote=child["text"], node_id=child.get("node_id"), clause_number=child["number"], path=tuple(child["path"]),
                              source=tuple(ClauseSource.model_validate_json(json.dumps(source))
                                           for source in child["source"]))

    def contexts(self, parent_id, child_ids, addresses):
        matches = [self.child_records[key].get("node_id") for key in child_ids]
        if addresses:
            matches = [key for key, node in self.nodes.items() if node["document_id"] == self.parents[parent_id].document_id
                       and self.parent_for_clause.get(node["ordinal"]) == parent_id
                       and normalized_number(node["number"]) in addresses] or matches
        seen = set()
        for key in dict.fromkeys(matches):
            if key not in self.nodes:
                continue
            node = self.nodes[key]
            # Deep numbered hits pull back their immediate parent, including siblings.
            # A top-level heading already supplies the subtree requested by its own number.
            root = node["parent_id"] if node["number"].count(".") >= 2 else key
            if root not in self.nodes or root in seen:
                continue
            seen.add(root)
            subtree = []
            pending = [root]
            while pending:
                cursor = pending.pop()
                entry = self.nodes[cursor]
                subtree.append(ClauseEvidence(quote=entry["text"], node_id=cursor, clause_number=entry["number"],
                                              path=tuple(entry["path"]), source=tuple(
                        ClauseSource.model_validate_json(json.dumps(source)) for source in entry["source"])))
                pending.extend(reversed(self.nodes_by_parent[cursor]))
            yield ClauseContext(matched_node_id=key, root_node_id=root, path=tuple(self.nodes[root]["path"]), nodes=tuple(subtree))

    def exact_lookup(self, number: str, *, document_id: str | None = None, part: str | None = None) -> tuple[str, ...]:
        return tuple(dict.fromkeys(key for key in self.by_number.get(normalized_number(number), [])
                                   if (document_id is None or self.parents[key].document_id == document_id)
                                   and (part is None or _part(self.parents[key].path) == part)))

    def exact_path_lookup(self, part: str, addresses: tuple[str, ...]) -> tuple[str, ...]:
        matches = []
        for parent_id, segments in self.segments.items():
            if _part(self.parents[parent_id].path) != part:
                continue
            for segment in segments:
                actual = tuple(item[0] for label in segment.path if (item := path_number(label)))
                if actual[-len(addresses):] == addresses:
                    matches.append(parent_id)
                    break
        return tuple(matches)

    def _resolve(self, source_id: str, mention: str, body: str, *, part: str | None = None) -> tuple[tuple[str, ...], str]:
        source = self.parents[source_id]
        if mention == "本条":
            return (source_id,), "resolved"
        if mention.startswith("附件"):
            locations = {}
            needle = normalized_text(mention)
            for parent in self.parents.values():
                if needle in normalized_text(parent.document_name):
                    locations.setdefault((parent.document_id, ""), parent.clause_id)
                    continue
                for position, part in enumerate(parent.path):
                    if normalized_text(part).startswith(needle):
                        locations.setdefault((parent.document_id, *parent.path[:position + 1]), parent.clause_id)
                        break
            candidates = tuple(locations.values())
        else:
            candidates = self.exact_lookup(mention)
            same_file = tuple(key for key in candidates if self.parents[key].document_id == source.document_id)
            qualifier = re.search(r"(通用|专用)(?:合同)?条款.{0,8}" + re.escape(normalized_text(mention)), normalized_text(body))
            preferred = part or (qualifier[1] if qualifier else _part(source.path))
            if preferred:
                explicit = part is not None or qualifier is not None
                candidates_in_part = tuple(key for key in (candidates if explicit else same_file or candidates)
                                           if _part(self.parents[key].path) == preferred)
                candidates = candidates_in_part or (() if explicit else same_file)
            elif same_file:
                candidates = same_file
            if len(candidates) == 1 and not same_file and not (qualifier or part):
                return candidates, "ambiguous"
        return candidates, "resolved" if len(candidates) == 1 else "ambiguous" if candidates else "unresolved"

    def _collect_references(self, earlier: list[dict]):
        previous = defaultdict(list)
        for link in earlier:
            mention = link["mention"]
            if mention.startswith("附件") and (match := ATTACHMENT.match(mention)):
                mention = match.group()
            previous[link["source"]].append(mention)
        references = []
        for clause in self.clauses:
            number = clause["ordinal"]
            source_id = self.parent_for_clause[number]
            body = "\n".join(clause["lines"])
            if clause["number"]:
                body = HEADING.sub("", body, count=1)
            for mention in dict.fromkeys((*reference_mentions(body), *previous[number])):
                candidates, status = self._resolve(source_id, mention, body)
                references.append(ClauseReference(source_id=source_id, source_ordinal=number, mention=mention,
                                                  candidates=candidates, status=status))
            if clause.get("contract_part") == "special" and clause["number"] and SAME_GENERAL_CLAUSE.search(body):
                candidates, status = self._resolve(source_id, clause["number"], body, part="通用")
                references.append(ClauseReference(source_id=source_id, source_ordinal=number,
                                                  mention=f"通用条款同编号 {clause['number']}",
                                                  candidates=candidates, status=status))
        return tuple(references)

    def expand_references(self, seeds: set[str], *, depth: int) -> tuple[set[str], tuple[ClauseReference, ...]]:
        seen, frontier = set(seeds), set(seeds)
        trail = {}
        for hop in range(depth + 1):
            if not frontier:
                break
            nearby = set()
            for parent_id in sorted(frontier):
                for entry in self.relations[parent_id]:
                    trail[(entry.source_ordinal, entry.mention)] = entry
                    if entry.status == "resolved" and hop < depth:
                        nearby.update((entry.source_id, *entry.candidates))
            frontier = nearby - seen
            seen.update(frontier)
        return seen - seeds, tuple(trail.values())

    def detect_conflict(self, selected: set[str]) -> tuple[ClauseConflict, ...]:
        pairs = {}
        for parent_id in sorted(selected):
            entry = self.parents[parent_id]
            if not entry.number:
                continue
            for other_id in self.exact_lookup(entry.number):
                other = self.parents[other_id]
                scope_differs = entry.document_id != other.document_id or _part(entry.path) != _part(other.path)
                if scope_differs and normalized_text(entry.text) != normalized_text(other.text):
                    key = tuple(sorted((parent_id, other_id)))
                    pairs[key] = "不同文件或条款部分存在相同编号及不同正文，待核是否适用同一事项。"
        for link in self.references:
            if link.source_id in selected and link.status == "resolved" and OVERRIDE.search(self.parents[link.source_id].text):
                target = link.candidates[0]
                if target != link.source_id:
                    pairs[tuple(sorted((link.source_id, target)))] = "条款含改写表达并指向另一条款，待核改写范围。"
        return tuple(ClauseConflict(clause_ids=key, reason=reason, priority_clause_ids=self.priority_ids)
                     for key, reason in sorted(pairs.items()))
