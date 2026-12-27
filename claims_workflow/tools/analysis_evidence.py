import re
import json
from claims_workflow.catalog_contracts import IssueCatalog
from claims_workflow.case_contracts import SliceContents, CaseComparison, ManualSlice
from hashlib import sha256
from typing import Literal

from pydantic import Field

from claims_workflow.tools.clause_repository import ClauseRepository
from claims_workflow.tools.case_library import LONG_EVENT_CHARS, slice_contents
from claims_workflow.contracts import AnalysisTask, Contract
from claims_workflow.tools.frontend_tools import ToolContext, ToolFailure


class Evidence(Contract):
    kind: Literal["statement", "answer", "matter", "document", "clause", "case"]
    label: str
    text: str
    locator: dict


_LINE_WRAP = re.compile(r"(?<!\n)[ \t]*\r?\n[ \t]*(?![ \t\r\n])")
_EXCERPT_BOUNDARY = re.compile(
    r"[。！？；]|\n[ \t]*(?=\n|\d+(?:\.\d+)+[ \t\u3400-\u9fff]|[（(]\d+[）)])"
    r"|^[ \t]*\d+(?:\.\d+)+[ \t]*[\u3400-\u9fff][^\n]*\n", re.MULTILINE,
)
_DOTTED_HEADING = re.compile(r"^[ \t]*(\d+(?:[.．]\d+)+)(?=[ \t\u3400-\u9fff]|$)", re.MULTILINE)


def unwrap_clause(text):
    return _LINE_WRAP.sub("", text)


def clause_citation(text, quote):
    """Locate the quoted text within its numbered provision, if unambiguous."""
    headings = list(_DOTTED_HEADING.finditer(text))
    needle = unwrap_clause(quote).strip()
    matches = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        block = text[heading.start():end].strip()
        if needle and needle in unwrap_clause(block):
            matches.append((heading[1].replace("．", "."), block))
    exact_title = [(number, block) for number, block in matches
                   if _DOTTED_HEADING.sub("", block.splitlines()[0]).strip() == needle]
    if len(exact_title) == 1:
        matches = exact_title
    elif len(matches) > 1 and text.lstrip().startswith(matches[0][1]):
        # A quote can appear both in the parent provision and in a numbered restatement.
        matches = matches[:1]
    if len(matches) == 1:
        number, block = matches[0]
        title, _, body = block.partition("\n")
        if needle in title and body.strip():
            return number, unwrap_clause(body.strip())
        excerpt = clause_excerpt(block, quote)
        return number, unwrap_clause(block) if excerpt.startswith("…") else excerpt
    return None, clause_excerpt(text, quote)


def clause_excerpt(text, quote):
    """Restore the surrounding sentence or list entry from the stored parent clause."""
    # Search against the same layout normalization used for verification. Keep
    # paragraph and numbered-entry boundaries when expanding the source range.
    boundaries = [0, *(m.end() for m in _EXCERPT_BOUNDARY.finditer(text)), len(text)]
    pieces = [unwrap_clause(text[a:b]).strip() for a, b in zip(boundaries, boundaries[1:])]
    normalized = "".join(pieces)
    needle = unwrap_clause(quote).strip()
    start = normalized.find(needle)
    if not needle or start < 0:
        return unwrap_clause(quote)
    end = start + len(needle)
    length = 0
    result = []
    for piece in pieces:
        after = length + len(piece)
        if after > start and length < end:
            result.append(piece)
        length = after
    if normalized.find(needle, start + 1) >= 0:
        return f"…{needle}…"
    return "\n".join(result)


class ListEvidence(Contract):
    kind: Literal["statement", "answer", "matter", "document", "clause", "case"]
    offset: int = Field(default=0, ge=0)
    query: str = Field(default="", max_length=120, description="可选，按标题和争点名称过滤。")


class ReadEvidence(Contract):
    ref: str
    offset: int = Field(default=0, ge=0)


def collect_evidence(task: AnalysisTask, context: ToolContext, *, issue_catalog=None, case_guide=None):
    catalog = {}
    if case_guide is not None:
        case_guide.clear()

    def entry(name):
        return catalog.setdefault(name, {"direct": [], "supporting": [], "cases": []})

    evidence: dict[str, Evidence] = {}
    gaps = []

    def add(kind, label, text, *, evidence_version=1, **locator):
        row = Evidence(kind=kind, label=label, text=text, locator=locator)
        # A consolidated search can change rank and report ID without changing evidence.
        identity = row
        if kind == "case" and evidence_version == 2:
            identity = row.model_copy(update={"locator": {k: v for k, v in locator.items()
                                                          if k not in {"report", "comparison"}}})
        if kind == "clause" and evidence_version == 2:
            identity = row.model_copy(update={"locator": {k: v for k, v in locator.items()
                                                          if k not in {"report", "issues"}}})
        ref = f"{kind}-{sha256(identity.model_dump_json().encode()).hexdigest()[:24]}"
        evidence[ref] = row
        return ref

    def load(ref, kind):
        try:
            return context.load(ref, kind)
        except (OSError, ValueError, ToolFailure):
            gaps.append(f"分析无法读取产物 {ref}。")
            return None

    role = task.search.claim.claimant_role
    label = "承包方事由" if role == "承包人" else f"己方事由（{role}）"
    add("statement", label, task.search.claim.statement)
    for reply in task.search.replies:
        add("answer", reply.question, reply.answer.text,
            issue_id=reply.answer.issue_id, question_id=reply.answer.question_id)
    if task.search.intake.matter_ref:
        matter = load(task.search.intake.matter_ref, "matter")
        if matter is not None:
            for triple in matter.get("event_responsibilities", []):
                if triple.get("event_keyword"):
                    if triple.get("event_id"):
                        entry(triple["event_keyword"])["event_id"] = triple["event_id"]
                    entry(triple["event_keyword"])["front_hints"] = {
                        "employer": triple.get("employer_responsibility_keyword"),
                        "contractor": triple.get("contractor_obligation_keyword")}
            for i, fact in enumerate(matter.get("facts", [])):
                add("matter", fact["summary"], fact["quote"], fact_index=i, speaker=fact["speaker"])
    if task.search.intake.parsed_ref:
        documents = load(task.search.intake.parsed_ref, "parsed")
        if documents is not None:
            names = ClauseRepository.read_document_names(context.artifact_dir.parent, task.search.claim.document_ids)
            for document in documents:
                key = document["document_id"]
                for index, block in enumerate(document["blocks"]):
                    if block["text"].strip():
                        page = block.get("page")
                        label = f"{names.get(key, key)} 第{page}页" if page else names.get(key, key)
                        add("document", label, block["text"], document_id=key, page=page,
                            block=index, bbox=block.get("bbox"))
    for ref in task.clauses.detail_refs:
        report = load(ref, "clause-search")
        if report is None:
            continue
        issues = {}
        clause_refs = {}
        nodes = {}
        for issue in report["issues"]:
            for hit in issue["hits"]:
                issues.setdefault(hit["clause_id"], []).append(issue["issue"])
                for subtree in hit.get("contexts", ()):
                    for node in subtree["nodes"]:
                        if node.get("node_id"):
                            entry = nodes.setdefault(node["node_id"], (node, hit["clause_id"], set()))
                            entry[2].add(issue["issue"])
        for row in report["clauses"]:
            path = " / ".join(row["path"])
            clause_refs[row["clause_id"]] = add("clause", f'{row["document_name"]} {path} {row["number"]}', row["text"],
                **({"evidence_version": 2, "snapshot": report["snapshot_ref"]} if report.get("candidate_ref") else {}),
                report=ref, clause_id=row["clause_id"], path=row["path"], source=row.get("source", []),
                issues=sorted(set(issues.get(row["clause_id"], []))))
        by_id = {row["clause_id"]: row for row in report["clauses"]}
        for issue in report["issues"]:
            group = entry(issue["issue"])
            group["contract_queries"] = issue.get("queries", [])
            for hit in issue["hits"]:
                key = hit["clause_id"]
                if key not in clause_refs:
                    gaps.append(f"争点「{issue['issue']}」缺少条款正文。")
                    continue
                clause = by_id[key]
                group[hit.get("relevance", "supporting")].append({
                    "ref": clause_refs[key], "part": clause.get("contract_part"), "number": clause["number"],
                    "title": ("【反向限制】" if hit.get("adverse") else "") + (clause["path"] or [""])[-1]})
        documents = {row["clause_id"]: row["document_name"] for row in report["clauses"]}
        for node_id, (node, parent, node_issues) in nodes.items():
            path = " / ".join(node["path"])
            add("clause", f"{documents.get(parent, '')} {path}", node.get("text", node.get("quote", "")), report=ref,
                clause_id=node_id, path=node["path"], source=node.get("source", []), issues=sorted(node_issues))
    for ref in task.cases.detail_refs:
        report = load(ref, "case-search")
        if report is None:
            continue
        for name in report.get("issue_queries", {}):
            entry(name)["case_searched"] = True
        for row in report["cases"]:
            locator = {"evidence_version": report.get("evidence_version", 1), "report": ref,
                       "version": report["library_version"], "case_id": row["case_id"],
                       "docket": row["docket"]}
            for field, title in (("contract_chain", "合同链"), ("overview", "概要"), ("summary", "总结"), ("insights", "启示")):
                if row.get(field):
                    add("case", f'{row["docket"]} {title}', row[field], field=field, **locator)
            # Additional blocks remain available for verification without counting as hits.
            recommended = {hit["slice_id"] for hits in row["issues"].values() for hit in hits}
            background = []
            for sid, raw in row.get("slices", {}).items():
                if sid in recommended:
                    continue
                try:
                    block = ManualSlice.model_validate_json(json.dumps(raw))
                    if block.slice_id != sid or not sid.startswith(row["case_id"] + "-"):
                        raise ValueError("foreign block")
                except (KeyError, TypeError, ValueError):
                    gaps.append(f"案例「{row['docket']}」背景切块未通过归属校验。")
                    continue
                background.append(raw)
            excluded = {sid: [issue for cid, issue, key in report.get("excluded_slices", ())
                              if cid == row["case_id"] and key == sid] for sid in row.get("slices", {})}
            guide = {"case_id": row["case_id"], "docket": row["docket"], "blocks": {}}
            if case_guide is not None:
                case_guide.append(guide)
            for issue, hits in [*row["issues"].items(), (None, background)]:
                topic = issue or "同案背景"
                for hit in hits:
                    contents = hit.get("contents", {})
                    if "contents" in hit:
                        try:
                            if not hit["slice_id"].startswith(row["case_id"] + "-"):
                                raise ValueError("切块归属不符")
                            payload = SliceContents.model_validate_json(json.dumps(contents))
                            payload.check_owner(hit["slice_id"])
                            if hit.get("comparison") is not None:
                                comparison_row = CaseComparison.model_validate_json(json.dumps(hit["comparison"]))
                                if comparison_row.case_condition not in getattr(payload, comparison_row.source_field).text:
                                    raise ValueError("可比条件不属于该切块")
                        except (ValueError, TypeError, KeyError):
                            gaps.append(f"争点「{issue}」的切块内容未通过校验，已跳过。")
                            continue
                    event = contents.get("event", {})
                    if len(hit.get("event", "")) > LONG_EVENT_CHARS and not event.get("parts"):
                        event = slice_contents(hit)["event"]
                    match = {"keywords": hit.get("keywords", []), "comparison": hit.get("comparison") or None}
                    fields = {}
                    comparison = match["comparison"] or {}
                    if issue is not None:
                        group = entry(issue)
                        group["case_searched"] = True
                        group["cases"].append({"docket": row["docket"], "slice_id": hit["slice_id"],
                                               "matched": comparison.get("matched_condition"),
                                               "compare": comparison.get("case_condition"), "refs": fields})
                    sid = hit["slice_id"]
                    if sid not in guide["blocks"]:
                        guide["blocks"][sid] = block_guide(hit, fields, excluded.get(sid, []))
                    if issue is not None:
                        guide["blocks"][sid]["recommended_for"].append(issue)
                    fields["responsibility"] = add("case", f'{row["docket"]} {topic} 责任类型', hit.get("responsibility") or "",
                        slice_id=hit["slice_id"], issue=issue, field="responsibility", **match, **locator)
                    for part in event.get("parts", ()):
                        part_ref = add("case", f'{row["docket"]} {topic} 切片事件 {part["id"]}', part["text"],
                            slice_id=hit["slice_id"], issue=issue, field="event", content_id=part["id"],
                            start=part["start"], end=part["end"], **match, **locator)
                        fields.setdefault("event", []).append(part_ref)
                    for field, title in (("event", "切片事件"), ("summary", "切片总结"), ("warning", "切片风险"),
                                         ("related_laws", "切片列举的法条")):
                        if field == "event" and event.get("parts"):
                            continue
                        content = contents.get(field, {})
                        text = content.get("text", hit.get(field))
                        if not text:
                            continue
                        extra = {"content_id": content["id"]} if content.get("id") else {}
                        field_ref = add("case", f'{row["docket"]} {topic} {title}', text,
                            slice_id=hit["slice_id"], issue=issue, field=field, **extra, **match, **locator)
                        if field == "event":
                            fields["event"] = [field_ref]
                        else:
                            fields[field] = field_ref
    if issue_catalog is not None:
        issue_catalog.clear()
        try:
            issue_catalog.update(IssueCatalog.checked(catalog, evidence))
        except (ValueError, TypeError, KeyError):
            gaps.append("争点目录校验失败，已停用该目录，请按证据工具读取原文。")
    return evidence, tuple(gaps)


def block_guide(hit, refs, excluded):
    """Navigation only. All excerpts come from the original slice fields."""
    def field(name):
        return hit.get("contents", {}).get(name, {}).get("text", hit.get(name, ""))

    guide = {"recommended_for": [], "keywords": hit.get("keywords", []),
             "responsibility": hit.get("responsibility", ""), "refs": refs}
    if excluded:
        guide["excluded_for"] = excluded
    if "score" in hit or hit.get("comparison") or hit.get("retrieval_basis"):
        for name in ("summary", "warning"):
            if text := field(name):
                guide[name] = text if len(text) <= 180 else text[:180] + "…"
        guide["law_titles"] = list(dict.fromkeys(re.findall(
            r"《[^》\n]+》\s*第[零〇一二三四五六七八九十百千两0-9]+条", field("related_laws"))))
        if hit.get("basis"):
            guide["review_note"] = hit["basis"]
    return guide
