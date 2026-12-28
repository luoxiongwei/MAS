import json
import re
from contextlib import closing
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import UUID

from pydantic import Field, ValidationError

from claims_workflow.case_contracts import (CaseDetail, CaseSliceMatch, CaseHits, SliceHits, ExpandedCard, ManualSlice)
from claims_workflow.agent.clause_retriever import merge_rankings
from claims_workflow.tools.case_library import (CaseLibrary, LONG_EVENT_CHARS, search_terms, slice_contents)
from claims_workflow.tools.clause_vector_search import QdrantClauseSearch
from claims_workflow.contracts import Contract, IntakeResult, SearchResult, SearchTask
from claims_workflow.tools.frontend_tools import Tool, ToolContext, ToolFailure, ToolRegistry
from claims_workflow.tools.rerank import LocalReranker


_INDEX_LOCK = Lock()
_MODEL_LOCK = Lock()
_MODELS = {}
CASE_LIMIT = 5
SLICE_LIMIT = 2
CARD_SHORTLIST = 6
VECTOR_STRONG = 0.65
_REJECTED = re.compile(r"不予支持|不应支持|不予扣减|不予计取|驳回[^，。；]*请求")
_LIMITED = re.compile(r"部分支持|酌减|酌定.{0,16}(?:损失|费用)|除.{1,85}外[，,]?.{0,12}不予支持")
_SUPPORTED = re.compile(r"予以支持|应予支持|予以扣减")
_PARTY_REQUEST = re.compile(r"(发包人|发包方|承包人|承包方)(?:关于|主张|请求|申请)")
_LIABILITY = re.compile(r"(?:应|须|需|应当).{0,12}(?:承担|负担|支付).{0,24}(?:责任|修复费用|损失赔偿|违约金)"
                        r"|(?:不予免责|不能免责|自行承担|不予扣减)")
_LOSS_ITEMS = ("停工损失", "窝工损失", "可得利益损失")
_FOCUS = (
    (re.compile(r"规划许|规划审批"), re.compile(r"规划许|规划审批|规划手续"), re.compile(r"规划许|规划审批")),
    (re.compile(r"行政.*停工|责令停工"), re.compile(r"责令(?:停止施工|停工)|行政.{0,8}停工"),
     re.compile(r"停工|停复工")),
    (re.compile(r"维修费.*(?:扣减|扣除|抵扣)"), re.compile(
        r"(?:维修|修复|修理).{0,65}(?:扣减|扣除|抵扣|扣款)|(?:扣减|扣除|抵扣|扣款).{0,65}(?:维修|修复|修理)"),
     re.compile(r"(?:维修|修复|修理)(?:费|义务)|保修义务")),
    (re.compile(r"(?:质量保证金|质保金).*(?:扣留|退还|返还)"), re.compile(r"质量保证金|质保金"),
     re.compile(r"质量保证金|质保金")),
    (re.compile(r"工程质量(?:异议|争议|问题)"), re.compile(r"工程质量问题|质量鉴定|质量缺陷|质量不合格|质量问题"),
     re.compile(r"质量(?:问题|鉴定|缺陷)|未按规范施工")),
    (re.compile(r"施工合同解除|解除合同"), re.compile(r"解除.{0,16}合同|合同解除"), re.compile(r"合同解除|解除合同")),
    (re.compile(r"施工损失赔偿|停窝工损失|停工损失|窝工损失"),
     re.compile(r"停(?:工|窝工)|窝工|施工期间.{0,14}损失"), re.compile(r"停(?:工|窝工)损失|窝工损失|减损")),
    (re.compile(r"价款支付迟延|拖欠工程款|逾期付款"),
     re.compile(r"拖欠.{0,5}款|逾期.{0,6}(?:付款|支付)|迟延.{0,6}(?:付款|支付)|"
                r"未(?:按时|及时|足额|按约|按约定).{0,12}(?:付款|支付)"),
     re.compile(r"拖欠工程款|未按时支付|工程进度款|工程结算款")),
)



def terms(text):
    return search_terms(text)


def matching_terms(issue, text):
    return terms(issue) & terms(text)


def similarity(issue, text):
    """按争点分段取最大覆盖率，避免长问句的分母膨胀把相关切片整体压到阈值以下。"""
    best = 0.0
    for segment in re.split(r"[，。；？、\s]+", issue):
        if len(segment) < 4:
            continue
        best = max(best, len(matching_terms(segment, text)) / max(len(terms(segment)), 1))
    if best:
        return best
    return len(matching_terms(issue, text)) / max(len(terms(issue)), 1)


def slice_models(model_dir, dense_model):
    """同一个进程内复用 BGE-M3 编码器，避免每个切片查询都重建 ONNX 会话。"""
    key = (str(model_dir), dense_model)
    with _MODEL_LOCK:
        models = _MODELS.get(key)
        if models is None:
            backend = QdrantClauseSearch.local_models(None, Path(model_dir), dense_model)
            models = (backend.dense, backend.sparse)
            _MODELS[key] = models
    return models


def claim_outcomes(raw, issue):
    """Extract attributable outcomes from the edited slice; leave uncertain roles explicit."""
    results = []
    for field in ("event", "summary"):
        for paragraph in raw[field].splitlines():
            paragraph = paragraph.strip()
            heading = re.match(r"关于([^：:。]{2,28})[：:]", paragraph)
            topic = heading[1] if heading else None
            actor = None
            request = None
            for sentence in re.split(r"[。；！？]", paragraph):
                sentence = sentence.strip()
                if re.match(r"^(?:若|如果|假设|相似情形下|如能)", sentence):
                    continue
                if re.search(r"(?:发包人|发包方|承包人|承包方)(?:主张|请求|申请)"
                             r"(?:法院|本院)?(?:酌定|不予支持|不予扣减)", sentence):
                    continue
                parties = list(_PARTY_REQUEST.finditer(sentence))
                if parties:
                    actor = {"发包": "发包方", "承包": "承包方"}.get(parties[0][1][:2]) if len(parties) == 1 else None
                    request = re.split(r"的主张|不予支持|不予扣减|予以支持|缺乏|，|,", sentence[parties[0].end():], maxsplit=1)[0]
                    request = request.removeprefix("的").strip() or None
                outcome = ("部分支持" if _LIMITED.search(sentence) else "不支持" if _REJECTED.search(sentence)
                           else "支持" if _SUPPORTED.search(sentence) else None)
                if not outcome:
                    continue
                claims = [word for word in _LOSS_ITEMS if word in sentence]
                item = topic or (claims[0] if len(claims) == 1 else request) or "待核"
                named_losses = {word for word in _LOSS_ITEMS if word in issue}
                relevant = bool(named_losses & {word for word in _LOSS_ITEMS if word in item}) if named_losses else (
                    similarity(issue, item + " " + sentence) >= 0.24)
                # Outside a named paragraph, carry a role only when the outcome
                # sentence names it. This avoids borrowing someone else's request.
                claimant = actor if parties or topic else None
                direction = "待核"
                if claimant:
                    if outcome == "部分支持":
                        direction = "混合"
                    elif (claimant == "承包方") == (outcome == "不支持"):
                        direction = "对承包方不利"
                    else:
                        direction = "对承包方有利"
                results.append({"claimant": claimant or "待核", "request": item, "outcome": outcome,
                                "direction": direction, "issue_match": relevant, "field": field,
                                "excerpt": sentence})
    return results


def qualify(issue, raw, *, semantic_score=None):
    labels = " ".join((*raw["keywords"], raw["responsibility"]))
    label_score = similarity(issue, labels)
    text = raw["event"] + "\n" + raw["summary"]
    detail_score = similarity(issue, text)
    # A long description can share generic terms with an unrelated issue.
    # Favor the human labels, allowing a clearly grounded description to supplement them.
    score = max(label_score, detail_score * 0.7)
    focus = next(((matcher, label) for trigger, matcher, label in _FOCUS if trigger.search(issue)), None)
    focused = focus[0].search(text) if focus else None
    if focus and not focused:
        return None
    if focused:
        score = max(score, 0.70 if focus[1].search(labels) else 0.48)
    words = matching_terms(issue, labels + "\n" + text)
    if not focused and (score < 0.28 or len(words) < min(2, len(terms(issue)))):
        if semantic_score is None or semantic_score < VECTOR_STRONG or detail_score < 0.24:
            return None
        score = max(score, 0.29)
    outcomes = claim_outcomes(raw, issue)
    adverse = [item for item in outcomes if item["issue_match"] and item["direction"] == "对承包方不利"]
    adverse.extend(_regex_adverse(raw, issue, labels))
    return {"slice_id": raw["slice_id"], "score": round(score, 4),
            "matched_terms": sorted(words), "focus_phrase": focused.group() if focused else None,
            "claim_outcomes": outcomes, "adverse_clues": adverse}


def comparison_details(issue, raw, hit):
    passages = [(field, sentence.strip()) for field in ("event", "summary")
                for sentence in re.split(r"[。；！？\n]", raw[field]) if sentence.strip()]
    passage_field, passage = max(passages, key=lambda row: similarity(issue, row[1]), default=("event", ""))
    checks = []
    issue_scope = (
        (r"维修费|修复费用|保修", r"实际扣|已扣|已抵|予以扣", "核对拟扣、已扣、修复通知及实际支出"),
        (r"规划许|规划审批", r"起诉前|补办|取得|缺失", "核对证件种类、办理时间及工程范围"),
        (r"行政.*停工|责令停工", r"责令|行政|政府", "核对停工主体、触发原因及影响范围"),
        (r"拖欠|价款.*支付|支付.*迟延", r"预付款|进度款|结算款", "核对案涉款项类型、审定和付款到期情况"),
    )
    for trigger, feature, explanation in issue_scope:
        if re.search(trigger, issue):
            observed = list(dict.fromkeys(re.findall(feature, raw["event"] + raw["summary"])))
            checks.append({"case_markers": observed, "to_compare": explanation})
    return {"matched_condition": hit.get("focus_phrase") or "、".join(hit["matched_terms"][:6]),
            "source_field": passage_field, "case_condition": passage[:280], "comparison_checks": checks}


def _regex_adverse(raw, issue, labels):
    found = []
    for field in ("event", "summary", "warning"):
        text = raw.get(field, "")
        if similarity(issue, text + " " + labels) < 0.24:
            continue
        for sentence in re.split(r"[。；\n]", text):
            sentence = sentence.strip()
            if not sentence:
                continue
            if re.search(r"承包(?:人|方).{0,35}(?:明知|未.{0,8}提出异议|未.{0,8}减损|共同过错)", sentence):
                found.append({"direction": "对承包方不利", "field": field, "excerpt": sentence,
                              "kind": "风险线索，须核对裁判原文", "issue_match": True})
            elif _LIABILITY.search(sentence) and "承包" in text:
                # 裁判把责任/费用落到承包人，但句子主语被省略：按整段归属补记风险线索。
                found.append({"direction": "对承包方不利", "field": field, "excerpt": sentence,
                              "kind": "裁判倾向，须核对原文", "issue_match": True})
    return found


class QueryArgs(Contract):
    query: str = Field(min_length=1)


class CaseArgs(Contract):
    case_id: str


class SliceArgs(CaseArgs):
    slice_id: str


class SliceSearchArgs(CaseArgs):
    issue: str = Field(min_length=1)


class CaseSearchReport(Contract):
    evidence_version: Literal[1, 2] = 2
    library_version: str
    query: str
    backend: Literal["qdrant_hybrid", "case_card_fallback"]
    candidate_order: tuple[str, ...]
    adverse_searches: tuple[str, ...] = ()
    issue_queries: dict[str, str] = {}
    issue_rankings: dict[str, tuple[str, ...]] = {}
    issue_candidates: dict[str, tuple[str, ...]] = {}
    candidate_ref: str | None = None
    excluded_slices: tuple[tuple[str, str, str], ...] = ()
    rerank_backend: Literal["rules", "bge-reranker-v2-m3-int8"] = "rules"
    cases: tuple[CaseDetail, ...]
    gaps: tuple[str, ...]


def slice_bm25(library, queries):
    """One sparse pass per batch, independent of dense model availability."""
    if "slice" not in library.index.get("levels", ()):
        return {}, "not_indexed"
    path = library.folder / "qdrant"
    try:
        from qdrant_client import QdrantClient
        from claims_workflow.tools.frontend_backends import QdrantIndexer
        if not path.is_dir():
            raise OSError("missing index")
        task = SearchTask(claim=library.claim, intake=IntakeResult(search_terms=tuple(queries)))
        with _INDEX_LOCK, closing(QdrantClient(path=str(path))) as client:
            engine = QdrantClauseSearch(client, None, QdrantIndexer.local_bm25())
            orders = engine.search_keyword_postings(task, library.index, queries, level="slice",
                                                    limit=library.index["slice_count"])
        return {q: {sid: n for n, sid in enumerate(order, 1)}
                for q, order in zip(queries, orders, strict=True)}, "ok"
    except (ImportError, OSError, KeyError, RuntimeError, ValueError, ToolFailure, MemoryError):
        return {}, "unavailable"


def build_case_tools(library: CaseLibrary, model_dir: Path, *, trace=None) -> ToolRegistry:
    encoder_failed = False

    def get_models():
        nonlocal encoder_failed
        if encoder_failed:
            raise ValueError("本轮向量编码器初始化已失败")
        try:
            return slice_models(model_dir, library.index["dense_model"])
        except (ImportError, OSError, RuntimeError, ValueError, MemoryError):
            encoder_failed = True
            raise

    def get_case(case_id):
        try:
            return library.cases[case_id]
        except KeyError:
            raise ToolFailure("unknown_case", "该编号不在当前案例库版本内。") from None

    def search_cases(_context, args: QueryArgs):
        task = SearchTask(claim=library.claim, intake=IntakeResult(search_terms=("案例库",)))
        try:
            from qdrant_client import QdrantClient
            from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OnnxFailure

            path = library.folder / "qdrant"
            if not path.is_dir():
                raise OSError("missing index")
            with _INDEX_LOCK, closing(QdrantClient(path=str(path))) as client:
                try:
                    dense, sparse = get_models()
                    searcher = QdrantClauseSearch(client, dense, sparse, dense_model=library.index["dense_model"])
                    limit = min(20, len(library.cases))
                    rows = searcher.search(task, library.index, [args.query], limit=limit, level="case", fusion="dense")
                    if library.index.get("levels"):
                        keyword = searcher.search_keyword_postings(task, library.index, [args.query], limit=limit, level="case")
                        rows = [merge_rankings((rows[0], keyword[0]))]
                    else:
                        rows = searcher.search(task, library.index, [args.query], limit=limit, level="case")
                except OnnxFailure as error:
                    raise ToolFailure("case_encoder_unavailable", "案例向量查询失败。") from error
            hits = list(dict.fromkeys(key for key in rows[0] if key in library.cases))
            if not hits:
                raise ValueError("empty index")
            return {"backend": "qdrant_hybrid", "case_ids": hits}
        except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, ToolFailure, MemoryError):
            hits = sorted(library.cases, key=lambda key: -similarity(
                args.query, library.cases[key]["overview"] + "\n" + library.cases[key]["insights"]))
            return {"backend": "case_card_fallback", "case_ids": hits[:20]}

    def slice_vectors(issue, case_id):
        """Distinguish an unavailable encoder from an empty ranking."""
        if not library.index.get("levels") or not (library.folder / "qdrant").is_dir():
            return [], "not_indexed"
        try:
            from qdrant_client import QdrantClient
            from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OnnxFailure

            dense, sparse = get_models()
            task = SearchTask(claim=library.claim, intake=IntakeResult(search_terms=(issue,)))
            with _INDEX_LOCK, closing(QdrantClient(path=str(library.folder / "qdrant"))) as client:
                searcher = QdrantClauseSearch(client, dense, sparse, dense_model=library.index["dense_model"])
                try:
                    rows = searcher.search(task, library.index, [issue], limit=6, level="slice",
                                           case_ids=(case_id,), fusion="dense", scores=True)
                except OnnxFailure:
                    return [], "unavailable"
            return rows[0], "ok"
        except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, ToolFailure, MemoryError):
            return [], "unavailable"

    def search_slices(_context, args: SliceSearchArgs):
        case = get_case(args.case_id)
        audit = {}
        if trace is not None:
            trace[args.issue, args.case_id] = audit
        issue_words = terms(args.issue)
        if re.search(r"维修费|修理费", args.issue):
            issue_words |= terms("修复费用")
        if "质量保证金" in args.issue:
            issue_words |= terms("质保金")
        label_hits = set().union(*(set(library.postings.get(word, ())) for word in issue_words))
        type_hits = set().union(*(set(library.responsibility_postings.get(word, ())) for word in issue_words))
        hits = []
        for item in case["slices"].values():
            key = item["slice_id"]
            by_label = key in label_hits or bool(issue_words & terms("，".join(item["keywords"])))
            by_type = key in type_hits or bool(issue_words & terms(item["responsibility"]))
            audit[key] = {"keyword": by_label, "responsibility": by_type, "dense_backend": "not_needed",
                          "stage": "rule_rejected" if by_label or by_type else "no_label"}
            if (by_label or by_type) and (hit := qualify(args.issue, item)):
                hit["retrieval_basis"] = ["关键词"] * by_label + ["责任类型"] * by_type
                hits.append(hit)
        if not hits:
            vectors, backend = slice_vectors(args.issue, args.case_id)
            for row in audit.values():
                row["dense_backend"] = backend
            for key, score in vectors:
                if key in audit:
                    audit[key]["dense_score"] = float(score)
            for key, score in vectors:
                raw = case["slices"].get(key)
                if raw and score >= VECTOR_STRONG and similarity(args.issue, raw["event"] + raw["summary"]) >= 0.24:
                    hit = qualify(args.issue, raw, semantic_score=score)
                    if hit:
                        hit["retrieval_basis"] = ["案内语义补位"]
                        hits.append(hit | {"vector_score": round(score, 4)})
                        break
        ranked = sorted(hits, key=lambda item: (-item["score"], -len(item["retrieval_basis"])))
        for n, hit in enumerate(ranked):
            audit[hit["slice_id"]]["stage"] = "eligible" if n < SLICE_LIMIT else "slice_limit"
        return {"hits": ranked[:SLICE_LIMIT]}

    def graph_expand(_context, args: CaseArgs):
        case = get_case(args.case_id)
        return {**{key: value for key, value in case.items() if key not in {"slices", "tags"}},
                "slice_ids": list(case["slices"]),
                "source": {**case["source"], "pdf_ref": f"sources/{args.case_id}.pdf",
                           "md_ref": f"sources/{args.case_id}.md"}}

    def read_slice(_context, args: SliceArgs):
        try:
            raw = get_case(args.case_id)["slices"][args.slice_id]
            contents = raw.get("contents")
            if not contents or (len(raw["event"]) > LONG_EVENT_CHARS and not contents["event"].get("parts")):
                contents = slice_contents(raw)
            return {**raw, "contents": contents}
        except KeyError:
            raise ToolFailure("unknown_case_slice", "切片不属于该案例。") from None

    return ToolRegistry({
        "search_cases": Tool("以单一争点在共享案例卡上双路召回。", QueryArgs, search_cases, CaseHits),
        "search_slices": Tool("只在指定候选案内按争点查人工切块。", SliceSearchArgs, search_slices, SliceHits),
        "graph_expand": Tool("读取案例卡及切片和 PDF 附件引用。", CaseArgs, graph_expand, ExpandedCard),
        "read_slice": Tool("读取指定案内人工切块的完整字段。", SliceArgs, read_slice, ManualSlice),
    })


def select_cases(cards, issues):
    """Preserve explicit choices. Auto-fill two suggestions per issue within five cases."""
    pending = [row for row in cards if any(row["issues"].values())]
    chosen = []
    covered = set()
    while pending and len(chosen) < CASE_LIMIT:
        def rank(card):
            scores = {issue: max(hit["score"] for hit in hits) for issue, hits in card["issues"].items() if hits}
            reviewed = any("智能体核读" in hit.get("retrieval_basis", ())
                           for hits in card["issues"].values() for hit in hits)
            return (reviewed, len(scores.keys() - covered), sum(score for issue, score in scores.items() if issue not in covered),
                    max(scores.values(), default=0), sum(scores.values()))

        card = max(pending, key=rank)
        pending.remove(card)
        chosen.append(card)
        covered.update(issue for issue, hits in card["issues"].items() if hits)
    retained = {card["case_id"]: {} for card in chosen}
    for issue in issues:
        ranked = sorted(((card["case_id"], hit) for card in chosen for hit in card["issues"].get(issue, ())),
                        key=lambda pair: ("智能体核读" not in pair[1].get("retrieval_basis", ()), -pair[1]["score"]))
        if not ranked:
            continue
        pinned = [pair for pair in ranked if "智能体核读" in pair[1].get("retrieval_basis", ())]
        if len(pinned) >= 2:
            for key, hit in pinned:
                retained[key].setdefault(issue, []).append(hit)
            continue
        first = ranked[0]
        alternatives = [pair for pair in ranked[1:] if pair[1]["score"] >= first[1]["score"] - 0.15
                        and ("智能体核读" in first[1].get("retrieval_basis", ()) or pair[0] != first[0] or (pair[1].get("adverse_clues") and not first[1].get("adverse_clues")))]
        second = next((pair for pair in alternatives if bool(pair[1].get("adverse_clues"))
                       != bool(first[1].get("adverse_clues"))), None)
        for key, hit in (ranked[:1] + ([second or alternatives[0]] if alternatives else [])):
            retained[key].setdefault(issue, []).append(hit)
    return [{**card, "issues": retained[card["case_id"]]} for card in chosen if retained[card["case_id"]]]


def complete_case_search(context, reports, *, excluded=(), retrieval_trace=None):
    """Regroup initial and supplementary results before the analysis handoff."""
    latest = reports[-1]
    issues = {}
    candidates = {}
    rankings = {}
    cards = {}
    history = []
    excluded = {*excluded, *(tuple(entry) for report in reports for entry in report.get("excluded_slices", ()))}
    for report in reports:
        issues.update(report.get("issue_queries", {}))
        rankings.update(report.get("issue_rankings", {}))
        for issue, order in report.get("issue_candidates", {}).items():
            candidates[issue] = list(dict.fromkeys((*candidates.get(issue, ()), *order)))
        source = report
        if report.get("candidate_ref"):
            try:
                stored = context.load(report["candidate_ref"], "case-candidates")
                if stored.get("library_version") == latest["library_version"]:
                    source = stored
                    history.extend(stored.get("retrieval_trace", []))
            except (ValueError, OSError, ToolFailure):
                pass
        for case in source["cases"]:
            current = cards.setdefault(case["case_id"], {**case, "issues": {}})
            for issue, hits in case["issues"].items():
                issues.setdefault(issue, issue)
                by_slice = {item["slice_id"]: item for item in current["issues"].get(issue, ())}
                for hit in hits:
                    if "contents" not in hit and hit.get("event"):
                        legacy = {k: hit.get(k) or "" for k in ("event", "summary", "warning", "related_laws")}
                        hit = {k: v for k, v in hit.items() if k not in legacy}
                        hit["contents"] = slice_contents(dict(legacy, slice_id=hit["slice_id"]))
                    key = (case["case_id"], issue, hit["slice_id"])
                    if key not in excluded and (key[-1] not in by_slice or
                            ("智能体核读" in hit.get("retrieval_basis", ()), hit["score"]) >=
                            ("智能体核读" in by_slice[key[-1]].get("retrieval_basis", ()), by_slice[key[-1]]["score"])):
                        by_slice[key[-1]] = hit
                current["issues"][issue] = list(by_slice.values())
    selected = select_cases(cards.values(), issues)
    if selected:
        try:
            pinned = CaseLibrary.load(context.intake_dir, latest["library_version"])
            for card in selected:
                original = pinned.cases[card["case_id"]]
                if any(original[field] != card[field] for field in
                       ("docket", "contract_chain", "overview", "summary", "insights")):
                    raise ValueError("case mismatch")
                card["slices"] = {sid: {**raw, "contents": slice_contents(raw)}
                                  for sid, raw in original["slices"].items()}
                if not card["slices"]:
                    raise ValueError("empty case")
        except (KeyError, TypeError, ValueError, OSError):
            return SearchResult(status="unavailable", library_version=latest["library_version"],
                                gaps=("无法从锁定案例库核对完整人工切片。",))
    missing = [f"未找到与「{issue}」对应的可比人工切块。" for issue in issues
               if not any(row["issues"].get(issue) for row in selected)]
    degraded = tuple(dict.fromkeys(gap for row in reports for gap in row["gaps"] if not gap.startswith("未找到与「")))
    pool = context.save("case-candidates", {"library_version": latest["library_version"],
                                              "retrieval_trace": history + ([retrieval_trace] if retrieval_trace else []),
                                              "cases": list(cards.values())})
    report = CaseSearchReport.model_validate_json(json.dumps({
        **latest, "cases": selected, "issue_queries": issues, "issue_candidates": candidates, "issue_rankings": rankings,
        "candidate_order": list(dict.fromkeys(key for order in candidates.values() for key in order)),
        "candidate_ref": pool, "excluded_slices": sorted(excluded), "gaps": [*degraded, *missing],
    }, ensure_ascii=False))
    ref = context.save("case-search", report.model_dump(mode="json", exclude_none=True))
    return SearchResult(status="partial" if report.gaps else "ok", source_refs=tuple(
        f"{report.library_version}:{case.case_id}" for case in report.cases),
        detail_refs=(ref,), gaps=report.gaps, library_version=report.library_version, case_delivery_consolidated=True)


class CaseRetrievalAgent:
    """Recall case cards by issue, then locate and retrieve slices within shortlisted cases."""

    def __init__(self, data_dir: Path, model_dir: Path | None = None):
        self.data_dir = data_dir
        self.model_dir = model_dir or data_dir / "models" / "bge-m3-int8"
        self.reranker = LocalReranker(self.model_dir)

    def __call__(self, task: SearchTask) -> SearchResult:
        try:
            return self.search(task)
        except (ToolFailure, ValidationError) as error:
            reason = str(error) if isinstance(error, ToolFailure) else "案例交付未通过结构校验。"
            return SearchResult(status="unavailable", gaps=(reason,), library_version=task.case_library_version)

    def search(self, task: SearchTask) -> SearchResult:
        try:
            library = CaseLibrary.load(self.data_dir, task.case_library_version)
            matter = self.data_dir / UUID(task.claim.matter_id).hex
        except (KeyError, OSError, ValueError):
            return SearchResult(status="unavailable", gaps=("指定的内置案例库不可用。",),
                                library_version=task.case_library_version)
        context = ToolContext(task.claim, self.data_dir, matter / "artifacts")
        stages = {}
        tools = build_case_tools(library, self.model_dir, trace=stages)

        def call(tool, **arguments):
            return tools.invoke(tool, arguments, context)

        issues = self.prepare(task, context)
        candidate_by_issue = {}
        card_hits = {}
        degraded = False
        reranked = False
        rankings = {}
        statement = task.claim.statement.strip()
        queries = list(dict.fromkeys(issues.values()))
        sparse, sparse_status = slice_bm25(library, queries)
        trace = {"bm25": sparse_status, "queries": {}, "issues": {}}
        if statement and not task.follow_up:
            queries.insert(0, statement)
        for query in dict.fromkeys(queries):
            result = call("search_cases", query=query)
            degraded |= result["backend"] != "qdrant_hybrid"
            shortlist = result["case_ids"][:CARD_SHORTLIST]
            order = self.reranker.rank(query, [
                library.cases[key]["overview"] + "\n" + library.cases[key]["insights"][:260] for key in shortlist
            ])
            if order is not None:
                shortlist = [shortlist[index] for index in order]
                reranked = True
            trace["queries"][query] = {"backend": result["backend"], "reranked": order is not None,
                                       "initial": result["case_ids"][:CARD_SHORTLIST], "final": shortlist}
            rankings[query] = shortlist

        # Give the narrative and the combined issue ranking one vote each.
        by_issue = merge_rankings(rankings[q] for q in dict.fromkeys(issues.values()))
        shortlist = merge_rankings((rankings.get(statement, ()), by_issue))[:CASE_LIMIT]
        for issue, query in issues.items():
            # A second issue-specific case may be inspected, without expanding final delivery.
            candidates = list(dict.fromkeys([*shortlist, *rankings[query][:2]]))
            trace["issues"][issue] = {"query": query, "admitted": candidates, "slices": {}}
            candidate_by_issue[issue] = candidates
            for key in candidates:
                hits = call("search_slices", case_id=key, issue=query)["hits"]
                for sid, stage in stages.get((query, key), {}).items():
                    trace["issues"][issue]["slices"][sid] = {
                        **stage, "bm25_rank": sparse.get(query, {}).get(sid)}
                if query != issue:
                    for hit in hits:
                        if not qualify(issue, library.cases[key]["slices"][hit["slice_id"]]):
                            trace["issues"][issue]["slices"][hit["slice_id"]]["stage"] = "original_rule_rejected"
                    hits = [h for h in hits if trace["issues"][issue]["slices"][h["slice_id"]]["stage"] == "eligible"]
                if hits:
                    card_hits.setdefault(key, {})[issue] = hits

        cards = []
        for key, matches in card_hits.items():
            card = call("graph_expand", case_id=key)
            card.pop("slice_ids")
            card["issues"] = {}
            for issue, hits in matches.items():
                selected = []
                for hit in hits:
                    raw = call("read_slice", case_id=key, slice_id=hit["slice_id"])
                    selected.append({
                        **{field: raw[field] for field in ("slice_id", "keywords", "responsibility", "contents")},
                        **hit, "case_rank": rankings[issues[issue]].index(key) + 1
                        if key in rankings[issues[issue]] else None,
                        "comparison": comparison_details(issue, raw, hit),
                    })
                card["issues"][issue] = selected
            cards.append(card)
        gaps = []
        if degraded:
            gaps.append("案例混合索引不可用，已使用案卡关键词匹配。")
        if sparse_status == "unavailable":
            gaps.append("案内 BM25 不可用，未取得稀疏复核排名。")
        if any(s["dense_backend"] == "unavailable" for group in stages.values() for s in group.values()):
            gaps.append("部分案内语义补查失败，请结合切块目录核验。")
        report = CaseSearchReport(library_version=library.version, query=task.follow_up or "按争点查询",
                                  backend="case_card_fallback" if degraded else "qdrant_hybrid",
                                  candidate_order=tuple(dict.fromkeys(key for keys in candidate_by_issue.values() for key in keys)),
                                  issue_rankings={i: tuple(rankings[q]) for i, q in issues.items()},
                                  issue_queries=issues, issue_candidates={key: tuple(value) for key, value in candidate_by_issue.items()},
                                  rerank_backend="bge-reranker-v2-m3-int8" if reranked else "rules",
                                  cases=tuple(CaseDetail.model_validate_json(json.dumps(card, ensure_ascii=False))
                                              for card in cards),
                                  gaps=tuple(gaps))
        prior = []
        for ref in task.prior_case_detail_refs:
            try:
                previous = context.load(ref, "case-search")
            except (OSError, ValueError, ToolFailure):
                return SearchResult(status="unavailable", library_version=library.version,
                                    gaps=("无法读取原案例结果，未合并补检。",))
            if previous.get("library_version") != library.version:
                return SearchResult(status="unavailable", library_version=library.version,
                                    gaps=("原案例结果与补检库版本不一致，未合并补检。",))
            prior.append(previous)
        return complete_case_search(context, [*prior, report.model_dump(mode="json", exclude_none=True)],
                                    retrieval_trace=trace)

    @staticmethod
    def prepare(task, context):
        if task.follow_up:
            query = " ".join((task.follow_up, *(reply.answer.text for reply in task.replies)))
            return {task.case_follow_up_issue or task.follow_up: query}
        events = []
        if task.intake.matter_ref:
            try:
                events = context.load(task.intake.matter_ref, "matter").get("event_responsibilities", [])
            except (KeyError, OSError, ValueError, ToolFailure):
                pass
        labels = [row["event_keyword"] for row in events if row.get("event_keyword")]
        return {issue: issue for issue in (labels or task.intake.search_terms or (task.claim.statement,))}
