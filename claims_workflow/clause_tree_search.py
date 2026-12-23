"""合同侧五级树检索：关键词与语义双路召回 + 同号去重 + 12 条封顶。"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Iterable

from claims_workflow.clause_tree import ACTIONS, OBJECTS, ClauseTree, _terms, compact
from claims_workflow.contracts import Contract
from claims_workflow.tools.contract_structure import is_scan_watermark


MAX_CLAUSES = 12
MIN_DIRECT = 3
RRF_K = 60
DIRECT_MIN_SCORE = 0.3
DIRECT_MIN_EVENT_TERMS = 2
# 语义阈值只做粗筛：对象/动作不匹配的条款在阈值之前就被剔除。
DENSE_DIRECT_SCORE = 0.6


class IssueTriple(Contract):
    """同一争点的事件、发包人责任和承包人义务。"""

    event_keyword: str
    employer_keyword: str = ""
    contractor_keyword: str = ""

    @property
    def text(self) -> str:
        return " ".join(item for item in (self.event_keyword, self.employer_keyword, self.contractor_keyword) if item)

    def routes(self) -> list[tuple[str, str]]:
        return [(name, text) for name, text in (
            ("事由", self.event_keyword), ("发包人责任", self.employer_keyword),
            ("承包人义务", self.contractor_keyword)) if text]


class RoutePlan(Contract):
    name: str
    text: str
    objects: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    phrases: tuple[str, ...] = ()


class QueryPlan(Contract):
    issue: str
    terms: tuple[str, ...] = ()
    event_terms: tuple[str, ...] = ()
    objects: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    routes: tuple[RoutePlan, ...] = ()


class UnitHit(Contract):
    unit_id: str
    number: str
    path: tuple[str, ...]
    relevance: str
    via: tuple[str, ...]
    overlap: int
    score: float = 0.0
    object: str | None = None
    action: str | None = None
    sibling_of: str | None = None


class IssueRecall(Contract):
    issue: str
    plan: QueryPlan
    hits: tuple[UnitHit, ...]
    direct_count: int
    candidate_count: int
    overridden_count: int = 0
    suppressed_identical: int = 0
    sibling_truncated: bool = False
    evidence_insufficient: bool = False
    gaps: tuple[str, ...] = ()


class MergedUnit(Contract):
    unit_id: str
    number: str
    path: tuple[str, ...]
    relevance: str
    issues: tuple[str, ...]


def _core_words(text: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """去掉责任/义务后缀，按连接词切段，抽出对象、动作的字面词与短语。"""
    body = re.sub(r"(责任|义务|程序|要求|约定)$", "", text.strip())
    objects, actions, phrases = [], [], []
    for segment in re.split(r"[与和及、，,；;\s]+", body):
        if not segment:
            continue
        for pattern in OBJECTS.values():
            objects.extend(match.group() for match in re.finditer(pattern, segment))
        for pattern in ACTIONS.values():
            actions.extend(match.group() for match in re.finditer(pattern, segment))
        if 2 <= len(segment) <= 8:
            phrases.append(segment)
    return tuple(dict.fromkeys(objects)), tuple(dict.fromkeys(actions)), tuple(dict.fromkeys(phrases))


def compile_query(triple: IssueTriple) -> QueryPlan:
    routes = []
    for name, text in triple.routes():
        objects, actions, phrases = _core_words(text)
        routes.append(RoutePlan(name=name, text=text, objects=objects, actions=actions, phrases=phrases))
    return QueryPlan(
        issue=triple.event_keyword,
        terms=tuple(sorted(_terms(triple.text))),
        event_terms=tuple(sorted(_terms(triple.event_keyword))),
        objects=tuple(sorted({name for name, pattern in OBJECTS.items() if re.search(pattern, triple.text)})),
        actions=tuple(sorted({name for name, pattern in ACTIONS.items() if re.search(pattern, triple.text)})),
        routes=tuple(routes),
    )


def _unit_terms(tree: ClauseTree) -> dict[str, set[str]]:
    return {unit_id: _terms(unit.text) | _terms(" ".join(unit.path)) | _terms(unit.number)
            for unit_id, unit in tree.units.items()}


def _idf(unit_terms: dict[str, set[str]]) -> dict[str, float]:
    document_frequency = Counter(term for words in unit_terms.values() for term in words)
    total = len(unit_terms)
    return {term: math.log((total + 1) / (count + 1)) + 1.0 for term, count in document_frequency.items()}


def _score(terms: set[str], event_terms: set[str], words: set[str], idf: dict[str, float]) -> tuple[float, int]:
    matched = terms & words
    if not matched:
        return 0.0, 0
    total = sum(idf.get(term, 1.0) for term in terms) or 1.0
    event_total = sum(idf.get(term, 1.0) for term in event_terms) or 1.0
    event_hit = matched & event_terms
    return (0.7 * sum(idf.get(term, 1.0) for term in event_hit) / event_total
            + 0.3 * sum(idf.get(term, 1.0) for term in matched) / total), len(event_hit)


def _normalize(text: str) -> str:
    return compact("\n".join(line for line in text.splitlines() if not is_scan_watermark(line)))


def dedupe_units(tree: ClauseTree) -> dict[str, tuple[str, str]]:
    """同号跨文档去重：专用优先；文本一致→通用直接不进候选，不一致→标记被覆盖。"""
    grouped: dict[str, list[str]] = defaultdict(list)
    for unit_id, unit in tree.units.items():
        grouped[unit.number].append(unit_id)
    suppressed: dict[str, tuple[str, str]] = {}
    for unit_ids in grouped.values():
        project = [item for item in unit_ids if item.startswith("P:")]
        general = [item for item in unit_ids if item.startswith("G:")]
        if not project or not general:
            continue
        for general_id in general:
            mode = ("identical" if _normalize(tree.units[general_id].text) == _normalize(tree.units[project[0]].text)
                    else "overridden")
            suppressed[general_id] = (project[0], mode)
    return suppressed


def _literal(route: RoutePlan, text: str) -> bool:
    if route.objects and not any(word in text for word in route.objects):
        return False
    if route.actions and not any(word in text for word in route.actions):
        return False
    if not route.objects and not route.actions:
        return any(phrase in text for phrase in route.phrases)
    return True


def search_issue(tree: ClauseTree, triple: IssueTriple, *, unit_terms=None, idf=None,
                 dense_scores: dict[str, float] | None = None,
                 suppressed: dict[str, tuple[str, str]] | None = None) -> IssueRecall:
    plan = compile_query(triple)
    terms = set(plan.terms)
    event_terms = set(plan.event_terms)
    unit_terms = unit_terms or _unit_terms(tree)
    idf = idf or _idf(unit_terms)
    dense_scores = dense_scores or {}
    suppressed = dedupe_units(tree) if suppressed is None else suppressed

    overlap = {unit_id: len(terms & words) for unit_id, words in unit_terms.items()}
    scores, event_hits = {}, {}
    for unit_id, words in unit_terms.items():
        scores[unit_id], event_hits[unit_id] = _score(terms, event_terms, words, idf)

    issue_objects, issue_actions = set(plan.objects), set(plan.actions)

    def matches(unit_id: str) -> bool:
        unit = tree.units[unit_id]
        if issue_objects and unit.object not in issue_objects:
            return False
        if issue_actions and unit.action not in issue_actions:
            return False
        return True

    live = [unit_id for unit_id in tree.units if unit_id not in suppressed]
    keyword_rank = sorted((key for key in live if scores[key] > 0),
                          key=lambda key: (-scores[key], key))[:MAX_CLAUSES]
    semantic_rank = sorted((key for key in live if key in dense_scores),
                           key=lambda key: (-dense_scores[key], key))[:MAX_CLAUSES]

    fusion: dict[str, float] = defaultdict(float)
    channels: dict[str, list[str]] = defaultdict(list)
    for channel, ranking in (("关键词", keyword_rank), ("语义", semantic_rank)):
        for rank, key in enumerate(ranking, start=1):
            fusion[key] += 1 / (RRF_K + rank)
            channels[key].append(channel)
    ranked = sorted(fusion, key=lambda key: -fusion[key])

    hits = []
    for unit_id in ranked[:MAX_CLAUSES]:
        unit = tree.units[unit_id]
        lexical_evidence = scores[unit_id] >= DIRECT_MIN_SCORE and event_hits[unit_id] >= DIRECT_MIN_EVENT_TERMS
        semantic_evidence = dense_scores.get(unit_id, 0.0) >= DENSE_DIRECT_SCORE
        direct = (matches(unit_id) and (lexical_evidence or semantic_evidence)
                  and any(_literal(route, unit.text) for route in plan.routes))
        hits.append(UnitHit(unit_id=unit_id, number=unit.number, path=unit.path,
                            relevance="direct" if direct else "supporting",
                            via=tuple(channels[unit_id]), overlap=overlap[unit_id],
                            score=round(fusion[unit_id], 6), object=unit.object, action=unit.action))

    gaps = []
    direct_count = sum(hit.relevance == "direct" for hit in hits)
    insufficient = direct_count < MIN_DIRECT
    if insufficient:
        gaps.append(f"争点「{triple.event_keyword}」找到 {direct_count} 条直接相关条款，未达 {MIN_DIRECT} 条。")
    overridden = [item for item, (_, mode) in suppressed.items() if mode == "overridden"]
    identical = [item for item, (_, mode) in suppressed.items() if mode == "identical"]
    if overridden:
        gaps.append(f"另有 {len(overridden)} 条通用条款与专用条款同号且文本不一致，标记为被覆盖，未并列作为证据。")
    return IssueRecall(issue=triple.event_keyword, plan=plan, hits=tuple(hits),
                       direct_count=direct_count,
                       candidate_count=len(ranked), overridden_count=len(overridden),
                       suppressed_identical=len(identical),
                       evidence_insufficient=insufficient, gaps=tuple(gaps))


def search(tree: ClauseTree, triples: Iterable[IssueTriple], *,
           dense: dict[str, dict[str, float]] | None = None) -> list[IssueRecall]:
    unit_terms = _unit_terms(tree)
    idf = _idf(unit_terms)
    suppressed = dedupe_units(tree)
    dense = dense or {}
    return [search_issue(tree, triple, unit_terms=unit_terms, idf=idf, suppressed=suppressed,
                         dense_scores=dense.get(triple.event_keyword)) for triple in triples]


def merge(recalls: Iterable[IssueRecall]) -> list[MergedUnit]:
    """跨争点去重：同一单元只出现一次，挂全部争点标签，等级取最高。"""
    merged: dict[str, MergedUnit] = {}
    order = {"direct": 0, "supporting": 1}
    for recall in recalls:
        for hit in recall.hits:
            current = merged.get(hit.unit_id)
            if current is None:
                merged[hit.unit_id] = MergedUnit(unit_id=hit.unit_id, number=hit.number, path=hit.path,
                                                 relevance=hit.relevance, issues=(recall.issue,))
                continue
            relevance = hit.relevance if order[hit.relevance] < order[current.relevance] else current.relevance
            issues = current.issues if recall.issue in current.issues else (*current.issues, recall.issue)
            merged[hit.unit_id] = current.model_copy(update={"relevance": relevance, "issues": issues})
    return sorted(merged.values(), key=lambda item: (order[item.relevance], item.number))
