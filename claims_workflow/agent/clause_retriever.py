import re
import json
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from sqlite3 import DatabaseError
from threading import Lock
from uuid import UUID

from pydantic import TypeAdapter

from claims_workflow.tools.contract_structure import attachment_filename
from claims_workflow.clause_contracts import (ClauseApplicability, ClauseCoverage, ClauseDocumentCoverage, ClauseHit, ClauseIssueResult,
                               ClauseSearchReport, ClauseReference, ClauseConflict, IssueHit)
from claims_workflow.tools.clause_repository import (ClauseRepository, PRIORITY, QUALIFIED_NUMBER, normalized_number,
                                normalized_text, path_number, qualified_path, reference_mentions)
from claims_workflow.tools.clause_vector_search import QdrantClauseSearch
from claims_workflow.contracts import RunInput, SearchResult, SearchTask
from claims_workflow.tools.frontend_tools import ToolContext, ToolFailure
from claims_workflow.tools.frontend_backends import QdrantIndexer
from claims_workflow.tools.general_terms import load_version, version_dir
from claims_workflow.tools.rerank import LocalReranker


TOPICS = {
    "开工与许可": r"开工|审批手续|规划许可|施工许可|场地移交|进场条件",
    "工期与停复工": r"停工|复工|暂停施工|恢复施工|停建|缓建|顺延|窝工|工期|减损|施工损失",
    "工程价款与结算": r"工程款|价款|进度款|付款|支付|计量|结算|预付款|催告",
    "质量与检查验收": r"工程质量|质量缺陷|质量不合格|检查验收|质量验收|竣工验收|检验|返工",
    "设计文件与图纸": r"图纸|设计文件|设计变更|设计交底|施工图",
    "维修与保证金": r"维修|修复|保修|缺陷责任|质保金|质量保证金",
    "解除与终止": r"解除合同|合同解除|合同目的|终止合同|合同终止|解除通知",
}
PROCEDURE = re.compile(r"索赔|索賠|逾期.{0,12}(?:通知|不予|失权)|送达|权利丧失|书面通知")
LIMIT = re.compile(r"免责|限责|风险分担|风险承担|除外|不得.{0,10}(?:索赔|赔偿)|不予赔偿|风险范围")
DISPUTE_PROCEDURE = re.compile(r"争议解决|争议评审|协商不成|仲裁委员会|人民法院")
BASE_CATEGORIES = ("索赔与通知程序", "免责与限制", "文件优先顺序", "争议解决")
CONTEXT_PATTERNS = dict(zip(BASE_CATEGORIES, (PROCEDURE, LIMIT, PRIORITY, DISPUTE_PROCEDURE), strict=True))
OPERATIVE = re.compile(r"应当|应在|应于|应由|应予|应按|应以|应及时|应立即|应书面|应附具|应报送|应通知|应向|"
                       r"须|不得|有权|负责|承担|承诺|视为|应支付|可要求|方可|不扣留")
CONDITIONS = re.compile(r"如因|因.{1,24}(?:导致|造成)|若|未能|未按|未在|未履行|无法|不具备|"
                        r"之日起|收到|验收后|验收合格|届满|达到|期满|次月.{0,6}日前|"
                        r"经.{1,15}(?:确认|批准)|\d+[%％日天月年]")
EMPLOYER_PAYMENT = re.compile(r"(?:发包人|甲方)(?:(?!承包人(?:应|须|负责)).){0,55}(?:付清|付款|支付.{0,18}(?:价款|款项|进度款|工程款))")
TERMINATION_RIGHT = re.compile(
    r"(?:有权|可以|方可|不得|无权|可单方|可书面通知|应当)[^。；]{0,56}(?:解除|终止)(?:本?合同|协议)|"
    r"(?:合同|协议)[^。；]{0,16}(?:自动解除|自动终止|即行解除|即行终止)"
)
ADMIN_STOP = r"行政.{0,8}停工|责令(?:停止施工|停工|暂停施工)"
OTHER_STOP = r"环境污染|(?:噪声|扬尘|环境保护).{0,18}(?:停工|暂停施工)|不可抗力"
PAYMENT_EXIT = r"退场|竣工清场"
TRIGGER = r"(?:经(?:审定|审核|批准|确认|验收)的?[^，,。；;]{0,16}|(?:如因|因|若|当)[^，,。；;]{2,50}(?=[，,。；;]|$))"
DEADLINE = r"(?:次月[^，,。；;]{0,8}日前|每月[^，,。；;]{0,8}日前|[0-9一二三四五六七八九十]+(?:个工作日|日|天|月)内)"
ACTOR = r"发包人|承包人|监理人|行政主管部门|主管部门|甲方|乙方"
ACTION = r"(?:应当|应在|应于|须|不得|有权|负责|承担|承诺|支付(?!申请|计划)|付清|责令)[^，,。；;]{1,48}"
CONSEQUENCE = r"(?:否则|逾期[^，,。；;]{0,10}|视为|不予赔偿|不予支付)[^，,。；;]{0,42}"


def assess_applicability(line, issue, category):
    def excerpt(pattern):
        match = re.search(pattern, line)
        return match.group() if match else None

    different = False
    gaps = ("核对条款约定与当前事项中相应事实是否吻合。",)
    if category == "工期与停复工" and re.search(ADMIN_STOP, issue):
        different = bool(re.search(OTHER_STOP, line) and not re.search(ADMIN_STOP, line))
        gaps = ("核对责令停工文书、停工原因、时间及复工情况。",)
    elif category == "工程价款与结算":
        different = bool(re.search(PAYMENT_EXIT, line) and not re.search(r"付款周期|次月|进度款.{0,16}期限", line))
        gaps = ("核对该期付款申请的提交、审定、到期及实际付款情况。",)
    elif category == "解除与终止":
        gaps = ("核对解除事由、催告或通知及其送达情况。",)
    return ClauseApplicability(
        actor=excerpt(ACTOR), trigger_condition=excerpt(TRIGGER), action=excerpt(ACTION),
        deadline=excerpt(DEADLINE), consequence=excerpt(CONSEQUENCE),
        status="触发条件不同" if different else "待核", fact_gaps=() if different else gaps,
    )


# Refine common issues before falling back to broad topic patterns.
SPECIFIC_QUERIES = (
    ("开工与许可", r"规划许可", r"规划许可(?:证)?"),
    ("开工与许可", r"施工许可", r"施工许可证|施工许可手续"),
    ("开工与许可", r"补办|补证", r"补办|补证|限期.{0,8}办理"),
    ("工期与停复工", r"停工|暂停施工|停建", r"停工|暂停施工|停建|复工|恢复施工|窝工"),
    ("工期与停复工", ADMIN_STOP, ADMIN_STOP),
    ("工程价款与结算", r"付款|支付|价款|工程款", r"工程款|价款|进度款|付款|支付|计量|结算|预付款"),
    ("维修与保证金", r"质保金|质量保证金|保证金", r"质保金|质量保证金|保证金"),
    ("解除与终止", r"解除|终止", r"解除合同|合同解除|终止合同|合同终止|解除本合同|解除权|有权解除"),
)
REQUIRES_CONDITION = {"工程价款与结算", "解除与终止"}
RRF_K = 60
SOURCE_RECALL_LIMIT = 12
ISSUE_DELIVERY_LIMIT = 12
MATTER_DELIVERY_LIMIT = 24
_LOCAL_SEARCH_LOCK = Lock()


@dataclass
class ClauseRecall:
    hits: list[list[str]]
    gaps: list[str]
    keyword_only_ids: set[str]
    ranks: dict | None = None


@dataclass(frozen=True)
class DeliveryCandidate:
    clause: ClauseHit
    hit: IssueHit
    evidence_queries: tuple[str, ...]
    review_only: bool = False


CANDIDATES = TypeAdapter(list[tuple[ClauseIssueResult, list[DeliveryCandidate]]])


def apply_reviews(deliveries, reviews):
    revised = []
    for issue, candidates in deliveries:
        kept = []
        for candidate in candidates:
            decision = reviews.get((issue.issue, candidate.clause.clause_id))
            if decision == "exclude" or (candidate.review_only and not decision):
                continue
            if decision == "direct":
                hit = candidate.hit.model_copy(update={"relevance": "direct"})
                candidate = DeliveryCandidate(candidate.clause, hit, candidate.evidence_queries)
            if decision in ("supporting", "adverse"):
                hit = candidate.hit.model_copy(update={"relevance": "supporting", "adverse": decision == "adverse"})
                candidate = DeliveryCandidate(candidate.clause, hit, ())
            kept.append(candidate)
        def priority(row):
            decision = reviews.get((issue.issue, row.clause.clause_id))
            return (decision != "direct", row.hit.relevance != "direct", decision != "adverse")
        revised.append((issue, sorted(kept, key=priority)))
    return revised


def combine_candidates(rounds):
    """Retain query coverage and within-round rank. A direct hit upgrades earlier support."""
    grouped = {}
    for issue, candidates in rounds:
        previous, pool = grouped.setdefault(issue.issue, (issue, {}))
        queries = tuple(dict.fromkeys((*previous.queries, *issue.queries)))
        checked = tuple(dict.fromkeys((*previous.categories_unverified, *issue.categories_found,
                                       *issue.categories_unverified)))
        grouped[issue.issue] = (previous.model_copy(update={
            "queries": queries, "hits": (), "categories_unverified": checked,
            "rerank_backend": previous.rerank_backend if issue.rerank_backend == "rules" else issue.rerank_backend,
        }), pool)
        for candidate in candidates:
            clause = candidate.clause
            if (clause.section_kind == "attachment" or clause.contract_part == "attachment"
                    or attachment_filename(clause.document_name)):
                continue
            key = clause.clause_id
            old = pool.get(key)
            if old and candidate.review_only and not old.review_only:
                continue
            if old is None or not old.evidence_queries:
                pool[key] = candidate
            elif candidate.evidence_queries:
                hit = old.hit.model_copy(update={
                    "evidence": tuple(dict.fromkeys((*old.hit.evidence, *candidate.hit.evidence))),
                    "categories": tuple(dict.fromkeys((*old.hit.categories, *candidate.hit.categories))),
                })
                pool[key] = DeliveryCandidate(old.clause, hit, tuple(dict.fromkeys(
                    (*old.evidence_queries, *candidate.evidence_queries))))
    return [(issue, sorted(pool.values(), key=lambda item: not item.evidence_queries))
            for issue, pool in grouped.values()]


def select_delivery(issues, prior_refs, reviews=None):
    selected = [{} for _ in issues]
    used = set(prior_refs)

    def retain(index, candidate):
        key = candidate.clause.clause_id
        if len(selected[index]) >= ISSUE_DELIVERY_LIMIT or (key not in used and len(used) >= MATTER_DELIVERY_LIMIT):
            return
        selected[index][key] = candidate
        used.add(key)

    # Reserve all reviewed items before filling remaining slots by query.
    if reviews:
        for index, (issue, candidates) in enumerate(issues):
            for item in candidates:
                if reviews.get((issue.issue, item.clause.clause_id)) in ("direct", "supporting", "adverse"):
                    retain(index, item)

    # Give each issue one slot before additional queries exhaust the matter budget.
    for index, (_, candidates) in enumerate(issues):
        if selected[index]:
            continue
        ranked = sorted(candidates, key=lambda row: row.hit.relevance != "direct")
        for candidate in ranked:
            retain(index, candidate)
            if selected[index]:
                break

    # Reserve a direct hit for each independent query before filling spare slots.
    for batch in zip_longest(*(tuple(dict.fromkeys(issue.queries)) for issue, _ in issues)):
        for index, query in enumerate(batch):
            if query is None:
                continue
            _, candidates = issues[index]
            matching = [item for item in candidates if query in item.evidence_queries]
            choice = next((item for item in matching if item.clause.clause_id in selected[index]), None)
            if choice is None and matching:
                # Prefer a high-ranked unit that also covers other as-yet-uncovered queries.
                uncovered = set(issues[index][0].queries)
                for item in selected[index].values():
                    uncovered.difference_update(item.evidence_queries)
                choice = max(matching, key=lambda item: (
                    len(uncovered.intersection(item.evidence_queries)), item.clause.clause_id in used))
            if choice is not None:
                retain(index, choice)
                if choice.clause.clause_id not in selected[index]:
                    shared = next((item for item in matching if item.clause.clause_id in used), None)
                    if shared:
                        retain(index, shared)

    for relevance in ("direct", "supporting"):
        for batch in zip_longest(*([item for item in candidates if item.hit.relevance == relevance]
                                   for _, candidates in issues)):
            for index, item in enumerate(batch):
                if item is not None:
                    retain(index, item)
    return selected


def merge_rankings(rankings):
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


class LocalHybridSearch:
    def __init__(self, index_dir: Path, model_dir: Path, data_dir: Path):
        self.index_dir = index_dir
        self.model_dir = model_dir
        self.data_dir = data_dir

    def __call__(self, task: SearchTask, manifest: dict, queries: list[str]) -> ClauseRecall:
        from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OnnxFailure, RuntimeException as OnnxRuntimeError
        from qdrant_client import QdrantClient

        ranks = {}
        sources = []
        gaps = []
        if not manifest.get("empty_project"):
            sources.append(("项目合同", self.index_dir, task, manifest))
        if version := manifest.get("general_terms", {}).get("version"):
            try:
                library = load_version(self.data_dir, version)
                claim = RunInput.model_validate_json(json.dumps(library["scope"]))
                sources.append(("通用条款", version_dir(self.data_dir, version) / "qdrant",
                                task.model_copy(update={"claim": claim}), library["index"]))
            except (KeyError, OSError, TypeError, ValueError):
                gaps.append("事项锁定的通用条款库不可读，保留项目合同检索。")
        # Qdrant local storage can only have one open client for a directory.
        with _LOCAL_SEARCH_LOCK, ExitStack() as stack:
            results = [[] for _ in queries]
            encoders = {}
            unavailable_encoders = set()
            keyword_only_ids = set()
            for label, path, scoped_task, index in sources:
                if not path.is_dir():
                    gaps.append(f"{label}索引目录不存在，该来源未能参与本轮召回。")
                    continue
                try:
                    client = stack.enter_context(closing(QdrantClient(path=str(path))))
                except (DatabaseError, KeyError, OSError, RuntimeError, TypeError, ValueError):
                    gaps.append(f"{label}索引无法打开，该来源未能参与本轮召回。")
                    continue
                model = index["dense_model"]
                dense_rows = keyword_rows = None
                try:
                    if model in unavailable_encoders:
                        raise ValueError("编码器初始化失败")
                    if model not in encoders:
                        try:
                            encoders[model] = QdrantClauseSearch.local_models(client, self.model_dir, model)
                        except (ImportError, OSError, RuntimeError, ValueError, OnnxFailure, OnnxRuntimeError):
                            unavailable_encoders.add(model)
                            raise
                    searcher = QdrantClauseSearch(client, encoders[model].dense, None, dense_model=model)
                    dense_rows = searcher.search(scoped_task, index, queries, limit=SOURCE_RECALL_LIMIT, fusion="dense")
                except (ImportError, OSError, RuntimeError, ValueError, ToolFailure, OnnxFailure, OnnxRuntimeError):
                    gaps.append(f"{label}稠密向量不可用，尝试 BM25 关键词检索。")

                try:
                    sparse = encoders[model].sparse if model in encoders else QdrantIndexer.local_bm25()
                    searcher = QdrantClauseSearch(client, None, sparse)
                    keyword_rows = searcher.search_keyword_postings(scoped_task, index, queries, limit=SOURCE_RECALL_LIMIT)
                except (ImportError, OSError, RuntimeError, ValueError, ToolFailure):
                    gaps.append(f"{label}关键词倒排不可用，保留可用的语义召回。")

                if dense_rows is None and keyword_rows is not None:
                    keyword_only_ids.update(child for row in keyword_rows for child in row)
                for query, result, dense, keyword in zip(queries, results, dense_rows or [[] for _ in queries],
                                                  keyword_rows or [[] for _ in queries], strict=True):
                    for channel, ids in (("dense", dense), ("bm25", keyword)):
                        for position, cid in enumerate(ids, 1):
                            ranks.setdefault(query, {}).setdefault(cid, {})[channel] = position
                    result.append(merge_rankings((dense, keyword))[:SOURCE_RECALL_LIMIT])
            return ClauseRecall([merge_rankings(rankings) for rankings in results], gaps, keyword_only_ids, ranks)


class ClauseRetrievalAgent:
    """合同检索的五段执行规范。

    角色与规则：在本事项固定合同快照内定位条款，保留原文与层级。
    当前任务：围绕争点做关键词和语义召回，归并命中子块并还原原文位置。
    边界：共享通用条款使用快照指定版本；解析和适用缺口作为状态交付。
    样例：用“经审定的进度款支付期限”查找条款，从命中原文读取条号与页码。
    结构化字段：输入 SearchTask，返回 SearchResult，明细写入 ClauseSearchReport。
    """

    def __init__(self, data_dir: Path, hybrid_search: Callable, *, reference_depth: int = 2, reranker=None):
        self.data_dir = data_dir
        self.hybrid_search = hybrid_search
        self.reference_depth = reference_depth
        self.reranker = reranker

    @classmethod
    def local(cls, data_dir: Path, *, index_dir: Path | None = None, model_dir: Path | None = None):
        model_dir = model_dir or data_dir / "models" / "bge-m3-int8"
        return cls(data_dir, LocalHybridSearch(index_dir or data_dir / "qdrant", model_dir, data_dir),
                   reranker=LocalReranker(model_dir))

    def __call__(self, task: SearchTask, *, review=None) -> SearchResult:
        if not task.intake.contract_snapshot_ref:
            return SearchResult(status="unavailable", gaps=("未发布合同索引快照，无法核查本事项合同。",))
        try:
            matter_dir = self.data_dir / UUID(task.claim.matter_id).hex
            context = ToolContext(task.claim, self.data_dir, matter_dir / "artifacts")
            names = ClauseRepository.read_document_names(matter_dir, task.claim.document_ids)
            repository = ClauseRepository(context, task.intake, names)
            issues, missing_facts = ([], []) if review else self.prepare_issues(task, context)
        except (KeyError, OSError, TypeError, ValueError, ToolFailure) as error:
            note = str(error) if isinstance(error, ToolFailure) else "本事项合同快照或结构化产物无法读取。"
            return SearchResult(status="unavailable", gaps=(note,))

        gaps = [*missing_facts, *repository.gaps]
        if not repository.parents:
            return SearchResult(status="unavailable", gaps=tuple(gaps or ["没有可检索的合同条款。"]))
        audit_ranks = {}
        keyword_only_ids = set()
        queries = list(dict.fromkeys(query for _, group in issues for query in group))
        try:
            matches = self.hybrid_search(task, repository.manifest, queries) if queries else []
            if isinstance(matches, ClauseRecall):
                gaps.extend(note for note in matches.gaps if note not in gaps)
                audit_ranks = matches.ranks or {}
                keyword_only_ids = matches.keyword_only_ids
                matches = matches.hits
            if len(matches) != len(queries):
                raise ToolFailure("search_output_mismatch", "混合检索返回的查询数不一致。")
        except (ImportError, KeyError, OSError, RuntimeError, ValueError, ToolFailure) as error:
            note = str(error) if isinstance(error, ToolFailure) else "混合索引暂不可用，本轮未取得双路召回结果。"
            gaps.append(note)
            matches = [[] for _ in queries]
        match_by_query = dict(zip(queries, matches, strict=True))

        categories = self.catalog_categories(repository)
        deliveries = []
        references = {}
        conflicts = {}
        special_addresses = {address for node in repository.nodes.values()
                             if repository.parents[repository.parent_for_clause[node["ordinal"]]].contract_part == "special"
                             and (address := self.clause_address(node))}
        special_addresses.update(address for child in repository.child_records.values()
                                 if repository.parents[child["parent_id"]].contract_part == "special"
                                 and (address := self.clause_address(child)))
        filtering = {}
        for query, ids in match_by_query.items():
            for key in ids:
                child = repository.child_records.get(key)
                if child is None or self.overridden_by_special(repository, child, special_addresses):
                    filtering.setdefault(query, {})[key] = "missing_child" if child is None else "special_override"
        match_by_query = {
            query: [key for key in ranking if key in repository.child_records
                    and not self.overridden_by_special(repository, repository.child_records[key], special_addresses)]
            for query, ranking in match_by_query.items()
        }
        for issue, group in issues:
            scored = set()
            child_ids, reranked, query_rankings = self.rank_issue(repository, group, match_by_query, scored)
            for query, ranking in query_rankings.items():
                for rank, cid in enumerate(ranking, 1):
                    audit_ranks.setdefault(query, {}).setdefault(cid, {}).update(
                        fused=match_by_query[query].index(cid) + 1, final=rank, reranked=(query, cid) in scored)
            issue_result, issue_refs, issue_conflicts = self.resolve_issue(
                repository, categories, issue, group[0], child_ids, queries=group,
                keyword_only_ids=keyword_only_ids)
            if reranked:
                issue_result = issue_result.model_copy(update={"rerank_backend": "bge-reranker-v2-m3-int8"})
            candidates = self.delivery_candidates(repository, issue_result, child_ids, query_rankings, special_addresses)
            deliveries.append((issue_result, candidates))
            if issue_result.path_lookup == "unmatched":
                gaps.append(f"未按指定层级定位合同条款：{issue}。")
            references.update({(link.source_ordinal, link.mention): link for link in issue_refs})
            conflicts.update({conflict.clause_ids: conflict for conflict in issue_conflicts})

        reviews = {}
        prior = []
        for ref in task.prior_clause_detail_refs:
            try:
                old = context.load(ref, "clause-search")
                if old["snapshot_ref"] != task.intake.contract_snapshot_ref:
                    raise ValueError("snapshot mismatch")
                if not old.get("candidate_ref"):
                    # Older snapshots only retained delivered units.
                    legacy = ClauseSearchReport.model_validate_json(json.dumps(old))
                    clauses = {row.clause_id: row for row in legacy.clauses}
                    for item in legacy.issues:
                        prior.append((item, [DeliveryCandidate(clauses[hit.clause_id], hit, tuple(
                            q for q, ids in item.query_evidence.items() if hit.clause_id in ids))
                            for hit in item.hits]))
                    references.update({(link.source_ordinal, link.mention): link for link in legacy.references})
                    conflicts.update({row.clause_ids: row for row in legacy.conflicts})
                    continue
                pool = context.load(old["candidate_ref"], "clause-candidates")
                if pool["snapshot"] != old["snapshot_ref"]:
                    raise ValueError("snapshot mismatch")
                for q, ranks in pool.get("ranks", {}).items():
                    audit_ranks.setdefault(q, ranks)
                for q, reasons in pool.get("filtering", {}).items():
                    filtering.setdefault(q, reasons)
                reviews.update({(i, c): d for i, c, d in pool.get("reviews", ())})
                prior.extend(CANDIDATES.validate_json(json.dumps(pool["rows"])))
                for link in pool["references"]:
                    references.setdefault((link["source_ordinal"], link["mention"]), ClauseReference.model_validate_json(json.dumps(link)))
                for conflict in pool["conflicts"]:
                    conflicts.setdefault(tuple(conflict["clause_ids"]), ClauseConflict.model_validate_json(json.dumps(conflict)))
                gaps.extend(note for note in pool["gaps"] if note not in gaps)
            except (KeyError, TypeError, OSError, ValueError, ToolFailure):
                return SearchResult(status="unavailable", gaps=("原合同候选不可读或快照不一致，保留原交付。",))
        deliveries = combine_candidates([*prior, *deliveries])
        if isinstance(review, list):
            reviews.update({(d.issue, d.ref): d.role for d in review})
        elif review:
            reviews[review.issue, review.clause_id] = review.decision
        pool_rows = CANDIDATES.dump_python(deliveries, mode="json")
        eligible = apply_reviews(deliveries, reviews)
        reservations = select_delivery(eligible, () if prior else task.prior_clause_refs, reviews)
        outcomes = {}
        for (issue, items), reserved in zip(deliveries, reservations, strict=True):
            reasons = outcomes[issue.issue] = {}
            for item in items:
                key = item.clause.clause_id
                if key in reserved:
                    reason = "delivered"
                elif reviews.get((issue.issue, key)) == "exclude":
                    reason = "excluded"
                elif item.review_only:
                    reason = "no_rule_support"
                else:
                    reason = "issue_limit" if len(reserved) >= ISSUE_DELIVERY_LIMIT else "matter_limit"
                reasons[key] = reason
        candidate_ref = context.save("clause-candidates", {
            "filtering": filtering, "outcomes": outcomes,
            "ranks": audit_ranks,
            "reviews": [[i, c, d] for (i, c), d in reviews.items()],
            "snapshot": task.intake.contract_snapshot_ref, "rows": pool_rows,
            "references": [row.model_dump(mode="json") for row in references.values()],
            "conflicts": [row.model_dump(mode="json") for row in conflicts.values()], "gaps": gaps,
        })
        issue_results = []
        delivered = {}
        for (issue, candidates), reserved in zip(eligible, reservations, strict=True):
            chosen = [item for item in candidates if item.clause.clause_id in reserved]
            delivered.update((item.clause.clause_id, item.clause) for item in chosen)
            query_evidence = {query: tuple(item.clause.clause_id for item in chosen if query in item.evidence_queries)
                              for query in issue.queries}
            missing_queries = [query for query, refs in query_evidence.items() if not refs]
            if missing_queries:
                gaps.append(f"争点「{issue.issue}」有 {len(missing_queries)} 个查询缺少可交付的直接合同依据。")

            found = {category for item in chosen for category in item.hit.categories}
            checked = dict.fromkeys((*issue.categories_found, *issue.categories_unverified))
            issue_results.append(issue.model_copy(update={
                "hits": tuple(item.hit for item in chosen), "query_evidence": query_evidence,
                "candidate_count": len(candidates),
                "categories_found": tuple(tag for tag in checked if tag in found),
                "categories_unverified": tuple(tag for tag in checked if tag not in found),
            }))

        indexed_docs = tuple(dict.fromkeys(parent.document_id for parent in repository.parents.values()))
        missing_docs = tuple(document_id for document_id in task.claim.document_ids
                             if document_id not in indexed_docs and document_id not in repository.reused_documents
                             and not attachment_filename(names.get(document_id, "")))
        if missing_docs:
            gaps.append(f"有 {len(missing_docs)} 份附件未进入合同快照，其合同相关性待核。")
        document_coverage, coverage_gaps = self.document_coverage(repository, names, task.intake.parsed_ref)
        gaps.extend(coverage_gaps)
        unresolved = sum(link.status != "resolved" for link in references.values())
        if unresolved:
            gaps.append(f"命中范围内 {unresolved} 处引用未确定唯一目标。")
        if any(item.categories_unverified for item in issue_results):
            gaps.append("部分争点的合同依据仍有待核类别，见争点覆盖记录。")
        report = ClauseSearchReport(
            candidate_ref=candidate_ref,
            snapshot_ref=task.intake.contract_snapshot_ref, status="partial" if gaps else "ok",
            index_version=repository.manifest.get("chunk_version"),
            clauses=tuple(delivered.values()),
            issues=tuple(issue_results), references=tuple(references.values()), conflicts=tuple(conflicts.values()),
            coverage=ClauseCoverage(indexed_documents=indexed_docs, missing_documents=missing_docs,
                                    documents=tuple(document_coverage),
                                    parents_scanned=len(repository.parents), reference_depth=self.reference_depth,
                                    stop_reason="已完成本快照的关键词与语义检索及原文定位。"),
            gaps=tuple(gaps),
            general_terms=repository.general_terms,
        )
        detail_ref = context.save("clause-search", report.delivery())
        return SearchResult(status=report.status, source_refs=tuple(clause.clause_id for clause in report.clauses),
                            detail_refs=(detail_ref,), gaps=report.gaps, clause_delivery_consolidated=True)

    def rank_issue(self, repository, queries, match_by_query, scored=None):
        by_query = {query: [key for key in dict.fromkeys(match_by_query[query]) if key in repository.child_records]
                    for query in dict.fromkeys(queries)}
        rankings = list(by_query.values())
        combined = merge_rankings(rankings)
        if not self.reranker:
            return combined, False, by_query

        # Rerank only candidates recalled by the respective query, inside the joint shortlist.
        shortlist = {ranking[0] for ranking in rankings if ranking}
        shortlist.update(combined[:16])
        reranked = False
        for query, ranking in zip(dict.fromkeys(queries), rankings, strict=True):
            candidates = [key for key in ranking if key in shortlist]
            order = self.reranker.rank(query, [repository.child_records[key]["embedding_text"] for key in candidates])
            if order is not None:
                reranked = True
                if scored is not None:
                    scored.update((query, key) for key in candidates)
                rankings_for_query = iter(candidates[index] for index in order)
                ranking[:] = [next(rankings_for_query) if key in shortlist else key for key in ranking]
        return (merge_rankings(rankings) if reranked else combined), reranked, by_query

    @staticmethod
    def clause_address(child):
        address = path_number(child["number"])
        if address:
            return address[0]
        # Numbered list items need their enclosing provision number as part of the address.
        number = normalized_text(child["number"])
        if re.fullmatch(r"[（(]\d+[）)]", number):
            for heading in reversed(child["path"][:-1]):
                if parent := path_number(heading):
                    return f"{parent[0]}:{number}"
        return None

    def overridden_by_special(self, repository, child, special_addresses):
        return (repository.parents[child["parent_id"]].contract_part == "general"
                and self.clause_address(child) in special_addresses)

    def delivery_candidates(self, repository, issue, child_ids, query_rankings, special_addresses):
        by_parent = {hit.clause_id: hit for hit in issue.hits}
        section_hits = {hit.clause_id: hit for hit in issue.hits if "条款号直查" in hit.methods}
        exact_nodes = {context.matched_node_id for hit in section_hits.values() for context in hit.contexts}
        if exact_nodes:
            child_ids = list(dict.fromkeys((*[key for key, child in repository.child_records.items()
                                             if child.get("node_id") in exact_nodes], *child_ids)))
        query_membership = {query: set(ids) for query, ids in query_rankings.items()}
        issue_topics = tuple(tag for tag, pattern in TOPICS.items() if re.search(pattern, normalized_text(issue.issue)))
        candidates = {}
        for child_id in child_ids:
            child = repository.child_records[child_id]
            if self.overridden_by_special(repository, child, special_addresses):
                continue
            parent_id = child["parent_id"]
            hit = by_parent[parent_id]
            node_id = child.get("node_id") or child_id
            if node_id in candidates:
                continue
            parent = repository.parents[parent_id]
            unit_nodes = [f"{child['document_id']}:{value}" for value in child.get("unit_ordinals", ())]
            kept_nodes = [key for key in unit_nodes if parent.contract_part != "general" or key not in repository.nodes
                          or self.clause_address(repository.nodes[key]) not in special_addresses]
            ordinal_nodes = {node_id, *kept_nodes}
            exact = node_id in exact_nodes
            evidence_queries = []
            evidence = []
            supporting = False
            for query, query_ids in query_membership.items():
                if child_id not in query_ids and not exact:
                    continue
                normalized = normalized_text(query)
                own_topics = tuple(tag for tag, pattern in TOPICS.items() if re.search(pattern, normalized))
                applicable = own_topics or issue_topics
                terms = {normalized, *(normalized_text(word) for word in query.split())}
                matched_rules, support = self.locate_evidence(repository, parent_id, applicable, query, terms, (),
                                                              unit_nodes=ordinal_nodes)
                primary = set(applicable or ("争点正文",))
                direct = [entry for entry in matched_rules if not primary.isdisjoint(entry.categories)
                          and (own_topics or normalized in normalized_text(entry.quote))]
                if direct or exact:
                    evidence_queries.append(query)
                    evidence.extend(direct)
                supporting |= any(entry.applicability is None or entry.applicability.status != "触发条件不同"
                                  for entry in (*matched_rules, *support))
                supporting |= exact
            # Retain filtered hits only in the scoped review pool. They cannot fill spare slots.
            node = repository.nodes.get(node_id)
            text = child["text"] if unit_nodes or not node else node["text"]
            if kept_nodes != unit_nodes:
                text = "\n".join(repository.nodes[key]["text"] for key in kept_nodes if key in repository.nodes)
            clause = parent.model_copy(update={"clause_id": node_id, "number": child["number"],
                                               "path": tuple(child["path"]), "text": text})
            candidates[node_id] = DeliveryCandidate(clause, hit.model_copy(update={
                "clause_id": node_id, "child_ids": (child_id,), "contexts": (),
                "relevance": "direct" if evidence_queries else "supporting", "evidence": tuple(evidence),
                "categories": tuple(dict.fromkeys(category for segment in evidence for category in segment.categories)),
            }), tuple(evidence_queries), review_only=not supporting)
        return sorted(candidates.values(), key=lambda item: (item.review_only, not item.evidence_queries))

    @staticmethod
    def document_coverage(repository, names, parsed_ref):
        indexed = {}
        for parent in repository.parents.values():
            indexed.setdefault(parent.document_id, set()).update(
                location.page for location in parent.source if location.page is not None
            )
        gaps = []
        records = {item["document_id"]: item for item in repository.manifest.get("page_coverage", ())}
        if parsed_ref:
            try:
                for item in repository.context.load(parsed_ref, "parsed"):
                    key = item["document_id"]
                    records[key] = {**records.get(key, {}), **item}
            except (KeyError, OSError, TypeError, ValueError, ToolFailure):
                gaps.append("解析质量记录不可读，无法核查 OCR 覆盖。")
        coverage = []
        for key, item in records.items():
            total = item.get("total_pages")
            missing = set(item.get("missing_pages") or ())
            all_pages = set(range(1, total + 1)) if total is not None else set()
            if "blocks" in item:
                parsed = {block["page"] for block in item["blocks"] if block.get("page") is not None}
                missing.update(all_pages - parsed)
            else:
                parsed = all_pages - missing
            entry = ClauseDocumentCoverage(
                document_id=key, document_name=names.get(key, key), total_pages=total,
                parsed_pages=tuple(sorted(parsed)), indexed_pages=tuple(sorted(indexed.get(key, ()))),
                missing_pages=tuple(sorted(missing)), low_confidence_pages=tuple(item.get("low_confidence_pages") or ()),
                parser_gaps=tuple(item.get("gaps", ())),
            )
            coverage.append(entry)
            if key not in indexed:
                continue
            if entry.missing_pages:
                pages = f"已提取 {len(parsed)}/{total} 页，" if total is not None else ""
                gaps.append(f"《{entry.document_name}》{pages}有 {len(entry.missing_pages)} 页未提取。")
            if entry.low_confidence_pages:
                gaps.append(f"《{entry.document_name}》有 {len(entry.low_confidence_pages)} 页解析置信度较低。")
            if entry.parser_gaps and not (entry.missing_pages or entry.low_confidence_pages):
                gaps.append(f"《{entry.document_name}》有 {len(entry.parser_gaps)} 条解析或 OCR 告警。")
        return tuple(coverage), gaps

    @staticmethod
    def prepare_issues(task: SearchTask, context: ToolContext):
        if task.follow_up:
            answers = " ".join(reply.answer.text for reply in task.replies)
            query = " ".join(filter(None, (task.follow_up, answers)))
            return [(task.clause_follow_up_issue or task.follow_up, (query,))], ()
        if task.intake.matter_ref:
            try:
                matter = context.load(task.intake.matter_ref, "matter")
                events = matter.get("event_responsibilities", []) if isinstance(matter, dict) else []
                if events:
                    return list(dict.fromkeys((item["event_keyword"], (
                        item["event_keyword"], item["employer_responsibility_keyword"], item["contractor_obligation_keyword"],
                    )) for item in events)), ()
            except (KeyError, OSError, ValueError, ToolFailure):
                pass
        terms = tuple(dict.fromkeys(task.intake.search_terms)) or (task.claim.statement,)
        return [(term, (term,)) for term in terms], ("缺少可读事件三元组，本轮采用前台检索词或事由。",)

    @staticmethod
    def catalog_categories(repository: ClauseRepository) -> dict[str, tuple[str, ...]]:
        categories = {}
        for key, parent in repository.parents.items():
            text = normalized_text(parent.text)
            tags = [name for name, pattern in TOPICS.items() if re.search(pattern, text)]
            for label, condition in (("索赔与通知程序", bool(PROCEDURE.search(text))),
                                     ("免责与限制", bool(LIMIT.search(text))),
                                     ("文件优先顺序", key in repository.priority_ids),
                                     ("争议解决", bool(DISPUTE_PROCEDURE.search(text)))):
                if condition:
                    tags.append(label)
            categories[key] = tuple(tags)
        return categories

    def resolve_issue(self, repository: ClauseRepository, categories, issue: str, query: str, child_ids: list[str], *,
                      keyword_only_ids=(), queries=()):
        methods: dict[str, list[str]] = {}
        matched_children: dict[str, list[str]] = {}
        child_rank: dict[str, int] = {}

        def record(clause_id, method):
            calls = methods.setdefault(clause_id, [])
            if method not in calls:
                calls.append(method)

        queries = queries or (query,)
        lookup = query if len(queries) == 1 else ""
        numbers = tuple(dict.fromkeys(normalized_number(number) for number in (lookup, *reference_mentions(lookup))))
        qualified = {}
        exact_numbers = {}
        hierarchy = qualified_path(lookup)
        # 历史显式定位入口只处理调用方已经提供的编号。
        if hierarchy:
            part, addresses, number = hierarchy
            for clause_id in repository.exact_path_lookup(part, addresses):
                record(clause_id, "条款路径直查")
                record(clause_id, "条款号直查")
                exact_numbers.setdefault(clause_id, set()).add(number)
        else:
            for match in QUALIFIED_NUMBER.finditer(lookup):
                qualified.setdefault(normalized_number(match[2]), set()).add(match[1])
            for number in numbers:
                for part in qualified.get(number, (None,)):
                    for clause_id in repository.exact_lookup(number, part=part):
                        record(clause_id, "条款号直查")
                        exact_numbers.setdefault(clause_id, set()).add(number)
        query_terms = {normalized_text(issue), *(normalized_text(word) for text in queries for word in text.split())}
        for rank, child_id in enumerate(dict.fromkeys(child_ids)):
            parent_id = repository.children.get(child_id)
            if parent_id:
                child_rank.setdefault(parent_id, rank)
                matched_children.setdefault(parent_id, []).append(child_id)
                record(parent_id, "BM25 子块命中" if child_id in keyword_only_ids else "混合检索子块命中")

        applicable = tuple(name for name, pattern in TOPICS.items() if re.search(pattern, normalized_text(issue)))
        references, conflicts = (), ()
        if exact_numbers:
            expanded, references = repository.expand_references(set(methods), depth=self.reference_depth)
            for clause_id in sorted(expanded):
                record(clause_id, "互引展开")
            conflicts = repository.detect_conflict(set(methods))
            for conflict in conflicts:
                for clause_id in conflict.clause_ids:
                    record(clause_id, "潜在改写或冲突")

        checked = (applicable or ("争点正文",)) + BASE_CATEGORIES
        found = set()
        hits = []
        primary = set(applicable or ("争点正文",))
        for key, items in methods.items():
            addressed = exact_numbers.get(key, ())
            unit_nodes = set()
            for child_id in matched_children.get(key, ()):
                child = repository.child_records[child_id]
                unit_nodes.update(f"{child['document_id']}:{ordinal}" for ordinal in child.get("unit_ordinals", ()))
            direct, supporting = self.locate_evidence(repository, key, applicable, issue, query_terms, addressed,
                                                      unit_nodes=unit_nodes if not addressed else ())
            direct.sort(key=lambda segment: (not self.matches_number(segment, addressed),
                                             primary.isdisjoint(segment.categories)))
            supporting.sort(key=lambda segment: not self.matches_number(segment, addressed))
            evidence = []
            represented = set()
            for entry in direct:
                if not set(entry.categories) <= represented:
                    evidence.append(entry)
                    represented.update(entry.categories)
            found.update(represented)
            direct_hit = bool(addressed and any(self.matches_number(segment, addressed) for segment in (*direct, *supporting))
                              or not primary.isdisjoint(represented))
            if not (direct or supporting) and matched_children.get(key):
                supporting = [repository.child_evidence(matched_children[key][0])]
            if supporting:
                evidence.extend(supporting[:max(1, 3 - len(evidence))])
            evidence.sort(key=lambda segment: not self.matches_number(segment, addressed))
            hits.append(IssueHit(
                clause_id=key, methods=tuple(items), child_ids=tuple(matched_children.get(key, ())),
                categories=categories[key], relevance="direct" if direct_hit else "supporting",
                evidence=tuple(evidence), contexts=tuple(repository.contexts(key, matched_children.get(key, ()), addressed)),
            ))
        hits.sort(key=lambda hit: (
            "条款号直查" not in hit.methods, hit.relevance != "direct",
            child_rank.get(hit.clause_id, len(child_ids)),
        ))
        return ClauseIssueResult(
            issue=issue, query=query, queries=queries,
            hits=tuple(hits),
            categories_found=tuple(tag for tag in checked if tag in found),
            categories_unverified=tuple(tag for tag in checked if tag not in found),
            path_lookup=("matched" if exact_numbers else "unmatched") if hierarchy else None,
        ), tuple(references), conflicts

    @staticmethod
    def matches_number(segment, numbers):
        return (bool(segment.clause_number) and normalized_number(segment.clause_number) in numbers
                or segment.article_number is not None
                and any(f"第{segment.article_number}{suffix}" in numbers for suffix in ("条", "款")))

    @staticmethod
    def locate_evidence(repository, key: str, applicable, issue, query_terms, numbers, *, unit_nodes=()):
        text_issue = normalized_text(issue)
        specific = {}
        for tag, trigger, required in SPECIFIC_QUERIES:
            if re.search(trigger, text_issue):
                specific.setdefault(tag, []).append(required)
        direct, supporting = [], []
        for segment in repository.segments[key]:
            if unit_nodes and segment.node_id not in unit_nodes:
                continue
            line = normalized_text(segment.quote)
            topic_matches = [tag for tag in applicable if re.search(TOPICS[tag], line)]
            context = [tag for tag, pattern in CONTEXT_PATTERNS.items() if pattern.search(line)]
            exact = ClauseRetrievalAgent.matches_number(segment, numbers)
            phrase = any(len(term) >= 2 and term in line for term in query_terms)
            if not (topic_matches or context or exact or phrase):
                continue
            assessments = {tag: assess_applicability(line, text_issue, tag) for tag in topic_matches}
            verified = []
            employer_payment = EMPLOYER_PAYMENT.search(line)
            if OPERATIVE.search(line) or employer_payment:
                verified = [tag for tag in topic_matches
                            if all(re.search(pattern, line) for pattern in specific.get(tag, ()))
                            and (tag not in REQUIRES_CONDITION or CONDITIONS.search(line))
                            and (tag != "工程价款与结算" or employer_payment)
                            and (tag != "解除与终止" or TERMINATION_RIGHT.search(line))
                            and assessments[tag].status != "触发条件不同"]
                if not applicable and (exact or phrase):
                    verified.append("争点正文")
                verified.extend(context)
            assessment = next((assessments[tag] for tag in verified if tag in assessments), None)
            if assessment is None:
                assessment = next(iter(assessments.values()), None)
            evidence = segment.model_copy(update={"categories": tuple(verified), "applicability": assessment})
            if verified:
                direct.append(evidence)
            else:
                supporting.append(evidence)
        return direct, supporting
