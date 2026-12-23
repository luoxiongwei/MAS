from collections import defaultdict
from collections.abc import Sequence
from math import log1p
from pathlib import Path

from claims_workflow.tools.frontend_backends import BGE_M3, QdrantIndexer
from claims_workflow.tools.frontend_tools import ToolFailure


class QdrantClauseSearch:
    def __init__(self, client, dense, sparse, *, dense_model=BGE_M3):
        self.client = client
        self.dense = dense
        self.sparse = sparse
        self.dense_model = dense_model

    @classmethod
    def local_models(cls, client, model_dir: Path, dense_model: str = BGE_M3):
        backend = QdrantIndexer.local_models(client, dense_model_dir=model_dir, offline=True, dense_model=dense_model)
        return cls(client, backend.dense, backend.sparse, dense_model=dense_model)

    def search_keyword_postings(self, task, manifest, queries, *, limit=12, level=None):
        """Build one scoped inverted index from the stored BM25 vectors and reuse it across queries."""
        from qdrant_client import models
        from qdrant_client.http.exceptions import ApiException

        claim = task.claim
        conditions = {"snapshot_key": manifest["key"], "project_id": claim.project_id,
                      "matter_id": claim.matter_id, "revision_id": claim.revision_id}
        if level and manifest.get("levels"):
            conditions["level"] = level
        scope = models.Filter(must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))
                                    for key, value in conditions.items()])
        postings = defaultdict(list)
        document_count = 0
        offset = None
        try:
            while True:
                points, offset = self.client.scroll(
                    manifest["collection"], scroll_filter=scope, limit=256, offset=offset,
                    with_payload=["child_id"], with_vectors=["bm25"],
                )
                for point in points:
                    vector = (point.vector or {}).get("bm25")
                    child_id = (point.payload or {}).get("child_id")
                    if vector is None or child_id is None:
                        continue
                    document_count += 1
                    for term, weight in zip(vector.indices, vector.values, strict=True):
                        postings[term].append((child_id, weight))
                if offset is None:
                    break

            rankings = []
            for vector in self.sparse.query_embed([QdrantIndexer.keyword_text(query) for query in queries]):
                scores = defaultdict(float)
                for term, query_weight in zip(vector.indices, vector.values, strict=True):
                    matches = postings.get(term)
                    if not matches:
                        continue
                    frequency = len(matches)
                    idf = log1p((document_count - frequency + 0.5) / (frequency + 0.5))
                    for child_id, weight in matches:
                        scores[child_id] += query_weight * idf * weight
                rankings.append(sorted(scores, key=lambda key: (-scores[key], key))[:limit])
            return rankings
        except (ApiException, KeyError, OSError, RuntimeError, ValueError) as error:
            raise ToolFailure("keyword_index_unavailable", "合同关键词倒排不可用。") from error

    def search(self, task, manifest: dict, queries: Sequence[str], *, limit: int = 12, use_dense=True,
               level: str | None = None, case_ids: Sequence[str] = (), fusion: str = "rrf",
               scores: bool = False):
        from qdrant_client import models
        from qdrant_client.http.exceptions import ApiException

        claim = task.claim
        if use_dense and (manifest["dense_model"] != self.dense_model
                          or manifest["dense_variant"] != getattr(self.dense, "variant", "custom")):
            raise ToolFailure("search_model_mismatch", "查询编码器与本次合同快照版本不一致。")
        conditions = {"snapshot_key": manifest["key"], "project_id": claim.project_id,
                      "matter_id": claim.matter_id, "revision_id": claim.revision_id}
        # 旧版案例库没有分层字段，只有声明了 levels 的索引才允许按层过滤。
        if level and manifest.get("levels"):
            conditions["level"] = level
        must = [models.FieldCondition(key=key, match=models.MatchValue(value=value))
                for key, value in conditions.items()]
        if case_ids:
            must.append(models.FieldCondition(key="case_id", match=models.MatchAny(any=list(case_ids))))
        scope = models.Filter(must=must)
        try:
            dense_vectors = self.dense.embed(list(queries)) if use_dense else [None] * len(queries)
            sparse_vectors = (self.sparse.query_embed([QdrantIndexer.keyword_text(query) for query in queries])
                              if fusion != "dense" else [None] * len(queries))
            matches = []
            for dense, sparse in zip(dense_vectors, sparse_vectors, strict=True):
                prefetch = []
                if dense is not None:
                    prefetch.append(models.Prefetch(query=list(map(float, dense)), using="dense", limit=limit, filter=scope))
                if sparse is not None and len(sparse.indices):
                    prefetch.append(models.Prefetch(query=models.SparseVector(
                        indices=list(map(int, sparse.indices)), values=list(map(float, sparse.values)),
                    ), using="bm25", limit=limit, filter=scope))
                if not prefetch:
                    matches.append([])
                    continue
                if fusion == "dense" and dense is not None:
                    response = self.client.query_points(
                        manifest["collection"], query=list(map(float, dense)), using="dense",
                        query_filter=scope, limit=limit, with_payload=["child_id"], with_vectors=False,
                    )
                else:
                    response = self.client.query_points(
                        manifest["collection"], prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF),
                        query_filter=scope, limit=limit, with_payload=["child_id"], with_vectors=False,
                    )
                points = [point for point in response.points if point.payload and "child_id" in point.payload]
                if scores:
                    matches.append([(point.payload["child_id"], float(point.score)) for point in points])
                else:
                    matches.append([point.payload["child_id"] for point in points])
        except (ApiException, KeyError, OSError, RuntimeError, ValueError) as error:
            raise ToolFailure("search_index_unavailable", "合同混合索引暂不可用，已保留本地条款检索。") from error
        return matches
