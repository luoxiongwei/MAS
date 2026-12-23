"""单份合同试点：构建五级树、跑一条争点三元组、校验旧路径仍可读。"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from claims_workflow.clause_contracts import ClauseSearchReport
from claims_workflow.clause_tree import TOKEN_LIMIT, build_postings, build_tree, merge_trees, save_tree
from claims_workflow.clause_tree_search import IssueTriple, merge, search
from claims_workflow.paths import DATA_DIR


def latest(folder: Path, pattern: str) -> Path:
    files = sorted(folder.rglob(pattern), key=lambda path: path.stat().st_mtime)
    if not files:
        raise SystemExit(f"未找到 {pattern}")
    return files[-1]


def prefix_rows(rows: list[dict], prefix: str) -> list[dict]:
    out = []
    for row in rows:
        item = dict(row)
        item["ordinal"] = f"{prefix}{row['ordinal']}"
        item["parent"] = f"{prefix}{row['parent']}" if row.get("parent") is not None else None
        out.append(item)
    return out


def general_terms_rows(data_dir: Path) -> tuple[list[dict], str] | None:
    root = data_dir / "general-terms"
    pointer = root / "default.json"
    if not pointer.is_file():
        return None
    version = json.loads(pointer.read_text(encoding="utf-8"))["version"]
    folder = root / version[:24]
    try:
        path = latest(folder, "clauses-*.json")
    except SystemExit:
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    return rows, rows[0]["document_id"] if rows else version[:16]


def tokenizer_for(model_dir: Path | None):
    if not model_dir or not (model_dir / "tokenizer.json").is_file():
        return None
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def dense_scores(tree, triples, model_dir: Path, folder: Path) -> dict:
    """可选稠密通道：单元超 8192 token 时分段取均值，并已由树标记 encoding_approximate。"""
    from qdrant_client import QdrantClient, models

    from claims_workflow.tools.frontend_backends import BgeM3Dense

    dense = BgeM3Dense(model_dir=model_dir, offline=True)
    tokenizer = tokenizer_for(model_dir)
    client = QdrantClient(path=str(folder / "qdrant-units"))
    import hashlib
    signature = hashlib.sha1("|".join(sorted(tree.units)).encode()).hexdigest()[:10]
    collection = f"contract_units_{signature}"
    if not client.collection_exists(collection):
        client.create_collection(collection, vectors_config={
            "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)})
        points = []
        for unit in tree.units.values():
            segments = [unit.text]
            if tokenizer is not None and unit.token_count and unit.token_count > TOKEN_LIMIT:
                segments, current = [], ""
                for line in unit.text.splitlines():
                    if tokenizer is not None and len(tokenizer.encode(current + line).ids) > 4000 and current:
                        segments.append(current)
                        current = line
                    else:
                        current += ("\n" if current else "") + line
                segments.append(current)
            vectors = [list(map(float, vector)) for vector in dense.embed(segments)]
            mean = [sum(values) / len(vectors) for values in zip(*vectors, strict=True)]
            norm = sum(value * value for value in mean) ** 0.5 or 1.0
            points.append(models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, unit.unit_id)),
                                             vector={"dense": [value / norm for value in mean]},
                                             payload={"unit_id": unit.unit_id}))
        for start in range(0, len(points), 64):
            client.upsert(collection, points=points[start:start + 64], wait=True)
    scores = {}
    for triple in triples:
        query = list(map(float, list(dense.embed([triple.text]))[0]))
        rows = client.query_points(collection, query=query, using="dense", limit=20,
                                   with_payload=["unit_id"]).points
        scores[triple.event_keyword] = {(point.payload or {}).get("unit_id"): float(point.score) for point in rows}
    client.close()
    return scores


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("matter")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--event", default="设计图纸不符合强制性标准")
    parser.add_argument("--employer", default="设计文件提供与审查责任")
    parser.add_argument("--contractor", default="图纸会审与异议通知义务")
    args = parser.parse_args()

    matter_dir = Path(args.data_dir) / uuid.UUID(args.matter).hex
    clauses_path = latest(matter_dir, "clauses-*.json")
    rows = json.loads(clauses_path.read_text(encoding="utf-8"))
    document_id = rows[0]["document_id"] if rows else "unknown"
    model_dir = Path(args.model_dir) if args.model_dir else None
    tokenizer = tokenizer_for(model_dir)
    trees = [build_tree(prefix_rows(rows, "P:"), document_id, tokenizer)]
    documents = [{"role": "project", "document_id": document_id, "clauses": len(rows)}]
    extra = general_terms_rows(Path(args.data_dir))
    if extra is not None:
        gt_rows, gt_document = extra
        trees.append(build_tree(prefix_rows(gt_rows, "G:"), gt_document, tokenizer))
        documents.append({"role": "shared_general_terms", "document_id": gt_document, "clauses": len(gt_rows)})
    tree = merge_trees(trees)
    postings = build_postings(tree)
    folder = matter_dir / "artifacts" / "tree-pilot"
    saved = save_tree(tree, postings, folder)

    triples = [IssueTriple(event_keyword=args.event, employer_keyword=args.employer,
                           contractor_keyword=args.contractor)]
    dense = dense_scores(tree, triples, model_dir, folder) if (args.dense and model_dir) else {}
    recalls = search(tree, triples, dense=dense)

    report = {
        "document_id": document_id,
        "documents": documents,
        "clauses_artifact": str(clauses_path),
        "tree": {key: value for key, value in saved.items() if key in ("tree", "postings")},
        "node_count": tree.node_count,
        "unit_count": tree.unit_count,
        "numeric_node_count": tree.numeric_node_count,
        "unnumbered_count": tree.unnumbered_count,
        "approximate_count": tree.approximate_count,
        "max_numeric_depth": tree.max_numeric_depth,
        "depth_histogram": tree.depth_histogram,
        "dense_used": bool(dense),
        "recalls": [],
        "merged": [],
    }
    for recall in recalls:
        report["recalls"].append({
            "issue": recall.issue, "routes": [route.name for route in recall.plan.routes],
            "candidate_count": recall.candidate_count, "direct_count": recall.direct_count,
            "overridden_count": recall.overridden_count,
            "suppressed_identical": recall.suppressed_identical,
            "evidence_insufficient": recall.evidence_insufficient,
            "sibling_truncated": recall.sibling_truncated, "gaps": list(recall.gaps),
            "hits": [{"number": hit.number, "relevance": hit.relevance, "via": list(hit.via),
                      "overlap": hit.overlap, "sibling_of": hit.sibling_of,
                      "path": list(hit.path),
                      "text": tree.units[hit.unit_id].text[:120].replace("\n", " ")}
                     for hit in recall.hits],
        })
    for item in merge(recalls):
        report["merged"].append({"number": item.number, "relevance": item.relevance,
                                 "issues": list(item.issues), "path": list(item.path)})

    old_report = latest(matter_dir, "clause-search-*.json")
    ClauseSearchReport.model_validate_json(old_report.read_text(encoding="utf-8"))
    report["legacy_readable"] = str(old_report)

    out = folder / "pilot-report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "node_count", "unit_count", "numeric_node_count", "unnumbered_count", "approximate_count",
        "max_numeric_depth", "depth_histogram", "dense_used", "legacy_readable")}, ensure_ascii=False, indent=1))
    for recall in report["recalls"]:
        print(f"\n争点 {recall['issue']} | 候选 {recall['candidate_count']} | direct {recall['direct_count']}"
              f" | 不足={recall['evidence_insufficient']} | 同族截断={recall['sibling_truncated']}")
        for hit in recall["hits"]:
            print(f"  [{hit['relevance']:<9}] {hit['number']:<10} via={'+'.join(hit['via']):<12} overlap={hit['overlap']:<3}"
                  f" sibling_of={hit['sibling_of'] or '-':<8} {hit['text'][:56]}")
        for gap in recall["gaps"]:
            print("  gap:", gap)
    print("\nreport:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
