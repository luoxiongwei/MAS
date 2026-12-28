"""Diagnostic ranks and labelled evaluation. No model scores are ground truth."""
import math


def evaluate(ranked, grades, k, *, relevant=2):
    """Grades are independent 0..3 judgements for a single issue."""
    if k < 1 or not grades or any(g not in range(4) for g in grades.values()):
        raise ValueError("Expected k >= 1 and graded judgements")
    top = list(dict.fromkeys(ranked))[:k]
    if set(top) - grades.keys():
        raise ValueError("Unjudged items in top k")
    gold = {key for key, grade in grades.items() if grade >= relevant}
    hits = [i for i, key in enumerate(top, 1) if key in gold]
    def dcg(values):
        return sum((2**g-1)/math.log2(i+2) for i, g in enumerate(values))
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return dict(precision=len(hits)/k, recall=len(hits)/len(gold) if gold else None,
                hit=bool(hits), reciprocal_rank=1/hits[0] if hits else 0,
                ndcg=dcg([grades[key] for key in top])/ideal if ideal else None)


def clause_rows(report, pool):
    if report["snapshot_ref"] != pool["snapshot"]:
        raise ValueError("Contract snapshot mismatch")
    reviews = {(i, key): decision for i, key, decision in pool["reviews"]}
    delivered = {(i["issue"], h["clause_id"]): h["relevance"]
                 for i in report["issues"] for h in i["hits"]}
    for issue, items in pool["rows"]:
        for rank, row in enumerate(items, 1):
            c = row["clause"]
            if "attachment" in (c["contract_part"], c["section_kind"]):
                continue
            key = issue["issue"], c["clause_id"]
            ranks = {}
            for q in issue["queries"]:
                channel = pool.get("ranks", {}).get(q, {})
                children = [cid for cid in row["hit"]["child_ids"] if cid in channel]
                if children:
                    # Keep one child's entire trajectory, never combine ranks of siblings.
                    cid = min(children, key=lambda c: tuple(channel[c].get(k, math.inf)
                              for k in ("final", "fused", "dense", "bm25")))
                    ranks[q] = {"child": cid, **channel[cid]}
            yield dict(issue=key[0], ref=key[1], number=c["number"], part=c["contract_part"],
                       title=c["path"][-1] if c["path"] else c["number"], pool_rank=rank,
                       matched=row["evidence_queries"], ranks=ranks,
                       initial="review_only" if row.get("review_only") else row["hit"]["relevance"],
                       stage=pool.get("outcomes", {}).get(key[0], {}).get(key[1]),
                       review=reviews.get(key),
                       delivered=delivered.get(key), text=c["text"], path=c["path"])


def audit(rows, issues):
    """Rank, model decision and final inclusion are separate signals."""
    material = [{k: v for k, v in row.items() if k not in ("text", "path")} for row in rows]
    for row in material:
        row["outcome"] = ("delivered" if row["delivered"] else "excluded"
                          if row.get("review") == "exclude" else "not_selected")
    return {"candidates": material, "coverage": {
        issue: {"pool": sum(r["issue"] == issue for r in material),
                "selected": sum(r["issue"] == issue and bool(r["delivered"]) for r in material)}
        for issue in issues}}
