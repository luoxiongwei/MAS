import argparse
from claims_workflow.paths import DATA_DIR
import json
import re
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5

from claims_workflow.tools.clause_repository import ClauseRepository
from claims_workflow.contracts import IntakeResult, RunInput
from claims_workflow.tools.frontend_tools import ToolContext
from claims_workflow.tools.general_terms import library_dir, load_version, text_digest, version_dir, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(data_dir: Path, version: str) -> dict:
    from pypdfium2 import PdfDocument
    from qdrant_client import QdrantClient
    from qdrant_client import models

    library = load_version(data_dir, version)
    folder = version_dir(data_dir, version)
    clauses = library["clauses"]
    pack = library["pack"]
    source = folder / "source.pdf"
    require(sha256(source.read_bytes()).hexdigest() == library["source_sha256"], "共享原件指纹不符。")
    by_page = defaultdict(list)
    for clause in clauses:
        for line, position in zip(clause["lines"], clause["line_sources"], strict=True):
            by_page[position["page"]].append(line)
    blanks = set(library["blank_pages"])
    mismatches = []
    printed_addresses = Counter()
    with PdfDocument(source) as pdf:
        page_count = len(pdf)
        for page_number, page in enumerate(pdf, 1):
            try:
                text_page = page.get_textpage()
                try:
                    text = text_page.get_text_range().strip()
                finally:
                    text_page.close()
                for line in text.splitlines():
                    number = re.match(r"^\s*(\d+(?:\.\d+)+)(?![.\d])\s*(.*)$", line)
                    if number and not re.match(r"[条款项]\s*[〔【（(]", number[2]):
                        printed_addresses[(number[1], page_number)] += 1
                if page_number in blanks:
                    same_text = not text and not by_page[page_number]
                else:
                    same_text = bool(text) and text_digest((text,)) == text_digest(by_page[page_number])
                if not same_text:
                    mismatches.append(page_number)
            finally:
                page.close()
    require(not mismatches, f"共享条款不能与原 PDF 文本层逐页核对，PDF 页码 {mismatches}。")

    by_ordinal = {item["ordinal"]: item for item in clauses}
    require(Counter(n for item in pack["parents"] for n in item["clause_ordinals"]) == Counter(by_ordinal.keys()),
            "条款与父块不是完整的一对一归属。")
    for parent in pack["parents"]:
        raw_lines = [line for ordinal in parent["clause_ordinals"] for line in by_ordinal[ordinal]["lines"]]
        require(parent["text"] == "\n".join(raw_lines), f"父块原文不一致：{parent['id']}。")
    if "nodes" in pack:
        nodes = {node["ordinal"]: node for node in pack["nodes"]}
        require(len(nodes) == len(pack["nodes"]) and nodes.keys() == by_ordinal.keys(), "条款树节点覆盖不完整。")
        for ordinal, clause in by_ordinal.items():
            node = nodes[ordinal]
            parent = nodes[clause["parent"]]["id"] if clause["parent"] is not None else None
            require(node["parent_id"] == parent and node["text"] == "\n".join(clause["lines"]),
                    f"条款树编号、父级或节点原文覆盖不一致：{node['id']}。")
    if pack["children"] and "unit_ordinals" in pack["children"][0]:
        require(Counter(ordinal for unit in pack["children"] for ordinal in unit["unit_ordinals"])
                == Counter(by_ordinal.keys()), "五级树索引单元须覆盖每个条款节点一次。")
        for unit in pack["children"]:
            require(unit["text"] == "\n".join(line for ordinal in unit["unit_ordinals"]
                                                for line in by_ordinal[ordinal]["lines"]),
                    f"五级树单元原文与 PDF 条款记录不一致：{unit['id']}。")
    else:
        by_parent = defaultdict(list)
        for child in pack["children"]:
            by_parent[child["parent_id"]].append(child["text"])
        require(set(by_parent) == {item["id"] for item in pack["parents"]}, "有父块缺少子块或子块归属无效。")
        for parent in pack["parents"]:
            require(text_digest((parent["text"],)) == text_digest(by_parent[parent["id"]]),
                    f"条款、父块与子块的文字覆盖不一致：{parent['id']}。")

    shared_scope = library["scope"]
    index = library["index"]
    expected = {str(uuid5(NAMESPACE_URL, f"{index['key']}:{child['id']}")): child for child in pack["children"]}
    require(len(expected) == len(pack["children"]), "子块 ID 重复。")
    with closing(QdrantClient(path=str(folder / "qdrant"))) as client:
        scope_filter = models.Filter(must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))
                                           for key, value in {"snapshot_key": index["key"], "project_id": shared_scope["project_id"],
                                                              "matter_id": shared_scope["matter_id"],
                                                              "revision_id": shared_scope["revision_id"]}.items()])
        count = client.count(index["collection"], count_filter=scope_filter, exact=True).count
        require(count == len(expected), f"Qdrant 点数不一致：{count}/{len(expected)}。")
        for start in range(0, len(expected), 64):
            ids = list(expected)[start:start + 64]
            points = client.retrieve(index["collection"], ids=ids, with_vectors=True, with_payload=True)
            require({str(point.id) for point in points} == set(ids), "Qdrant 缺少应有的共享子块。")
            for point in points:
                child = expected[str(point.id)]
                require(point.payload["child_id"] == child["id"] and point.payload["source"] == child["source"]
                        and point.payload["text"] == child["text"] and point.payload["snapshot_key"] == index["key"]
                        and all(point.payload[field] == shared_scope[field] for field in ("project_id", "matter_id", "revision_id"))
                        and len(point.vector["dense"]) == index["dense_dimensions"]
                        and bool(point.vector["bm25"].indices), f"子块正文、页码、版本或向量有误：{child['id']}。")

    with TemporaryDirectory() as temporary:
        claim = RunInput(project_id="audit", matter_id="audit", revision_id="audit", statement="逐条验收", document_ids=("audit",))
        context = ToolContext(claim, data_dir, Path(temporary))
        binding = {"mode": "default", "version": version, "source_name": library["source_name"]}
        clause_ref = context.save("clauses", [])
        chunk_ref = context.save("chunks", {"clauses_ref": clause_ref, "general_terms": binding, "parents": [], "children": []})
        snapshot = context.save("snapshot", {"clauses_ref": clause_ref, "chunks_ref": chunk_ref, "general_terms": binding,
                                             "key": f"{context.scope.name}:{chunk_ref}:none", "dense_variant": "none"})
        repository = ClauseRepository(context, IntakeResult(clauses_ref=clause_ref, chunks_ref=chunk_ref,
                                      contract_snapshot_ref=snapshot, search_terms=("逐条验收",)), {})
        articles = [clause for clause in clauses if clause.get("article_number")]
        decimals = [clause for clause in clauses if re.fullmatch(r"\d+(?:[.．]\d+)+", clause["number"])]
        require([clause["article_number"] for clause in articles] == list(range(1, len(articles) + 1))
                and bool(articles), "顶层条款编号有断号。")
        require(len({clause["number"] for clause in decimals}) == len(decimals), "发现重复的小数条款编号。")
        parsed_addresses = Counter((clause["number"], clause["line_sources"][0]["page"]) for clause in decimals)
        require(printed_addresses == parsed_addresses, "PDF 正文条号及起始页与结构化条款不一致。")
        for clause in clauses:
            parent_id = repository.parent_for_clause[clause["ordinal"]]
            if clause["number"]:
                key = f"第{clause['article_number']}条" if clause.get("article_number") else clause["number"]
                require(parent_id in repository.exact_lookup(key, part="通用"), f"条款无法直查：{key}。")
            source_pages = {position["page"] for position in clause["line_sources"]}
            locators = {source.page for segment in repository.segments[parent_id]
                        if segment.clause_number == clause["number"] for source in segment.source}
            require(source_pages <= locators, f"条款存在无法回溯的页码：{clause['number']}。")
    return {"version": version, "pdf_pages": page_count, "verified_text_pages": page_count - len(blanks),
            "blank_pages": sorted(blanks), "article_count": len(articles), "decimal_clauses": len(decimals),
            "clause_records": len(clauses), "parents": len(pack["parents"]), "indexed_children": len(expected),
            "verified_decimal_addresses": sum(printed_addresses.values())}


def main():
    parser = argparse.ArgumentParser(description="逐页、逐条验收共享通用条款索引。")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--version")
    args = parser.parse_args()
    base = library_dir(args.data_dir)
    version = args.version or json.loads((base / "default.json").read_text(encoding="utf-8"))["version"]
    report = audit(args.data_dir, version)
    write_json(version_dir(args.data_dir, version) / "audit.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
