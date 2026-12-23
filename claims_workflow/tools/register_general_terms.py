import argparse
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from uuid import NAMESPACE_URL, uuid5

from claims_workflow.tools.audit_general_terms import audit
from claims_workflow.paths import DATA_DIR
from claims_workflow.tools.contract_chunks import CHUNK_VERSION
from claims_workflow.contracts import RunInput
from claims_workflow.tools.frontend_backends import BGE_M3, LocalDocumentParser, QdrantIndexer
from claims_workflow.tools.frontend_tools import ToolContext, build_frontend_tools
from claims_workflow.tools.general_terms import library_dir, load_version, version_dir, write_json


def register(source: Path, data_dir: Path, model_dir: Path, blank_pages: set[int], *, make_default: bool,
             dense_model: str = BGE_M3):
    from qdrant_client import QdrantClient

    if dense_model != BGE_M3:
        raise ValueError("新通用条款索引必须采用 BGE-M3。")
    digest = sha256(source.read_bytes()).hexdigest()
    version_key = f"{digest}:{CHUNK_VERSION}"
    version = sha256(version_key.encode()).hexdigest()
    base = library_dir(data_dir)
    folder = version_dir(data_dir, version)
    if (folder / "library.json").is_file():
        record = load_version(data_dir, version)
    else:
        document = uuid5(NAMESPACE_URL, version).hex
        claim = RunInput(project_id="shared-general-terms", matter_id=document, revision_id=version,
                         statement="通用条款版本登记", document_ids=(document,))
        context = ToolContext(claim, data_dir, folder / "artifacts")
        parsed = LocalDocumentParser().pdf_without_layout(source, document, known_blank_pages=blank_pages)
        if set(parsed.missing_pages) != blank_pages or parsed.low_confidence_pages:
            raise ValueError(f"样本存在未核验页面。无文本页 {parsed.missing_pages}，"
                             f"低置信页 {parsed.low_confidence_pages}。")
        parsed_ref = context.save("parsed", [parsed.model_dump(mode="json")])
        tools = build_frontend_tools(None, reuse_general_terms=False)
        split = tools.invoke("split_clauses", {"ref": parsed_ref, "contract_document_ids": [document]}, context)
        pack = context.load(split["chunks_ref"], "chunks")
        clauses = context.load(split["ref"], "clauses")
        if len(pack["general_text_digests"]) != 1 or not pack["children"] or any(
            clause["contract_part"] != "general" for clause in clauses
        ):
            raise ValueError("共享样本须为单一、可定位的通用条款正文。")
        with closing(QdrantClient(path=str(folder / "qdrant"))) as client:
            indexer = QdrantIndexer.local_models(client, dense_model_dir=model_dir, offline=True, dense_model=dense_model)
            index = indexer(context, split["chunks_ref"], pack)
        copyfile(source, folder / "source.pdf")
        record = {"version": version, "source_name": source.name, "source_sha256": digest,
                  "text_digest": pack["general_text_digests"][0], "scope": claim.model_dump(mode="json"),
                  "index": index, "clauses": clauses, "pack": pack, "blank_pages": sorted(blank_pages)}
        write_json(folder / "library.json", record)
    if make_default:
        result = audit(data_dir, version)
        write_json(folder / "audit.json", result)
        write_json(base / "default.json", {"version": version})
    return record


def main():
    parser = argparse.ArgumentParser(description="登记一份通用条款版本并预建本地索引。")
    parser.add_argument("source", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dense-model", choices=(BGE_M3,), default=BGE_M3)
    parser.add_argument("--blank-page", type=int, action="append", default=[])
    parser.add_argument("--make-default", action="store_true")
    args = parser.parse_args()
    record = register(args.source, args.data_dir, args.model_dir or args.data_dir / "models" / "bge-m3-int8",
                      set(args.blank_page), make_default=args.make_default, dense_model=args.dense_model)
    print(record["version"], len(record["pack"]["parents"]), len(record["pack"]["children"]))


if __name__ == "__main__":
    main()
