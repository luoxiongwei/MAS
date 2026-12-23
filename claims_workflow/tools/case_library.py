import argparse
import json
import re
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

from claims_workflow.case_contracts import ManualSlice, LONG_EVENT_CHARS, EVENT_PART_CHARS
from claims_workflow.contracts import RunInput
from claims_workflow.paths import DATA_DIR
from claims_workflow.tools.frontend_backends import BGE_M3, QdrantIndexer
from claims_workflow.tools.frontend_tools import ToolContext
from claims_workflow.tools.general_terms import write_json


SCHEMA_VERSION = "case-card-v4"
# 旧版本目录必须保持可读：既有工单已经钉死各自的库版本。
SUPPORTED_SCHEMAS = {"case-card-v1", "case-card-v2", "case-card-v3", SCHEMA_VERSION}
_COMMON = {"工程", "合同", "争议", "责任", "义务", "程序", "方责", "方义", "请求", "主张", "赔偿"}
HEADINGS = ("概要", "案例切片", "案例总结", "案例启示")
FIELDS = ("关键词", "事件描述", "责任类型", "切片总结", "相关法条", "警示")
FIELD_ALIASES = {"事由描述": "事件描述", "争点警示": "警示"}
SLICE = re.compile(r"(?m)^##\s+【ID[：:]\s*([\w-]+)】[ \t]*$")
FIELD = re.compile(r"(?m)^\s*(?:\*\*)?(" + "|".join((*FIELDS, *FIELD_ALIASES)) + r")(?:\*\*)?[：:][ \t]*")
CONTENT_FIELDS = ("warning", "event", "related_laws", "summary")



def case_root(data_dir):
    return data_dir / "case-library"


def compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def search_terms(text):
    """切片倒排与相似度的共享词元：按中文双字与英文数字词切分，去掉通用词。"""
    words = re.findall(r"[\u3400-\u9fff]+|[A-Za-z0-9]+", compact(text))
    return {word[i:i + 2] for word in words for i in range(len(word) - 1)} - _COMMON


def slice_embedding(raw):
    """切片级向量化文本：人工标签优先，再补总结与事件开头，避免长事件稀释标签。"""
    return "\n".join((
        "，".join(raw["keywords"]), raw["responsibility"], raw["summary"],
        raw["event"][:600],
    ))


def slice_contents(raw):
    contents = {kind: {"id": f"{raw['slice_id']}:{kind}", "text": raw[kind]} for kind in CONTENT_FIELDS}
    event = contents["event"]
    if len(event["text"]) > LONG_EVENT_CHARS:
        text = event["text"]
        parts = []
        for paragraph in re.finditer(r"[^\r\n]+", text):
            start, end = paragraph.span()
            if not paragraph[0].strip():
                continue
            while start < end:
                stop = min(start + EVENT_PART_CHARS, end)
                if stop < end:
                    sentence_end = max(text.rfind(mark, start, stop) for mark in "。！？；!?;")
                    if sentence_end >= start:
                        stop = sentence_end + 1
                parts.append({"id": f"{event['id']}:{len(parts) + 1:02}",
                              "text": text[start:stop], "start": start, "end": stop})
                start = stop
        event["parts"] = parts
    return contents


def parse_case(text, case_id):
    text = "\n".join(text.splitlines())
    title = re.match(r"^#\s*【案号】\s*([^\r\n]+)", text)
    if not title:
        raise ValueError(f"{case_id} 缺少案号。")
    parts = re.split(r"(?m)^#\s+【(" + "|".join(HEADINGS) + r")】[ \t]*$", text)
    sections = dict(zip(parts[1::2], parts[2::2], strict=True))
    if tuple(parts[1::2]) != HEADINGS or not all(value.strip() for value in sections.values()):
        raise ValueError(f"{case_id} 标题不完整或顺序错误。")
    chain = re.search(r"(?m)^合同链[：:]\s*(.+)$", parts[0])
    if not chain:
        raise ValueError(f"{case_id} 缺少合同链。")
    slices = {}
    pieces = SLICE.split(sections["案例切片"])
    if pieces[0].strip() or not pieces[1:]:
        raise ValueError(f"{case_id} 无法识别切片。")
    for slice_id, body in zip(pieces[1::2], pieces[2::2], strict=True):
        fields = FIELD.split(body)
        names = [FIELD_ALIASES.get(label, label) for label in fields[1::2]]
        values = dict(zip(names, (item.strip() for item in fields[2::2]), strict=True))
        required = set(FIELDS) - {"切片总结"}
        if (slice_id in slices or not re.fullmatch(rf"{re.escape(case_id)}-[A-Z]+", slice_id)
                or len(values) != len(names) or fields[0].strip() or not all(values.get(label) for label in required)):
            raise ValueError(f"{slice_id} 有重复、归属错误或缺少字段。")
        kw, event, responsibility, summary, laws, warning = (values.get(field, "") for field in FIELDS)
        keywords = list(dict.fromkeys(term.strip() for term in re.split(r"[，,、；;]", kw) if term.strip()))
        slices[slice_id] = {"slice_id": slice_id, "keywords": keywords, "event": event,
                            "responsibility": responsibility, "summary": summary, "related_laws": laws, "warning": warning}
        slices[slice_id]["contents"] = slice_contents(slices[slice_id])
        ManualSlice.model_validate_json(json.dumps(slices[slice_id]))
    tags = list(dict.fromkeys(kw for item in slices.values() for kw in item["keywords"]))
    return {"case_id": case_id, "docket": title[1].strip(), "contract_chain": chain[1].strip(),
            "overview": sections["概要"].strip(), "summary": sections["案例总结"].strip(),
            "insights": sections["案例启示"].strip(), "tags": tags, "slices": slices}


@dataclass(frozen=True)
class CaseLibrary:
    folder: Path
    version: str
    claim: RunInput
    index: dict
    postings: dict
    cases: dict
    responsibility_postings: dict

    @classmethod
    def load(cls, data_dir: Path, version=None):
        root = case_root(data_dir)
        version = version or json.loads((root / "default.json").read_text(encoding="utf-8"))["version"]
        if not re.fullmatch(r"[0-9a-f]{64}", version):
            raise ValueError("案例库版本无效。")
        folder = root / version[:24]
        record = json.loads((folder / "library.json").read_text(encoding="utf-8"))
        if record["version"] != version or record["schema"] not in SUPPORTED_SCHEMAS:
            raise ValueError("案例库版本或结构不一致。")
        postings = {}
        responsibility = {}
        sidecar = folder / "slices-index.json"
        if sidecar.is_file():
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if data.get("version") != version:
                raise ValueError("切块倒排版本与案例库不一致。")
            postings = data.get("keywords", data.get("postings", {}))
            responsibility = data.get("responsibility", {})
        return cls(folder, version, RunInput.model_validate_json(json.dumps(record["scope"])),
                   record["index"], postings, record["cases"], responsibility)


def case_indexer(client, model_dir, dense_model):
    indexer = QdrantIndexer.local_models(client, dense_model_dir=model_dir, offline=True, dense_model=dense_model)
    indexer.collection = "case_units"
    return indexer


def register_cases(source: Path, data_dir: Path, model_dir: Path, dense_model=BGE_M3):
    from pypdfium2 import PdfDocument
    from qdrant_client import QdrantClient, models

    if dense_model != BGE_M3:
        raise ValueError("新案例索引必须采用 BGE-M3。")

    md_files = {}
    pdf_files = {}
    for path in source.iterdir():
        if not path.is_file():
            continue
        if match := re.fullmatch(r"ID(\d+)切片\.md", path.name):
            found, case_id = md_files, f"{int(match[1]):03d}"
        elif match := re.fullmatch(r"(\d+)案例\.pdf", path.name):
            found, case_id = pdf_files, f"{int(match[1]):03d}"
        else:
            continue
        if case_id in found:
            raise ValueError(f"同一编号对应多个文件：{case_id}。")
        found[case_id] = path
    if not md_files:
        # 归档目录布局（sources/001.md、sources/001.pdf）也允许重新登记。
        for path in source.iterdir():
            if not path.is_file():
                continue
            if match := re.fullmatch(r"(\d{3})\.md", path.name):
                md_files[match[1]] = path
            elif match := re.fullmatch(r"(\d{3})\.pdf", path.name):
                pdf_files[match[1]] = path
    if not md_files or set(md_files) != set(pdf_files):
        raise ValueError(f"判决书与切片配对不完整，缺判决书 {sorted(md_files.keys() - pdf_files.keys())}，"
                         f"缺切片 {sorted(pdf_files.keys() - md_files.keys())}。")
    cases = {}
    dockets = set()
    for key in sorted(md_files):
        md, pdf = md_files[key], pdf_files[key]
        md_bytes, pdf_bytes = md.read_bytes(), pdf.read_bytes()
        case = parse_case(md_bytes.decode("utf-8-sig"), key)
        docket = compact(case["docket"])
        with PdfDocument(pdf) as document:
            page = document[0]
            try:
                first = page.get_textpage()
                try:
                    if docket not in compact(first.get_text_range()) or docket in dockets:
                        raise ValueError(f"{key} 案号与判决书首页不符或案号重复。")
                finally:
                    first.close()
            finally:
                page.close()
        dockets.add(docket)
        case["source"] = {"pdf_name": pdf.name, "md_name": md.name,
                          "pdf_sha256": sha256(pdf_bytes).hexdigest(), "md_sha256": sha256(md_bytes).hexdigest()}
        cases[key] = case
    version = sha256(json.dumps((SCHEMA_VERSION, dense_model, cases), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    folder = case_root(data_dir) / version[:24]
    postings = {"keywords": {}, "responsibility": {}}
    for case in cases.values():
        for slice_id, item in case["slices"].items():
            for field, value in (("keywords", "，".join(item["keywords"])), ("responsibility", item["responsibility"])):
                for word in sorted(search_terms(value)):
                    postings[field].setdefault(word, []).append(slice_id)
    if not (folder / "library.json").is_file():
        claim = RunInput(project_id="shared-case-library", matter_id="case-corpus", revision_id=version,
                         statement="内置案例库", document_ids=tuple(cases))
        context = ToolContext(claim, data_dir, folder / "artifacts")
        units = []
        for key, case in cases.items():
            text = "\n".join((case["overview"], case["insights"][:260]))
            units.append({"id": key, "parent_id": key, "document_id": key, "number": case["docket"],
                          "path": [], "ordinal": int(key), "source": [], "text": text, "embedding_text": text,
                          "level": "case", "case_id": key})
        for key, case in cases.items():
            for ordinal, (slice_id, item) in enumerate(case["slices"].items()):
                units.append({"id": slice_id, "parent_id": key, "document_id": key, "number": case["docket"],
                              "path": [case["docket"], slice_id], "ordinal": ordinal, "source": [],
                              "text": item["summary"], "embedding_text": slice_embedding(item),
                              "level": "slice", "case_id": key})
        units_ref = context.save("case-units", units)
        with closing(QdrantClient(path=str(folder / "qdrant"))) as client:
            indexer = case_indexer(client, model_dir, dense_model)
            index = indexer(context, units_ref, {"children": units})
        index = {**index, "levels": ["case", "slice"], "card_count": len(cases),
                 "slice_count": len(units) - len(cases)}
        sources = folder / "sources"
        sources.mkdir(exist_ok=True)
        for key in cases:
            for ext, originals in (("md", md_files), ("pdf", pdf_files)):
                copyfile(originals[key], sources / f"{key}.{ext}")
        write_json(folder / "library.json", {"version": version, "schema": SCHEMA_VERSION, "cases": cases,
                                             "scope": claim.model_dump(mode="json"), "index": index})
    write_json(folder / "slices-index.json", {"version": version, **postings})
    library = CaseLibrary.load(data_dir, version)
    for key, case in library.cases.items():
        for ext in ("md", "pdf"):
            target = folder / "sources" / f"{key}.{ext}"
            if sha256(target.read_bytes()).hexdigest() != case["source"][f"{ext}_sha256"]:
                raise ValueError(f"{key} 归档原件与登记指纹不一致。")
    slice_ids = {slice_id for case in cases.values() for slice_id in case["slices"]}
    for field, index in (("keywords", library.postings), ("responsibility", library.responsibility_postings)):
        expected_index = postings[field]
        if index != expected_index or any(set(ids) - slice_ids for ids in index.values()):
            raise ValueError(f"切块 {field} 倒排覆盖或归属有误。")
    for case in cases.values():
        for item in case["slices"].values():
            event = item["contents"]["event"]
            parts = event.get("parts", ())
            if parts:
                normalized = "".join(line for line in event["text"].splitlines() if line.strip())
                if "".join(part["text"] for part in parts) != normalized or any(
                    event["text"][part["start"]:part["end"]] != part["text"] for part in parts
                ):
                    raise ValueError(f"切块事件段落原文或定位不一致：{item['slice_id']}。")
    expected = set(cases) | slice_ids
    with closing(QdrantClient(path=str(folder / "qdrant"))) as client:
        hits, cursor = client.scroll(library.index["collection"], limit=len(expected) + 1,
                                     with_payload=["child_id", "snapshot_key", "level"], with_vectors=True)
        keys = {hit.payload["child_id"] for hit in hits
                if hit.payload["snapshot_key"] == library.index["key"]
                and len(hit.vector["dense"]) == library.index["dense_dimensions"]
                and hit.vector["bm25"].indices}
        if cursor is not None or len(hits) != len(expected) or keys != expected:
            raise ValueError("共享案例向量与登记案例或切片不一致。")
    write_json(case_root(data_dir) / "default.json", {"version": version})
    return library


def main():
    parser = argparse.ArgumentParser(description="登记并检查内置案例库。")
    parser.add_argument("source", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dense-model", choices=(BGE_M3,), default=BGE_M3)
    args = parser.parse_args()
    library = register_cases(args.source, args.data_dir,
                             args.model_dir or args.data_dir / "models" / "bge-m3-int8", args.dense_model)
    print(json.dumps({"version": library.version, "cases": len(library.cases),
                      "slices": sum(len(case["slices"]) for case in library.cases.values())}))


if __name__ == "__main__":
    main()
