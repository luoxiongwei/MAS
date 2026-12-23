import json
import re
import unicodedata
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


PART_TITLE = re.compile(r"^(?:第[一二三123]部分)?(合同协议书|通用(?:合同)?条款|专用(?:合同)?条款)[:：]?$")


def contract_part(line: str) -> str | None:
    from .contract_structure import canonical_heading

    match = PART_TITLE.fullmatch(re.sub(r"\s+", "", canonical_heading(line)))
    if not match:
        return None
    return {"通用": "general", "专用": "special"}.get(match[1][:2], "agreement")


def partition_contract_lines(lines):
    part = "unclassified"
    for line, source, kind in lines:
        heading = contract_part(line) if kind != "attachment" else None
        if heading:
            part = heading
        yield line, source, "attachment" if kind == "attachment" else part, heading is not None


def text_digest(lines) -> str:
    """Ignore whitespace and width differences, preserving punctuation and all operative text."""
    text = unicodedata.normalize("NFC", "".join(lines))
    width = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}
    return sha256(re.sub(r"\s+", "", text.translate(width)).encode()).hexdigest()


def library_dir(data_dir: Path) -> Path:
    return data_dir / "general-terms"


def version_dir(data_dir: Path, version: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", version):
        raise ValueError("无效的通用条款版本。")
    return library_dir(data_dir) / version[:24]


def write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_version(data_dir: Path, version: str) -> dict:
    path = version_dir(data_dir, version) / "library.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value["version"] != version:
        raise ValueError("通用条款版本与索引不一致。")
    return value


def select_general_terms(data_dir: Path, general_sections: dict, parts: set[str], coverage: list[dict]) -> dict:
    default = library_dir(data_dir) / "default.json"
    if not default.is_file() or not (general_sections or parts & {"agreement", "special"}):
        return {"mode": "project" if general_sections else "unbound"}
    version = json.loads(default.read_text(encoding="utf-8"))["version"]
    library = load_version(data_dir, version)
    if not general_sections:
        return {"mode": "default", "version": version, "source_name": library["source_name"]}
    digests = [text_digest(lines) for sections in general_sections.values() for lines in sections]
    missing = any(item["missing_pages"] for item in coverage if item["document_id"] in general_sections)
    if not missing and all(digest == library["text_digest"] for digest in digests):
        return {"mode": "matched", "version": version, "source_name": library["source_name"]}
    return {"mode": "project", "compared_to": version}
