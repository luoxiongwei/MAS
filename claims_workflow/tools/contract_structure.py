import re
import unicodedata
from collections import Counter


CHINESE_NUMBER = "零〇一二三四五六七八九十百千两"
NUMBER = rf"[{CHINESE_NUMBER}\d]+"
PART = rf"第\s*{NUMBER}(?:\s+{NUMBER})?\s*部分"
HEADING = re.compile(
    rf"^\s*({PART}|第\s*{NUMBER}\s*[编章节条款项]|(?:通用|专用)(?:合同)?条款\s*$|"
    rf"附件\s*(?:{NUMBER}|[A-Za-z])(?=\s*[:：、]|\s+|$)|"
    rf"[{CHINESE_NUMBER}]+[、．]|[（(]{NUMBER}[）)]|\d+(?:[.．]\d+)+|\d+[.．](?=\s*[^\d\s]))(?=\D|$)"
)
AGREEMENT = re.compile(rf"^(?:{PART}\s*)?合同协议书\s*[:：]?$")
AGREEMENT_INLINE = re.compile(rf"^((?:{PART}\s*)?合同协议书)\s+(?=发包人|承包人)")
AGREEMENT_FIELDS = re.compile(r"^(?:发包人|承包人)\s*(?:[（(]全称[）)]\s*)?[:：]|^[一1][、.]\s*工程概况")
CONTENTS = re.compile(r"^(?:目录|目次)[:：]?$")
CONTENTS_LEADER = re.compile(r"(?:\.{3,}|[·…⋯]{2,})\s*(?:\d+)?\s*$")
BODY_HEADING = re.compile(rf"^(?:{PART}|第\s*{NUMBER}\s*[编章条])")
OPERATIVE_LINE = re.compile(r"(?:发包人|承包人|甲方|乙方|双方).{0,18}(?:应|有权|不得|负责|承诺)")
PAGE_FURNITURE = re.compile(r"^\s*(?:第\s*\d+\s*页(?:\s*[/／]\s*共\s*\d+\s*页)?|[-—–]\s*\d+\s*[-—–])\s*$")
CLEANING_VERSION = "contract-clean-v3"
SCAN_WATERMARK = re.compile(r"(?:[QO0]?夸克扫[描猫]王|极速扫[描猫][，,]?就是高效)", re.IGNORECASE)
SUSPECTED_SCAN_WATERMARK = re.compile(r".{0,2}夸克扫[描猫]王")
ATTACHMENT_HEADING = re.compile(rf"^附件\s*(?:{NUMBER}|[A-Za-z])(?:\s*[:：、]\s*|\s+|$)")
ATTACHMENT_INDEX_LABEL = re.compile(r"^(?:附件|合同附件|(?:合同)?协议书附件|(?:专用|通用)合同条款附件)\s*[:：]?$")
PAGE_LABELS = {"page_header", "page_footer", "page_number", "watermark"}


def _clean_key(line):
    return re.sub(r"\s+", "", line)


def is_scan_watermark(line):
    return SCAN_WATERMARK.fullmatch(_clean_key(unicodedata.normalize("NFKC", line))) is not None


def canonical_heading(line):
    return re.sub(rf"^(第([{CHINESE_NUMBER}]+))\s+\2(部分)", r"\1\3", line)


def attachment_filename(name):
    stem = _clean_key(name.rsplit(".", 1)[0])
    return bool(re.match(rf"^(?:合同)?附件(?:{NUMBER}|[A-Za-z]|[:：、_-]|$)", stem))


def clean_contract_lines(blocks):
    """Select only contract body while keeping each source block ID."""
    lines = []
    for position, block in enumerate(blocks, 1):
        source = {key: block.get(key) for key in ("page", "bbox", "label")}
        source["block"] = position
        for line in block["text"].splitlines():
            line = line.strip()
            if not line:
                continue
            inline = AGREEMENT_INLINE.match(line)
            if inline:
                lines.append((inline[1], source))
                line = line[inline.end():]
            lines.append((line, source))

    body_start = next((
        i for i, (line, _) in enumerate(lines)
        if AGREEMENT.fullmatch(line) and any(AGREEMENT_FIELDS.match(text)
                                            for text, _ in lines[i + 1:i + 10])
    ), None)
    if body_start is None:
        contents = next((i for i, (line, _) in enumerate(lines) if CONTENTS.fullmatch(_clean_key(line))), None)
        if contents is not None:
            body_start = next((
                i for i, (line, _) in enumerate(lines[contents + 1:], contents + 1)
                if BODY_HEADING.match(line) and not CONTENTS_LEADER.search(line)
                and any(OPERATIVE_LINE.search(text) for text, _ in lines[i:i + 4])
            ), None)
    page_bottom = {}
    for _, source in lines:
        if source["page"] is not None and source["bbox"]:
            page = source["page"]
            page_bottom[page] = max(page_bottom.get(page, 0), source["bbox"][3])

    def printed_page_number(item):
        line, source = item
        box, page = source["bbox"], source["page"]
        if not (re.fullmatch(r"\d{1,3}", line) and box and page in page_bottom):
            return None
        height = box[3] - box[1]
        if height > 0 and box[1] >= page_bottom[page] * 0.83 and box[2] - box[0] <= height * 2:
            return page, page - int(line)
        return None

    numbering = Counter(offset for _, offset in set(filter(None, map(printed_page_number, lines))))
    ignored = Counter()
    cleaned = []
    for i, (line, source) in enumerate(lines):
        key = _clean_key(line)
        label = (source["label"] or "").lower().replace("-", "_")
        if body_start is not None and i < body_start:
            ignored["front_matter"] += 1
            continue
        number = printed_page_number((line, source))
        if is_scan_watermark(line):
            ignored["scan_watermark"] += 1
            continue
        if SUSPECTED_SCAN_WATERMARK.fullmatch(key):
            ignored["suspected_watermark"] += 1
        if label in PAGE_LABELS or PAGE_FURNITURE.fullmatch(line) or (
            number is not None and numbering[number[1]] >= 3
        ):
            ignored["page_furniture"] += 1
            continue
        if CONTENTS.fullmatch(key) or CONTENTS_LEADER.search(line):
            ignored["contents"] += 1
            continue
        cleaned.append((line, source))
    for i, (line, _) in enumerate(cleaned):
        title = unicodedata.normalize("NFKC", line)
        if (ATTACHMENT_INDEX_LABEL.fullmatch(_clean_key(title))
                or (ATTACHMENT_HEADING.match(re.sub(r"^附\s+件", "附件", title))
                    and not re.search(r"[。;!?]", title))
                or _clean_key(title) in {"附件目录", "合同附件目录"}):
            ignored["attachment_lines"] = len(cleaned) - i
            cleaned = cleaned[:i]
            break
    return [(line, source, "body") for line, source in cleaned], dict(ignored)
