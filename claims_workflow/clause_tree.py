"""合同五级树：以最深编号节点为检索单元，原文完整不切。"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from claims_workflow.contracts import Contract


UNIT_MAX_DEPTH = 4
TOKEN_LIMIT = 8192


class TreeSpan(Contract):
    page: int
    block: int
    bbox: tuple[float, float, float, float] | None = None
    label: str = "text"


class TreeUnit(Contract):
    unit_id: str
    document_id: str
    number: str
    title: str = ""
    depth: int
    path: tuple[str, ...] = ()
    text: str
    ordinals: tuple[int, ...] = ()
    spans: tuple[TreeSpan, ...] = ()
    object: str | None = None
    action: str | None = None
    parent_unit_id: str | None = None
    unnumbered: bool = False
    attached_to: str | None = None
    token_count: int | None = None
    encoding_approximate: bool = False


class TreeNode(Contract):
    node_id: str
    number: str
    title: str = ""
    depth: int
    parent_id: str | None = None
    children: tuple[str, ...] = ()
    unit_id: str | None = None
    absorbed_ordinals: tuple[int, ...] = ()


class ClauseTree(Contract):
    document_id: str
    nodes: dict[str, TreeNode]
    units: dict[str, TreeUnit]
    roots: tuple[str, ...] = ()
    unit_count: int = 0
    node_count: int = 0
    numeric_node_count: int = 0
    unnumbered_count: int = 0
    approximate_count: int = 0
    max_numeric_depth: int = 0
    depth_histogram: dict[str, int] = {}


def numeric_depth(number: str) -> int | None:
    parts = [part for part in re.split(r"[.．]", (number or "").strip()) if part]
    if len(parts) < 2 or not all(re.fullmatch(r"\d+", part) for part in parts):
        return None
    return len(parts)


def compact(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def _ordinal_key(node_id: str) -> int:
    return int(str(node_id).rsplit(":", 1)[-1])


# 入库时抽取的受控对象与动作词表；顺序即同分时的优先级。
OBJECTS = {
    "图纸": r"图纸|施工图|设计图|鸟瞰图",
    "设计文件": r"设计文件|设计资料|设计成果|设计变更文件",
    "材料设备": r"材料|工程设备|设备|样品",
    "试车": r"试车|试运行|投料试车",
    "著作权": r"著作权|知识产权|专利|专有技术",
    "工期": r"工期|开工|竣工|进度|延误|暂停施工|停复工",
    "价款": r"价款|工程款|进度款|结算|支付|计量|预付款",
    "质量": r"质量|验收|检验|返工|缺陷",
    "变更": r"变更|修改|补充",
    "安全": r"安全|文明施工|环境保护",
    "合同文件": r"合同文件|协议书|中标通知书|投标函",
    "违约": r"违约|解除合同|终止合同",
    "保修": r"保修|缺陷责任|质保金|质量保证金",
    "现场": r"现场|占地|临时设施",
}
ACTIONS = {
    "提供": r"提供|交付|发放",
    "审查": r"审查|审批|审核|核准",
    "通知": r"通知|报告|告知|报送|催告",
    "会审": r"会审|交底",
    "修改": r"修改|变更|补充|调整",
    "施工": r"施工|安装|实施|作业",
    "支付": r"支付|结算|计量|付款",
    "承担": r"承担|赔偿|负责|自负",
    "解除": r"解除|终止",
    "验收": r"验收|检验|试验|试车|检测",
    "保管": r"保管|保护|看管",
    "归属": r"归属|归.{0,4}所有|享有著作权|知识产权归",
    "拒绝": r"拒绝|拒收",
    "定义": r"是指|系指",
}


def _primary(scores: dict[str, int], vocabulary: dict[str, str]) -> str | None:
    if not scores or not max(scores.values()):
        return None
    order = list(vocabulary)
    return max(scores, key=lambda name: (scores[name], -order.index(name)))


def extract_semantics(text: str) -> tuple[str | None, str | None]:
    """当事人+动作+对象抽取：知识产权类强制归到著作权/归属，试车类强制归到试车。"""
    body = compact(text)
    if re.search(r"著作权|知识产权|专利|专有技术", body):
        return "著作权", "归属"
    objects = {name: len(re.findall(pattern, body)) for name, pattern in OBJECTS.items()}
    actions = {name: len(re.findall(pattern, body)) for name, pattern in ACTIONS.items()}
    obj = _primary(objects, OBJECTS)
    if re.search(r"试车|试运行", body):
        obj = "试车"
    return obj, _primary(actions, ACTIONS)


def _title(row: dict) -> str:
    lines = [line for line in row.get("lines", ()) if line.strip()]
    if not lines:
        return ""
    return re.sub(r"^\s*[（(]?\d+(?:\.\d+)*[）)]?[、.．]?\s*", "", lines[0]).strip()


def _spans(row: dict) -> tuple[TreeSpan, ...]:
    spans = []
    for item in row.get("source", ()):
        spans.append(TreeSpan(page=int(item.get("page") or 0), block=int(item.get("block") or 0),
                              bbox=tuple(item["bbox"]) if item.get("bbox") else None,
                              label=str(item.get("label") or "text")))
    return tuple(spans)


def build_tree(rows: list[dict], document_id: str, tokenizer=None) -> ClauseTree:
    """rows 为已解析条款（含 ordinal/parent/level/number/lines/source），parent 指向 ordinal。"""
    by_id = {str(row["ordinal"]): row for row in rows}
    children = {node_id: [] for node_id in by_id}
    roots = []
    for node_id, row in by_id.items():
        parent = str(row["parent"]) if row.get("parent") is not None else None
        if parent and parent in by_id:
            children[parent].append(node_id)
        else:
            roots.append(node_id)
    for node_id in children:
        children[node_id].sort(key=_ordinal_key)

    depth = {node_id: (numeric_depth(row.get("number", "")) or int(row.get("level") or 1))
             for node_id, row in by_id.items()}
    descendants: dict[str, list[str]] = {}

    def collect(node_id: str) -> list[str]:
        found = []
        for child in children[node_id]:
            found.append(child)
            found.extend(collect(child))
        descendants[node_id] = found
        return found

    for root in roots:
        collect(root)

    def has_numeric_descendant(node_id: str) -> bool:
        return any(numeric_depth(by_id[item].get("number", "")) for item in descendants[node_id])

    node_models = {}
    units = {}
    absorbed: set[str] = set()
    unnumbered_count = sum(1 for row in rows if not (row.get("number") or "").strip())
    approximate = 0
    for node_id, row in by_id.items():
        number = (row.get("number") or "").strip()
        numeric = numeric_depth(number)
        is_unit = bool(numeric) and not has_numeric_descendant(node_id)
        node_models[node_id] = TreeNode(
            node_id=node_id, number=number, title=_title(row), depth=depth[node_id],
            parent_id=str(row["parent"]) if row.get("parent") is not None else None,
            children=tuple(children[node_id]), unit_id=node_id if is_unit else None,
        )
        if not is_unit:
            continue
        text = "\n".join(line for item in [node_id, *descendants[node_id]]
                         for line in by_id[item].get("lines", ()))
        spans = tuple(span for item in [node_id, *descendants[node_id]] for span in _spans(by_id[item]))
        token_count = None
        is_approximate = False
        if tokenizer is not None:
            token_count = len(tokenizer.encode(text).ids)
            is_approximate = token_count > TOKEN_LIMIT
            approximate += int(is_approximate)
        path = []
        cursor = str(row["parent"]) if row.get("parent") is not None else None
        while cursor and cursor in by_id:
            path.append((by_id[cursor].get("number") or "").strip())
            cursor = str(by_id[cursor]["parent"]) if by_id[cursor].get("parent") is not None else None
        unit_object, unit_action = extract_semantics(text)
        units[node_id] = TreeUnit(
            unit_id=node_id, document_id=document_id, number=number, title=_title(row),
            depth=depth[node_id], path=tuple(reversed(path)), text=text, spans=spans,
            ordinals=tuple(_ordinal_key(key) for key in (node_id, *descendants[node_id])),
            object=unit_object, action=unit_action,
            parent_unit_id=None, unnumbered=not number, token_count=token_count,
            encoding_approximate=is_approximate,
        )
        absorbed.update(descendants[node_id])

    # 完全无编号（number 为空）且未随单元吸收的条款，归入最近有编号节点的单元并打标。
    def first_unit(node_id: str) -> str | None:
        if node_id in units:
            return node_id
        for item in descendants.get(node_id, ()):
            if item in units:
                return item
        return None

    for node_id, row in by_id.items():
        if (row.get("number") or "").strip() or node_id in units or node_id in absorbed:
            continue
        cursor = str(row["parent"]) if row.get("parent") is not None else None
        target = None
        while cursor and cursor in by_id:
            if (by_id[cursor].get("number") or "").strip():
                target = first_unit(cursor)
                break
            cursor = str(by_id[cursor]["parent"]) if by_id[cursor].get("parent") is not None else None
        if target is None:
            continue
        node_models[node_id] = node_models[node_id].model_copy(
            update={"unit_id": target, "absorbed_ordinals": (_ordinal_key(node_id),)})
        unit = units[target]
        extra = "\n".join(by_id[node_id].get("lines", ()))
        text = unit.text + ("\n" if unit.text else "") + extra
        unit_object, unit_action = extract_semantics(text)
        units[target] = unit.model_copy(update={
            "text": text,
            "ordinals": (*unit.ordinals, _ordinal_key(node_id)),
            "spans": unit.spans + _spans(by_id[node_id]),
            "object": unit_object, "action": unit_action,
        })

    histogram = Counter(str(value) for value in depth.values())
    return ClauseTree(
        document_id=document_id, nodes=node_models, units=units, roots=tuple(sorted(roots, key=_ordinal_key)),
        unit_count=len(units), node_count=len(node_models),
        numeric_node_count=sum(1 for row in rows if numeric_depth(row.get("number", ""))),
        unnumbered_count=unnumbered_count, approximate_count=approximate,
        max_numeric_depth=max([value for value in depth.values() if value] or [0]),
        depth_histogram=dict(sorted(histogram.items())),
    )


def merge_trees(trees: list[ClauseTree]) -> ClauseTree:
    """跨文档合并：节点与单元 ID 已带文档前缀，路径各自独立。"""
    nodes, units = {}, {}
    for tree in trees:
        nodes.update(tree.nodes)
        units.update(tree.units)
    return ClauseTree(
        document_id="+".join(tree.document_id for tree in trees), nodes=nodes, units=units,
        roots=tuple(root for tree in trees for root in tree.roots),
        unit_count=len(units), node_count=len(nodes),
        numeric_node_count=sum(tree.numeric_node_count for tree in trees),
        unnumbered_count=sum(tree.unnumbered_count for tree in trees),
        approximate_count=sum(tree.approximate_count for tree in trees),
        max_numeric_depth=max((tree.max_numeric_depth for tree in trees), default=0),
        depth_histogram={str(key): sum(tree.depth_histogram.get(str(key), 0) for tree in trees)
                         for key in sorted({int(k) for tree in trees for k in tree.depth_histogram})},
    )


def build_postings(tree: ClauseTree) -> dict[str, list[str]]:
    postings: dict[str, list[str]] = {}
    for unit in tree.units.values():
        for word in _terms(unit.text):
            postings.setdefault(word, []).append(unit.unit_id)
    return postings


def _terms(text: str) -> set[str]:
    words = re.findall(r"[\u3400-\u9fff]+|[A-Za-z0-9]+", compact(text))
    return {word[i:i + 2] for word in words for i in range(len(word) - 1)}


def save_tree(tree: ClauseTree, postings: dict[str, list[str]], folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    tree_path = folder / "clause-tree.json"
    postings_path = folder / "units-index.json"
    tree_path.write_text(json.dumps(tree.model_dump(mode="json"), ensure_ascii=False, indent=1), encoding="utf-8")
    postings_path.write_text(json.dumps({"document_id": tree.document_id, "postings": postings},
                                        ensure_ascii=False), encoding="utf-8")
    return {"tree": str(tree_path), "postings": str(postings_path),
            "units": tree.unit_count, "nodes": tree.node_count}


def load_tree(folder: Path) -> tuple[ClauseTree, dict[str, list[str]]]:
    tree = ClauseTree.model_validate_json((folder / "clause-tree.json").read_text(encoding="utf-8"))
    postings = json.loads((folder / "units-index.json").read_text(encoding="utf-8"))["postings"]
    return tree, postings
