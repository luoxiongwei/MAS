from collections import defaultdict

from claims_workflow.clause_tree import build_tree
from claims_workflow.tools.contract_structure import canonical_heading


CHUNK_VERSION = "contract-five-level-tree-v1"


def _unique_sources(sources):
    seen = set()
    for source in sources:
        key = (source["block"], source.get("page"))
        if key not in seen:
            seen.add(key)
            yield source


def build_contract_chunks(clauses: list[dict]):
    """Publish complete tree units with original nodes and compatibility parent records."""
    by_ordinal = {item["ordinal"]: item for item in clauses}
    by_document = defaultdict(list)
    paths = {}
    groups = {}
    parent_for = {}
    for clause in clauses:
        ordinal = clause["ordinal"]
        by_document[clause["document_id"]].append(clause)
        ancestors = []
        current = clause
        while current:
            ancestors.append(current)
            current = by_ordinal.get(current["parent"])
        paths[ordinal] = [canonical_heading(node["lines"][0])[:90] for node in reversed(ancestors)]
        anchor = next((node for node in reversed(ancestors[1:]) if node["level"] >= 3), clause)
        parent_for[ordinal] = anchor["ordinal"]
        groups.setdefault(anchor["ordinal"], []).append(clause)

    def node_id(ordinal):
        return f"{by_ordinal[ordinal]['document_id']}:{ordinal}"

    def body(ordinals):
        return "\n".join(line for ordinal in ordinals for line in by_ordinal[ordinal]["lines"])

    def sources(ordinals):
        return list(_unique_sources(source for ordinal in ordinals for source in by_ordinal[ordinal]["source"]))

    parents = []
    nodes = []
    children = []
    for ordinal, members in groups.items():
        record = by_ordinal[ordinal]
        ordinals = [item["ordinal"] for item in members]
        parents.append({"id": node_id(ordinal), "ordinal": ordinal, "document_id": record["document_id"],
                        "number": record["number"], "path": paths[ordinal], "clause_ordinals": ordinals,
                        "section_kind": record.get("section_kind", "body"),
                        "contract_part": record.get("contract_part", "unclassified"),
                        "text": body(ordinals), "source": sources(ordinals)})

    for document, rows in by_document.items():
        tree = build_tree(rows, document)
        covered = {ordinal for unit in tree.units.values() for ordinal in unit.ordinals}
        for item in rows:
            ordinal = item["ordinal"]
            parent = tree.nodes[str(ordinal)].parent_id
            node = {"id": node_id(ordinal), "ordinal": ordinal, "document_id": document,
                    "number": item["number"], "path": paths[ordinal], "text": body((ordinal,)),
                    "source": sources((ordinal,)), "parent_id": node_id(int(parent)) if parent else None}
            nodes.append(node)
            unit = tree.units.get(str(ordinal))
            if unit is None and ordinal in covered:
                continue
            unit_ordinals = unit.ordinals if unit else (ordinal,)
            text = body(unit_ordinals)
            children.append({"id": node["id"], "node_id": node["id"], "ordinal": parent_for[ordinal],
                             "parent_id": node_id(parent_for[ordinal]), "document_id": document,
                             "number": node["number"], "path": node["path"], "unit_ordinals": list(unit_ordinals),
                             "contract_part": item.get("contract_part", "unclassified"),
                             "section_kind": item.get("section_kind", "body"), "text": text,
                             "source": sources(unit_ordinals),
                             "embedding_text": "\n".join((" / ".join(node["path"])[-360:], text))})
    return {"version": CHUNK_VERSION, "parents": parents, "children": children, "nodes": nodes}
