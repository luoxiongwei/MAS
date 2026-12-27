import re


def clause_title(source, number):
    path = source.locator.get("path", ())
    if not path:
        return source.label
    part = next((name for name in ("专用条款", "通用条款", "合同协议书", "附件")
                 if any(name.replace("条款", "") in label for label in path)), path[0])
    if number is None:
        match = re.match(r"(?:第[^\s、，。]+[条款项]|\d+(?:[.．]\d+)+)", path[-1])
        number = match[0] if match else None
    if number is None:
        suffix = source.label.rpartition(" / ".join(path))[2].strip()
        number = suffix if re.fullmatch(r"\d+(?:[.．]\d+)+", suffix) else None
    return f"{part} {number}" if number else part if path[-1] == part else f"{part} {path[-1]}"


def clean(text):
    text = re.sub(r"https?://[^\s<>\])，。；]+", "", text, flags=re.IGNORECASE)
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", " ".join(text.split()))


def numbered_parts(text):
    markers = list(re.finditer(r"(?m)^[ \t]*[（(](\d+)[）)]", text))
    if len(markers) == 1 and text[:markers[0].start()].strip():
        # A lone marker after a preamble may be a condition within the clause.
        return {}
    if len({int(m[1]) for m in markers}) != len(markers):
        return {}
    return {int(m[1]): text[m.start():end].strip() for m, end in
            zip(markers, [x.start() for x in markers[1:]] + [len(text)])}


def sections_for(report):
    if report.sections:
        return [(s.title, s.reason, s.ids, s.conditional) for s in report.sections]
    owners = {r.request_id: r.issue_id for r in report.requests}
    titles = {i.issue_id: i.title for i in report.issues}
    paths = {k: p.title for p in report.assessment.paths for k in p.rights} if report.assessment else {}
    groups = {}
    for item in report.delivery.amounts:
        key = tuple(dict.fromkeys(owners.get(r, r) for r in item.right_ids)) or (item.item_id,)
        groups.setdefault((key, tuple(dict.fromkeys(paths.get(r) for r in item.right_ids))), []).append(item)
    return [("、".join(titles.get(k, rows[0].name) for k in key),
             " ".join(dict.fromkeys(row.reason for row in rows)),
             tuple(row.item_id for row in rows), False) for (key, _), rows in groups.items()]


def render_markdown(report, claimant_role, *, excerpts=None):
    lines = []
    shown = set()
    case_by_ref = {ref: attachment for attachment in report.case_attachments for ref in attachment.citations}

    slice_labels = {source.locator["slice_id"]: source.locator.get("docket") or "类案"
                    for source in report.sources.values()
                    if source.kind == "case" and source.locator.get("slice_id")}

    def prose(text):
        for sid, docket in slice_labels.items():
            text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(sid) + r"(?![A-Za-z0-9])",
                          lambda _: docket, text)
        return re.sub(r"。+[；。]", "。", text)

    def line(label, text, *, verbatim=False):
        if not verbatim:
            text = prose(text)
        if not verbatim and claimant_role != "未确认" and label:
            other = "发包人" if claimant_role == "承包人" else "承包人"
            text = text.replace(claimant_role, "己方").replace(other, "对方")
        lines.extend((f"**{clean(label)}**　{clean(text)}" if label else clean(text), ""))

    def heading(text, level):
        lines.extend((f"{'#' * (level + 1)} {clean(prose(text))}", ""))

    choices = {(p.right_id, p.ref): p.numbers for p in report.paragraphs}

    def basis(citations, *, alternative=False, rights=()):
        groups = {}
        for item in citations:
            source = report.sources[item.ref]
            loc = source.locator
            number, quote = (excerpts or {}).get((item.ref, item.quote), (None, item.quote))
            label = "合同限制条款" if alternative else "合同依据"
            if source.kind == "case":
                attachment = case_by_ref.get(item.ref)
                if not attachment:
                    continue
                title = attachment.docket
                label = "案例所列法条" if loc.get("field") == "related_laws" else "类案参考"
                identity = (attachment.case_id, title)
            else:
                title = clause_title(source, number)
                parts = numbered_parts(item.quote)
                relevant = [rid for rid in rights if item in right_basis.get(rid, ())]
                selected = {n for rid in relevant for n in choices.get((rid, item.ref), ())}
                if any((rid, item.ref) not in choices for rid in relevant):
                    selected.clear()
                if selected and selected <= parts.keys():
                    quote = " ".join(part for n, part in parts.items() if n in selected)
                    if len(selected) == 1:
                        quote = re.sub(r"^[（(]\d+[）)]\s*", "", quote)
                    quote = re.sub(r"(?<=[\u3400-\u9fff，、])\s+(?=[\u3400-\u9fff])", "", quote)
                    title += " 第" + "、".join(f"（{n}）" for n in sorted(selected)) + "项"
                elif number and quote.startswith(str(number) + " "):
                    quote = quote[len(str(number)):].lstrip()
                identity = (loc.get("clause_id", "").split(":")[0] or source.label, title)
            groups.setdefault((identity, label, title), {})[clean(quote)] = quote
        for (identity, label, title), quotes in groups.items():
            fresh = [quote for key, quote in quotes.items() if (identity, key) not in shown]
            if fresh:
                line(label, f"{title}。" + " ".join(fresh), verbatim=True)
                shown.update((identity, key) for key in quotes)
            else:
                line(label, f"{title}，条文或摘录见上文。", verbatim=True)

    delivery = report.delivery
    right_basis = {r.right_id: r.basis for r in delivery.litigation_rights}
    right_labels = {row.right_id: row.name for row in delivery.litigation_rights}
    heading("工程索赔报告、行动策略与权利说明", 0)
    if claimant_role != "未确认":
        other = "发包人" if claimant_role == "承包人" else "承包人"
        line("", f"己方为{claimant_role}，对方为{other}。本稿供己方核对和修改。")
    else:
        line("", "己方的合同身份尚待确认。")
    heading("一、索赔报告", 1)
    line("", "根据现有叙述推演可能涉及的索赔项目。同一笔价款或损失涉及多条请求路径时，可分别评估适用条件。")
    if report.assessment:
        line("案情与责任初判", report.assessment.overview)
    paths = report.assessment.paths if report.assessment else ()
    primary = report.assessment.primary_path if report.assessment else None
    if primary:
        paths = sorted(paths, key=lambda path: path.title != primary)
        line("优先核查路径", primary)
    path_by_id = {key: path.title for path in paths for key in path.rights}
    if not delivery.amounts and not delivery.options:
        line("", "现有叙述尚未形成可列明的款项建议。")
    amounts = {item.item_id: item for item in delivery.amounts}
    def render_options(items):
        groups = {}
        for item in items:
            key = (item.right_id, item.status)
            groups.setdefault(key, []).append(item)
        for (rid, status), items in groups.items():
            title = right_labels.get(rid, "待核请求")
            heading("条件性事项 · " + title, 2)
            if rid in path_by_id:
                line("适用路径", path_by_id[rid])
            line("列项说明", status + "，暂不计入当前请求。")
            reasons = {item.reason for item in items}
            if len(reasons) == 1:
                line("共同事由", items[0].reason)
            for item in items:
                description = [item.reason] if len(reasons) > 1 else []
                description.extend([item.formula, *item.conditions])
                line(item.name, "；".join(dict.fromkeys(v for v in description if v)))
            basis(tuple(dict.fromkeys(c for row in items for c in row.basis)), rights=(rid,))

    preferred = [i for i in delivery.options if primary and path_by_id.get(i.right_id) == primary]
    render_options(preferred)
    def priority(section):
        first = primary and any(path_by_id.get(rid) == primary for key in section[2] for rid in amounts[key].right_ids)
        return (not first, section[3])
    sections = sorted(sections_for(report), key=priority)
    for title, reason, ids, conditional in sections:
        rows = [amounts[key] for key in ids]
        heading(("条件性事项 · " if conditional else "") + title, 2)
        line("索赔原因", reason)
        keys = tuple(dict.fromkeys(key for row in rows for key in row.right_ids))
        if conditional:
            line("列项说明", "仅在相应费用实际发生且责任条件满足后主张，不计入当前请求。")
        if paths:
            line("适用路径", "、".join(dict.fromkeys(path_by_id[k] for k in keys if k in path_by_id)))
        refs = tuple(dict.fromkeys(c for row in rows for c in row.basis))
        basis((c for c in refs if report.sources[c.ref].kind == "clause"), rights=keys)
        lines.extend(("| 索赔项目 | 计项口径 |", "| --- | --- |"))
        for row in rows:
            lines.append(f"| {clean(prose(row.name))} | {clean(prose(row.formula or '口径待核'))} |")
        lines.append("")
        conditions = {}
        for row in rows:
            for condition in row.conditions:
                conditions.setdefault(condition, []).append(row.name)
        for condition, names in conditions.items():
            line("适用条件" if len(names) == len(rows) else "、".join(names), condition)
    if sections:
        line("请求汇总", "、".join(s[0] for s in sections if not s[3]) or "暂未形成现实请求")
    other = [i for i in delivery.options if i not in preferred]
    if other:
        line("可进一步核查的备选项目", "按各自成立条件分别核对，相同损失不重复计取。")
        render_options(other)
    heading("二、行动策略", 1)
    for category in ("预防", "减损"):
        heading(f"{category}策略", 2)
        rows = [a for a in delivery.actions if a.category == category]
        if not rows:
            line("", "当前资料不足以形成有针对性的行动。")
        for action in rows:
            line(action.owner, f"{action.trigger}。{action.action}")
            line("证据管理", action.record)
            line("对应风险", action.risk)
            if action.right_ids:
                line("对应权利", "、".join(right_labels[key] for key in action.right_ids))
    heading("三、权利说明", 1)
    line("", "以下按证据充分、程序合法且对应成立条件能够证实的情形说明诉讼请求。")
    if not delivery.litigation_rights:
        line("", "现有材料未形成可引用依据的请求。")
    rights = {r.right_id: r for r in delivery.litigation_rights}
    if not report.assessment and len(rights) > 1:
        line("复核提示", "尚无全案路径比较。下列请求须分别核对成立前提，不宜一并主张。")
    if len(paths) > 1:
        line("路径选择", "以下请求按成立前提分别评估，互斥路径不能同时成立，同一损失仅计一次。")
    def render_right(right, level):
        heading(right.name, level)
        line("路径", right.route)
        if right.obstacle:
            line("合同限制" if right.route == "合同受限的备选路径" else "主张边界", right.obstacle)
        if right.conditions:
            line("成立条件", "；".join(right.conditions))
        basis(right.basis, alternative=right.route == "合同受限的备选路径", rights=(right.right_id,))
        if note := report.right_notes.get(right.right_id):
            line("主张建议", note)
        if right.evidence:
            line("建议准备", "、".join(right.evidence))
    for path in paths:
        selected = [rights[key] for key in path.rights if key in rights]
        if selected:
            heading(path.title, 2)
            line("成立前提", path.premise)
            for right in selected:
                render_right(right, 3)
    for key, right in rights.items():
        if key not in path_by_id:
            render_right(right, 2)
    if report.assessment and report.assessment.comparison:
        heading("利益比较与行动建议", 2)
        line("", report.assessment.comparison)
    if report.case_attachments:
        heading("本地案例附件", 1)
        for attachment in report.case_attachments:
            line("参考事项", "、".join(dict.fromkeys(name for name, _ in attachment.judgments)))
            line(attachment.docket, f"随附{'、'.join(attachment.files)}。", verbatim=True)
    return "\n".join(lines).rstrip() + "\n"
