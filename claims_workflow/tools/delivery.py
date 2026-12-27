from collections import defaultdict

from claims_workflow.report_contracts import ClaimAmount, ClaimOption, FormulaVariable, LitigationRight, ReportDelivery, StrategyAction


# Symbolic calculation only. Each variable names the record the user must supply.
FORMULAS = (
    (("进度款",), "到期进度款本金", "到期审定进度款 − 对应已付款 − 有依据的同笔扣减",
     (("到期审定进度款", "签审支付申请及付款节点"), ("对应已付款", "分期付款流水"),
      ("有依据的同笔扣减", "扣减条款及核对单"))),
    (("结算工程款", "已完合格工程价款", "结算价款"), "已完工程价款",
     "经确认的已完工程价款 − 已付款 − 有依据的扣减",
     (("经确认的已完工程价款", "工程量、验收及计价结算资料"), ("已付款", "付款及对账记录"),
      ("有依据的扣减", "合同、签证或双方确认的扣减依据"))),
    (("折价补偿",), "已完工程折价补偿", "按适用计价依据确定的已完合格工程价值 − 对应已付款",
     (("已完合格工程价值", "已完范围、质量验收、计价或鉴定材料"), ("对应已付款", "付款凭证"))),
    (("利息",), "逾期付款利息", "各期间的到期未付本金 × 适用利率 × 对应计息期间，按利率期间分段归集",
     (("到期未付本金", "分期审定价款和实际付款"), ("适用利率", "适用约定或依据"),
      ("计息期间", "应付款日、分期付款日和计息截止日资料"))),
    (("窝工", "停工损失", "机械调迁", "材料积压"), "停工直接损失",
     "可归责停工期间有凭证的人工、设备、材料和调运支出 − 可避免或已补偿部分",
     (("可归责停工期间", "停复工文件及施工日志"), ("有凭证的支出", "台班、租赁、工资及调运凭证"),
      ("可避免或已补偿部分", "调配、减损措施及付款记录"))),
    (("质保金", "保证金", "应退余额"), "应返还保证金", "实际扣留且已到返还期的款项 − 有依据的扣减 − 已返还部分",
     (("实际扣留且已到返还期的款项", "扣留账目、返还条款和起算记录"), ("有依据的扣减", "维修归责和实际费用凭证"),
      ("已返还部分", "付款流水"))),
    (("不当扣减", "维修费抵扣", "不当扣款"), "被不当扣减的款项", "实际扣减额 − 有依据的扣减额 − 已返还部分",
     (("实际扣减额", "扣款通知及对账记录"), ("有依据的扣减额", "通知、修复、费用及合同材料"),
      ("已返还部分", "返还凭证"))),
    (("工程尾款",), "工程尾款", "满足付款节点的尾款 − 对应已付及有依据的扣减",
     (("满足付款节点的尾款", "合同付款节点、审定价款及相应保函"), ("对应已付及有依据的扣减", "付款及扣减凭证"))),
    (("退场遣散",), "退场与遣散费用", "符合合同约定且实际发生的退场、遣散支出 − 已计入其他项目或已支付部分",
     (("实际发生的退场、遣散支出", "退场交接、人员安排与实际支付凭证"),
      ("已计入其他项目或已支付部分", "费用明细及双方对账"))),
    (("已付合规材料设备",), "已购材料和设备费用", "符合结清条件的实际采购支出 − 已回收价值 − 已计入工程价款部分",
     (("实际采购支出", "采购、到货、交接及付款凭证"), ("已回收价值", "退货、调配或处置记录"),
      ("已计入工程价款部分", "计量和结算清单"))),
)


CASE_LAW_CHECK = "核对案例切片所列条文的原文、版本和本案适用条件。"

SPECIFIC_BASIS = {
    "逾期付款利息": ("利息", "计息", "利率"),
    "被不当扣减的款项": ("不当扣减", "不得扣减", "返还扣", "抵扣", "抵销", "扣减工程价款"),
}


def amount_basis(name, citations, sources):
    citations = tuple(c for c in citations if sources[c.ref].kind in {"clause", "case"})
    clauses = tuple(c for c in citations if sources[c.ref].kind == "clause")
    if not clauses:
        return ()
    required = SPECIFIC_BASIS.get(name)
    if not required:
        return citations
    matched = tuple(c for c in clauses if any(term in c.quote for term in required))
    if not matched:
        return ()
    return (*matched, *(c for c in citations if sources[c.ref].kind == "case"))


def formula_rows(item):
    rows = [row for row in FORMULAS if any(word in item.name for word in row[0])]
    # A partial string match must not broaden a specific expense into a whole category.
    if len(rows) == 1:
        aliases, name, formula, variables = rows[0]
        if name not in SPECIFIC_BASIS and item.name != name:
            if item.name not in aliases or name == "停工直接损失":
                return []
            return [(aliases, item.name, formula, variables)]
    return rows


def build_delivery(report, claimant_role="承包人"):
    issues = {issue.issue_id: issue for issue in report.issues}
    warnings = []
    entries = []
    options = {}

    from claims_workflow.report_contracts import RegisterEntry
    register = []
    paths = {k: p.title for p in report.assessment.paths for k in p.rights} if report.assessment else {}

    def add_option(rid, name, item, reason, citations, status="直接依据待核", formula=""):
        key = (rid, name)
        earlier = options.get(key)
        refs = tuple(c for c in citations if report.sources[c.ref].kind in {"case", "clause"})
        options[key] = ClaimOption(right_id=rid, name=name, status=status, formula=formula,
                                   reason=earlier.reason if earlier else item.reason or reason,
                                   conditions=tuple(dict.fromkeys((*(earlier.conditions if earlier else ()), item.conditions))),
                                   basis=tuple(dict.fromkeys((*(earlier.basis if earlier else ()), *refs))))

    for request in report.requests:
        right = request.finding
        issue = issues[request.issue_id]
        if (right.requesting_party or "承包人") != claimant_role:
            continue
        rid = request.request_id
        basis = tuple(c for c in right.citations if report.sources[c.ref].kind in {"clause", "case"})
        case_route = request.basis == "案例法条线索"
        restricted = request.readiness in {"存在合同限制", "条件未满足"}
        has_clause = any(report.sources[c.ref].kind == "clause" for c in basis)
        route = ("条件性请求" if restricted else "法定请求" if case_route else
                 "合同请求" if has_clause else "依据待核")
        conditions = tuple(c.text for c in right.conditions)
        if case_route:
            conditions += (CASE_LAW_CHECK,)
        names = tuple(dict.fromkeys(item.name for item in right.items))
        title = right.request_title or ("、".join(names) if names else issue.title)
        if not right.request_title and "停工直接损失" in names:
            title = "合同无效时请求赔偿停工损失" if "无效" in right.text else "有效合同下请求赔偿停工损失"
        reason = (issue.most_likely or right).text
        register.append(RegisterEntry(request_id=rid, issue_id=issue.issue_id, title=title,
                                      status=request.readiness, route=route, items=names, conditions=conditions))
        reserve = restricted or case_route or not has_clause
        if reserve:
            status = request.readiness if restricted else ("适用法条与损失范围待核" if case_route else "直接依据待核")
            for item in right.items:
                for _, name, formula, _ in formula_rows(item) or [((), item.name, "", ())]:
                    add_option(rid, name, item, reason, item.citations or basis, status, formula)
        entries.append((rid, issue, title, route, conditions, basis, () if reserve else right.items,
                        reason, right.text if restricted or route == "依据待核" else None))
    for issue in report.issues:
        for index, exception in enumerate(issue.exceptions, 1):
            if (claimant_role != "承包人" or exception.status == "现有材料不支持"
                    or not exception.legal_basis.citations):
                continue
            title = exception.right
            entries.append((f"{issue.issue_id}-E{index}", issue, title, "合同受限的备选路径",
                            (*(c.text for c in exception.conditions), CASE_LAW_CHECK),
                            tuple(c for c in (*exception.contract_barrier.citations, *exception.legal_basis.citations,
                                              *exception.comparable_cases)
                                  if report.sources[c.ref].kind in {"clause", "case"}),
                            exception.items, exception.path,
                            exception.contract_barrier.text))

    rights_by_issue = defaultdict(list)
    for right_id, issue, *_ in entries:
        rights_by_issue[issue.issue_id].append(right_id)
    actions = []
    action_ids = defaultdict(list)
    groups = defaultdict(list)
    for action in report.actions:
        groups[(action.purpose == "减损", action.owner, action.trigger, action.action, action.record)].append(action)
    for (mitigation, owner, trigger, work, record), group in groups.items():
        action_id = f"A{len(actions) + 1:02}"
        issue_ids = tuple(dict.fromkeys(action.issue_id for action in group))
        for issue_id in issue_ids:
            action_ids[issue_id].append(action_id)
        actions.append(StrategyAction(
            action_id=action_id, category="减损" if mitigation else "预防",
            risk="；".join(dict.fromkeys(action.gap for action in group)), owner=owner, trigger=trigger, action=work,
            record=record, right_ids=tuple(dict.fromkeys(r for key in issue_ids for r in rights_by_issue[key])),
        ))
    amounts = {}
    rights = []
    for right_id, issue, title, route, conditions, basis, items, reason, obstacle in entries:
        evidence = issue.evidence_gaps
        if issue.most_likely is None:
            warnings.append(f"争点「{issue.title}」缺少有依据的首选判断。")
        if not conditions:
            conditions = tuple(item.conditions for item in items)
        rights.append(LitigationRight(right_id=right_id, name=title, route=route, conditions=conditions,
                                     basis=basis, evidence=evidence, action_ids=tuple(action_ids[issue.issue_id]),
                                     obstacle=obstacle))
        for item in items:
            matches = formula_rows(item)
            if not matches:
                matches = [((), item.name, "", ())]
            for _, name, formula, variables in matches:
                candidate = item.citations or basis
                if route == "合同受限的备选路径" and not item.citations:
                    candidate = tuple(c for c in basis if report.sources[c.ref].kind == "case")
                item_basis = amount_basis(name, candidate, report.sources)
                if not item_basis:
                    add_option(right_id, name, item, reason, candidate, formula=formula)
                    continue
                # Keep alternative legal routes separate. Repeated entries on the same route share an item.
                path = paths.get(right_id)
                key = name, route, path
                if key not in amounts:
                    amounts[key] = ClaimAmount(
                        item_id=f"M{len(amounts) + 1:02}", name=name, reason=item.reason or reason,
                        basis=item_basis, formula=formula,
                        variables=tuple(FormulaVariable(name=label, material=material) for label, material in variables),
                        right_ids=(right_id,), conditions=(item.conditions,),
                    )
                else:
                    existing = amounts[key]
                    amounts[key] = existing.model_copy(update={
                        "right_ids": tuple(dict.fromkeys((*existing.right_ids, right_id))),
                        "basis": tuple(dict.fromkeys((*existing.basis, *item_basis))),
                        "conditions": tuple(dict.fromkeys((*existing.conditions, item.conditions))),
                    })
    if not (amounts or options or actions or rights):
        warnings.append("现有材料尚未形成可交付的推演或行动建议。")
    warnings.extend(gap for gap in report.gaps if "未通过结构或原文引用复核" in gap)
    valid_right_ids = {right.right_id for right in rights}
    actions = [action.model_copy(update={"right_ids": tuple(r for r in action.right_ids if r in valid_right_ids)})
               for action in actions]
    supported = {(rid, item.name) for item in amounts.values() for rid in item.right_ids}
    return ReportDelivery(claim_register=tuple(register), amounts=tuple(amounts.values()), actions=tuple(actions), litigation_rights=tuple(rights),
                          options=tuple(item for item in options.values() if (item.right_id, item.name) not in supported),
                          validation_issues=tuple(dict.fromkeys(warnings)))
