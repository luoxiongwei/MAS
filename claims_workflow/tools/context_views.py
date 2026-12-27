"""Model-facing projections. Never mutate checkpoints, evidence or delivery objects."""
import json
import os
import logging


def enabled(stage):
    # Independent switches for controlled comparisons and rollback.
    stages = os.getenv("MAS_CONTEXT", "front,contract,cases,analysis,report,repair").split(",")
    return stage in stages


def intake_view(rows, *, split_ready):
    if not enabled("front") or not split_ready:
        return rows
    output = []
    for row in rows:
        if "result" not in row:
            output.append(row)
            continue
        result = {k: v for k, v in row["result"].items() if k not in {"blocks", "ref", "chunks_ref"}}
        if "documents" in result:
            result["documents"] = [{k: v for k, v in doc.items() if k != "preview"}
                                   for doc in result["documents"]]
        output.append({**row, "result": result})
    return output


def attempt_view(steps, stage, consolidated):
    if not consolidated or len(steps) < 2 or not enabled(stage):
        return steps
    history = [{**{k: v for k, v in step.items() if k != "result"},
                "historical_count": step["result"].get("source_count")}
               for step in steps[:-1]]
    return [*history, steps[-1]]


def without_quotes(value):
    if isinstance(value, (list, tuple)):
        return [without_quotes(v) for v in value]
    if isinstance(value, dict):
        if "ref" in value and "quote" in value:
            return {"ref": value["ref"]}
        return {k: without_quotes(v) for k, v in value.items()}
    return value


def issue_view(issue):
    keys = ("issue_id", "title", "phase", "most_likely", "employer_position",
            "contractor_position", "rights", "exceptions", "exception_review",
            "decision_notes", "counter_arguments", "evidence_gaps")
    return without_quotes({k: issue[k] for k in keys if k in issue})


def submitted_view(issue):
    """Preserve conclusions and boundaries. Full findings remain available via read_issue_analysis."""
    view = issue_view(issue)
    for key in ("employer_position", "contractor_position", "decision_notes"):
        view.pop(key, None)
    view["rights"] = [{k: v for k, v in right.items() if k in
                       ("request_title", "requesting_party", "status", "text", "conditions")}
                      if isinstance(right, dict) else right for right in view.get("rights", [])]
    return view


def analysis_view(payload):
    if not enabled("analysis"):
        return payload
    stale = set(payload["stale_issues"])
    views = [{"issue_id": i["issue_id"], "title": i["title"], "status": "待重新核验"}
             if i["issue_id"] in stale else submitted_view(i) for i in payload["submitted_issues"]]
    obs = payload["observations"]
    focus = payload.get("focus") or next((x["result"]["issue_id"] for x in reversed(obs)
                  if x["tool"] == "focus_issue" and "result" in x), None)
    catalog = payload.get("issue_catalog", {})
    if focus in catalog:
        current = payload.get("coverage", {}).get(focus, focus)
        views = [view if view["issue_id"] == current or view["issue_id"] in stale else
                 {"issue_id": view["issue_id"], "title": view["title"], "collapsed": True}
                 for view in views]
        guide = [{**card, "blocks": {sid: block for sid, block in card["blocks"].items()
                                     if focus in block["recommended_for"]}}
                 for card in payload["case_guide"]]
        payload = {**payload, "focus": focus, "case_guide": guide,
                   "issue_catalog": {key: group if key == focus else {"collapsed": True}
                                     for key, group in catalog.items()}}
    history = []
    for item in obs[:-2]:
        result = item.get("result", {})
        if item["tool"] in {"read_evidence", "read_evidence_batch"} and "error" not in item:
            refs = [row["ref"] for row in result.get("items", [result]) if "ref" in row]
            history.append({"tool": item["tool"], "previously_read": refs})
        elif item["tool"] == "read_issue_analysis" and "issue_id" in result:
            history.append({"tool": item["tool"], "previously_read": result["issue_id"]})
        else:
            history.append(item)
    return {**payload, "submitted_issues": views, "observations": [{k: v for k, v in row.items() if k != "arguments_digest"}
                                                       for row in history + obs[-2:]],
            "context_note": "已提交争点为摘要。案例引用按切块 ID 查 case_guide，争点另列 refs 时优先使用。按需用 read_issue_analysis 展开，旧阅读记录不可作为当前引文，请核对最新证据。聚焦时仅展示对应推荐切块，使用 focus_issue 输入 * 恢复全案，完成前核对关联争点和相反证据。"}


def report_view(payload, review=False):
    if not enabled("report"):
        return payload
    if review and "sources" in payload:
        # Full details remain available via inspect_analysis.
        return {**payload, "issues": [without_quotes({k: v for k,v in issue.items() if k in
                ("issue_id","title","most_likely","decision_notes","evidence_gaps","exception_review")})
                for issue in payload["issues"]]}
    # Action planning requires causal analysis, but not repeated quotations.
    return {**payload, "issues": [issue_view(i) if review else without_quotes(i)
                                  for i in payload["issues"]]}


def measure(request):
    return {"messages_chars": sum(len(m["content"]) for m in request["messages"]),
            "tools_chars": len(json.dumps(request.get("tools", []), ensure_ascii=False))}


def measured(request):
    """Expose sizes only. Do not log user data, tool arguments or credentials."""
    log = logging.getLogger("claims_workflow.context")
    if log.isEnabledFor(logging.INFO):
        names = [t["function"]["name"] for t in request.get("tools", [])]
        log.info("model_input %s", {**measure(request), "available_tools": names})
    return request
