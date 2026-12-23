"""Model-facing projections. Never mutate checkpoints, evidence or delivery objects."""
import json
import os
import logging


def enabled(stage):
    # Independent switches for controlled comparisons and rollback.
    stages = os.getenv("MAS_CONTEXT", "").split(",")
    return stage in stages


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


def analysis_view(payload):
    if not enabled("analysis"):
        return payload
    stale = set(payload["stale_issues"])
    views = [{"issue_id": i["issue_id"], "title": i["title"], "status": "待重新核验"}
             if i["issue_id"] in stale else issue_view(i) for i in payload["submitted_issues"]]
    obs = payload["observations"]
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
            "context_note": "已提交争点为摘要。按需用 read_issue_analysis 展开，旧阅读记录不可作为当前引文，请核对最新证据。全案完成前核对关联争点和相反证据。"}


def report_view(payload, review=False):
    if not enabled("report"):
        return payload
    # Preserve all reasoning for action planning, all verbatim citations in the draft.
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
