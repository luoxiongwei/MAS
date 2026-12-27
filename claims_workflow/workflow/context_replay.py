"""Compare recorded message sizes locally without transmitting claim data."""
import json
import os
from pathlib import Path
from claims_workflow.tools.context_views import intake_view, analysis_view, attempt_view, measure, report_view


def replay(folder):
    for role, stage in (("front", "front"), ("contract", "contract"), ("cases", "cases"),
                        ("analysis", "analysis"), ("writer", "report")):
        old, new, tools = [], [], []
        for path in sorted(folder.glob(f"{role}-in-*.json")):
            request = json.loads(path.read_bytes())
            stats = measure(request)
            old.append(stats["messages_chars"])
            tools.append(stats["tools_chars"])
            msg = request["messages"][-1]
            data = json.loads(msg["content"])
            if stage == "front":
                rows = data.get("observations", [])
                latest = next((r for r in reversed(rows) if (r["tool"] == "split_clauses"
                               and r["status"] == "ok") or r.get("code") == "stale_contract_cleanup"), {})
                data["observations"] = intake_view(rows, split_ready=latest.get("status") == "ok")
            elif stage in ("contract", "cases") and "attempts" in data:
                data["attempts"] = attempt_view(data["attempts"], stage, True)
            elif stage == "analysis":
                data = analysis_view(data)
            elif stage == "report":
                data = report_view(data, "draft" in data)
            msg["content"] = json.dumps(data, ensure_ascii=False)
            new.append(measure(request)["messages_chars"])
        if old:
            actions = [json.loads(path.read_bytes()) for path in sorted(folder.glob(f"{role}-out-*.json"))]
            repeats = sum(bool(a.get("name")) and a.get("name") == b.get("name")
                          and a.get("arguments") == b.get("arguments") for a, b in zip(actions, actions[1:]))
            print(role, len(old), sum(old), sum(new), max(old), max(new), sum(tools), len(actions), repeats)


if __name__ == "__main__":
    import sys
    os.environ.setdefault("MAS_CONTEXT", "front,contract,cases,analysis,report,repair")
    print("role turns before after peak_before peak_after original_tool_chars recorded_actions adjacent_identical")
    replay(Path(sys.argv[1]))
