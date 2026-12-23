"""Compare recorded message sizes locally without transmitting claim data."""
import json
import os
from pathlib import Path
from claims_workflow.tools.context_views import analysis_view, attempt_view, measure, report_view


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
            if stage in ("contract", "cases"):
                data["attempts"] = attempt_view(data["attempts"], stage, True)
            elif stage == "analysis":
                data = analysis_view(data)
            elif stage == "report":
                data = report_view(data, "draft" in data)
            msg["content"] = json.dumps(data, ensure_ascii=False)
            new.append(measure(request)["messages_chars"])
        if old:
            print(role, len(old), sum(old), sum(new), max(old), max(new), sum(tools))


if __name__ == "__main__":
    import sys
    os.environ.setdefault("MAS_CONTEXT", "contract,cases,analysis,report,repair")
    print("role turns before after peak_before peak_after original_tool_chars")
    replay(Path(sys.argv[1]))
