import json
from hashlib import sha256
from uuid import uuid4
import logging
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver

from claims_workflow.contracts import IntakeResult, RunInput
from claims_workflow.agent.deepseek_frontend import DeepSeekFrontendPolicy, DeepSeekPolicyError
from claims_workflow.tools.frontend_backends import BGE_M3, LocalDocumentParser, QdrantIndexer
from claims_workflow.agent.frontend_react import DecisionPolicy, ReActBudget, build_frontend_react
from claims_workflow.tools.frontend_tools import ToolContext, ToolFailure, build_frontend_tools


_status_lock = Lock()
_index_lock = Lock()


def save_status(path: Path, status: dict):
    with _status_lock:
        with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(status, stream, ensure_ascii=False)
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_status(path: Path):
    with _status_lock:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"status": "saved", "actions": []}


def local_indexer(path: Path | None, cache: Path | None = None, model_dir: Path | None = None, *,
                  dense_model: str = BGE_M3):
    if dense_model != BGE_M3:
        raise ValueError("新项目合同索引必须采用 BGE-M3。")
    if path is None:
        return None

    def index(context, chunks_ref, chunks):
        from qdrant_client import QdrantClient

        try:
            with _index_lock, closing(QdrantClient(path=str(path))) as client:
                indexer = QdrantIndexer.local_models(client, cache_dir=cache, dense_model_dir=model_dir,
                                                    offline=True, dense_model=dense_model)
                return indexer(context, chunks_ref, chunks)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise ToolFailure("index_unavailable", "本地索引或嵌入模型不可用，快照未发布。") from error

    return index


def run_frontend(claim: RunInput, data_dir: Path, api_key: str | None = None, indexer=None, *,
                 decision_policy: DecisionPolicy | None = None, low_memory: bool = False):
    folder = data_dir / claim.matter_id
    status_path = folder / "frontend.json"
    artifact_dir = folder / "artifacts"
    run_id = uuid4().hex
    scope = sha256(claim.scope_json().encode()).hexdigest()
    actions = []
    page_progress = None

    def publish(status, **details):
        save_status(status_path, {"status": status, "run_id": run_id, "scope": scope, "actions": actions, "page_progress": page_progress, **details})

    def on_page(page, total):
        nonlocal page_progress
        page_progress = {"page": page, "total": total}
        publish("running")

    try:
        publish("running")
        registry = build_frontend_tools(LocalDocumentParser(progress=on_page, low_memory=low_memory), indexer)
        with ExitStack() as resources:
            saver = resources.enter_context(SqliteSaver.from_conn_string(str(folder / "frontend.sqlite3")))
            if decision_policy is None:
                client = resources.enter_context(httpx.Client())
                model = DeepSeekFrontendPolicy(client, api_key or "")
            else:
                model = decision_policy

            def policy(**inputs):
                observed = inputs["observations"]
                for action, result in zip(actions, observed):
                    action["status"] = result["status"]
                    if result["status"] == "error":
                        action["message"] = result["message"]
                publish("running")
                decision = model(**inputs)
                actions.append({"name": getattr(decision.action, "name", "submit_intake"), "status": "running"})
                publish("running")
                return decision

            graph = build_frontend_react(registry, policy, intake_dir=data_dir, artifact_dir=artifact_dir,
                                         checkpointer=saver, budget=ReActBudget(steps=10, seconds=600))
            config = {"configurable": {"thread_id": f"front-{scope}-{run_id}"}}
            state = graph.invoke({"claim": claim.model_dump_json()}, config)
            observations = graph.get_state(config).values.get("observations", [])
            for action, result in zip(actions, observations):
                action["status"] = result["status"]
                if result["status"] == "error":
                    action["message"] = result["message"]
            model_name = getattr(model, "reported_model", None)
            tokens = getattr(model, "tokens", None)

        result = IntakeResult.model_validate_json(state["intake"])
        context = ToolContext(claim, data_dir, artifact_dir)
        matter = context.load(result.matter_ref, "matter") if result.matter_ref else {}
        events = matter.get("event_responsibilities", [])
        clauses = context.load(result.clauses_ref, "clauses") if result.clauses_ref else []
        chunks = context.load(result.chunks_ref, "chunks") if result.chunks_ref else {}
        links = context.load(result.links_ref, "links")["links"] if result.links_ref else []
        parsed = context.load(result.parsed_ref, "parsed") if result.parsed_ref else []
        coverage = [{"document_id": doc["document_id"], "total_pages": doc.get("total_pages"),
                     "missing_pages": doc.get("missing_pages", []),
                     "low_confidence_pages": doc.get("low_confidence_pages", [])} for doc in parsed]
        submitted = any(action["name"] == "submit_intake" and action["status"] == "ok" for action in actions)
        complete = submitted and not result.gaps and len(events) >= 5 and all((
            result.parsed_ref, result.clauses_ref, result.chunks_ref, result.links_ref, result.contract_snapshot_ref,
        ))
        for action in actions:
            if action["status"] == "running":
                action["status"] = "skipped"
        publish("completed" if complete else "partial", result={
            "intake": result.model_dump(mode="json"), "events": events,
            "fact_count": len(matter.get("facts", [])), "clause_count": len(clauses),
            "parent_count": len(chunks.get("parents", [])), "child_count": len(chunks.get("children", [])),
            "unresolved_links": sum(not link["candidates"] for link in links),
            "model": model_name, "tokens": tokens, "page_coverage": coverage,
            "general_terms": chunks.get("general_terms", {}), "cleanup_summary": chunks.get("cleanup_summary", {}),
        })
    except DeepSeekPolicyError as error:
        publish("failed", message=str(error))
    except Exception:
        logging.getLogger(__name__).exception("Frontend job failed for %s", claim.matter_id)
        publish("failed", message="前台处理失败，受理材料已保存。")
