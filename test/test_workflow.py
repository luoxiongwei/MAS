import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from claims_workflow.contracts import RetrievalUnavailable, SearchResult
from claims_workflow.demo import DemoWorkers, demo_input
from claims_workflow.graph import build_workflow


class ParallelWorkers(DemoWorkers):
    def __init__(self):
        self.barrier = threading.Barrier(2, timeout=5)

    def retrieve_cases(self, task):
        self.barrier.wait()
        return super().retrieve_cases(task)

    def retrieve_clauses(self, task):
        if task.follow_up is None:
            self.barrier.wait()
        return super().retrieve_clauses(task)


class DegradedWorkers(DemoWorkers):
    def retrieve_cases(self, task):
        raise RetrievalUnavailable

    def retrieve_clauses(self, task):
        if task.follow_up:
            raise RetrievalUnavailable
        return super().retrieve_clauses(task)


class WorkflowTests(unittest.TestCase):
    config = {"configurable": {"thread_id": "test-run"}}

    def start(self, graph):
        paused = graph.invoke({"claim": demo_input().model_dump_json()}, self.config)
        self.assertIn("__interrupt__", paused)
        self.assertIn("cases", paused)
        self.assertIn("clauses", paused)
        self.assertIn("analysis", paused)
        self.assertEqual(paused["__interrupt__"][0].value["question"], "请补充停工令何时解除。")

    def test_parallel_retrieval_and_sqlite_resume(self):
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "checkpoints.sqlite3")
            with SqliteSaver.from_conn_string(path) as saver:
                self.start(build_workflow(ParallelWorkers(), saver))
            with SqliteSaver.from_conn_string(path) as saver:
                graph = build_workflow(ParallelWorkers(), saver)
                final = graph.invoke(Command(resume={"text": "11 月 6 日"}), self.config)

        self.assertEqual(final["outcome"], "draft_ready")
        self.assertTrue(final["follow_up_used"])
        clauses = SearchResult.model_validate_json(final["clauses"])
        self.assertEqual(clauses.source_refs, ("demo:contract:suspension", "demo:addendum:delivery"))

    def test_invalid_clarification_pauses_again(self):
        graph = build_workflow(DemoWorkers(), InMemorySaver())
        self.start(graph)
        paused = graph.invoke(Command(resume={"text": " "}), self.config)
        self.assertTrue(paused["__interrupt__"][0].value["error"])
        final = graph.invoke(Command(resume={"text": "11 月 6 日"}), self.config)
        self.assertEqual(final["outcome"], "draft_ready")

    def test_failed_branch_and_follow_up_preserve_prior_clauses(self):
        graph = build_workflow(DegradedWorkers(), InMemorySaver())
        self.start(graph)
        final = graph.invoke(Command(resume={"text": "11 月 6 日"}), self.config)
        self.assertEqual(final["outcome"], "draft_with_gaps")
        clauses = SearchResult.model_validate_json(final["clauses"])
        self.assertEqual(clauses.source_refs, ("demo:contract:suspension",))
        self.assertTrue(any("补检索额度" in message for message in final["warnings"]))
