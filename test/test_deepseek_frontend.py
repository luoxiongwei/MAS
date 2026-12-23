import json
import unittest

import httpx

from claims_workflow.deepseek_frontend import DeepSeekFrontendPolicy, IntakeSubmission
from claims_workflow.demo import demo_input
from claims_workflow.frontend_tools import build_frontend_tools


class DeepSeekFrontendTests(unittest.TestCase):
    def test_private_contract_observations_are_reduced_to_metadata(self):
        claim = demo_input()
        document_id = claim.document_ids[0]

        def provider(request):
            body = json.loads(request.content)
            contents = body["messages"][1]["content"]
            data = json.loads(contents)
            self.assertNotIn("私有正文", contents)
            self.assertNotIn("私有解析告警", contents)
            self.assertEqual(data["user_identified_contracts"], ["D1"])
            self.assertEqual(data["observations"][0]["result"]["documents"], [{"id": "D1", "blocks": 7, "clause_headings": 0}])
            self.assertEqual(data["observations"][1]["result"], {"total_blocks": 7})
            self.assertNotIn("read_document", [tool["function"]["name"] for tool in body["tools"]])
            return httpx.Response(200, json={
                "model": "deepseek-flash", "usage": {"total_tokens": 20}, "choices": [{
                    "finish_reason": "tool_calls", "message": {"tool_calls": [{
                        "function": {"name": "split_clauses", "arguments": "{}"},
                    }]},
                }],
            })

        observations = [
            {"tool": "parse_document", "status": "ok", "result": {"ref": "parsed-id",
                "documents": [{"id": document_id, "blocks": 7, "preview": "私有正文"}], "gaps": ["私有解析告警"]}},
            {"tool": "read_document", "status": "ok", "result": {"blocks": [{"text": "私有正文"}], "total_blocks": 7}},
        ]
        with httpx.Client(transport=httpx.MockTransport(provider)) as client:
            model = DeepSeekFrontendPolicy(client, "test-key", contract_ids=(document_id,))
            result = model(claim=claim, tools=build_frontend_tools(None).schemas(), observations=observations,
                           remaining_tokens=1000, remaining_seconds=10)
        self.assertEqual(result.action.arguments, {"ref": "parsed-id", "contract_document_ids": [document_id]})

    def test_request_fields_match_registered_frontend_contract(self):
        claim = demo_input()

        def provider(request):
            payload = json.loads(request.content)
            tools = {entry["function"]["name"]: entry["function"]["parameters"] for entry in payload["tools"]}
            event = tools["extract_facts"]["$defs"]["EventResponsibility"]
            self.assertIn("reason", event["required"])
            self.assertNotIn("rationale", payload["messages"][0]["content"])
            self.assertEqual(tools["submit_intake"], IntakeSubmission.model_json_schema())
            observed = json.loads(payload["messages"][1]["content"])["observations"]
            self.assertEqual(observed[0]["result"]["cleanup_summary"]["removed_watermark_count"], 22)
            return tool_response("submit_intake", {"search_terms": ["停工"], "gaps": []})

        observations = [{"tool": "split_clauses", "status": "ok", "result": {
            "ref": "clauses-id", "chunks_ref": "chunks-id", "clauses": 6,
            "cleanup_summary": {"removed_watermark_count": 22, "suspected_watermark_count": 0},
        }}]
        with httpx.Client(transport=httpx.MockTransport(provider)) as client:
            policy = DeepSeekFrontendPolicy(client, "test-key")
            result = policy(claim=claim, tools=build_frontend_tools(None).schemas(), observations=observations,
                            remaining_tokens=1000, remaining_seconds=10)
        self.assertEqual(result.action.search_terms, ("停工",))
        self.assertEqual(result.action.chunks_ref, "chunks-id")

    def test_known_watermark_guard_reopens_split_then_rebinds_index(self):
        claim = demo_input()
        observations = [
            {"tool": "parse_document", "status": "ok", "result": {"ref": "parsed-id",
                "documents": [{"id": claim.document_ids[0], "blocks": 1}]}},
            {"tool": "split_clauses", "status": "ok", "result": {"ref": "old-clauses",
                                                               "chunks_ref": "old-chunks", "clauses": 1}},
            {"tool": "link_references", "status": "ok", "result": {"ref": "old-links"}},
            {"tool": "embed_and_index", "status": "error", "code": "stale_contract_cleanup",
             "message": "正文出现可识别水印，请先切分"},
        ]

        def provider(request):
            payload = json.loads(request.content)
            tools = {entry["function"]["name"] for entry in payload["tools"]}
            if len(json.loads(payload["messages"][1]["content"])["observations"]) == 4:
                self.assertIn("split_clauses", tools)
                self.assertNotIn("embed_and_index", tools)
                return tool_response("split_clauses", {})
            self.assertIn("link_references", tools)
            self.assertIn("embed_and_index", tools)
            return tool_response("embed_and_index", {})

        with httpx.Client(transport=httpx.MockTransport(provider)) as client:
            policy = DeepSeekFrontendPolicy(client, "test-key", contract_ids=claim.document_ids)
            tools = build_frontend_tools(None).schemas()
            first = policy(claim=claim, tools=tools, observations=observations, remaining_tokens=1000, remaining_seconds=10)
            self.assertEqual(first.action.arguments["ref"], "parsed-id")
            observations.append({"tool": "split_clauses", "status": "ok", "result": {
                "ref": "clean-clauses", "chunks_ref": "clean-chunks", "clauses": 1,
            }})
            second = policy(claim=claim, tools=tools, observations=observations, remaining_tokens=1000, remaining_seconds=10)
            self.assertEqual(second.action.arguments["ref"], "clean-chunks")


def tool_response(name, arguments):
    return httpx.Response(200, json={
        "model": "mock", "usage": {"total_tokens": 20},
        "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
            {"function": {"name": name, "arguments": json.dumps(arguments)}},
        ]}}],
    })
