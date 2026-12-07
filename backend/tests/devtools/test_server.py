import io
import json

import pytest

from devtools.server import TOOLS, argument_problem, call_tool, handle, serve


def request(method, params=None, request_id=1):
    """Builds a JSON-RPC request"""
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}


class TestArgumentProblem:
    @pytest.mark.parametrize(
        "arguments, problem",
        [
            ({}, None),
            ({"project": "frontend", "filter": "grid"}, None),
            ({"other": "x"}, "Unknown argument 'other'."),
            ({"filter": 7}, "filter must be text."),
            ({"project": "docs"}, "project must be one of: backend, frontend, training."),
            ({"filter": "x" * 201}, "filter is longer than 200 characters."),
        ],
    )
    def test_checks_names_types_choices_and_lengths(self, arguments, problem):
        assert argument_problem(TOOLS["run_tests"], arguments) == problem


class TestCallTool:
    def test_wraps_the_tool_text(self):
        result = call_tool({"name": "list_routes", "arguments": {"filter": "health"}})

        assert "/api/health" in result["content"][0]["text"]
        assert "isError" not in result

    def test_reports_bad_arguments_as_a_tool_error(self):
        result = call_tool({"name": "list_routes", "arguments": {"filter": 3}})

        assert result == {"content": [{"type": "text", "text": "filter must be text."}], "isError": True}


class TestHandle:
    def test_answers_the_handshake_in_the_client_version(self):
        reply = handle(request("initialize", {"protocolVersion": "2025-11-25"}))

        assert reply["result"]["protocolVersion"] == "2025-11-25"
        assert reply["result"]["capabilities"] == {"tools": {}}

    def test_lists_every_tool_with_its_arguments(self):
        tools = handle(request("tools/list"))["result"]["tools"]

        assert [tool["name"] for tool in tools] == ["run_tests", "list_routes", "route_coverage", "check_limits"]
        assert tools[0]["inputSchema"]["properties"]["project"]["enum"] == ["backend", "frontend", "training"]

    @pytest.mark.parametrize(
        "message, code",
        [(request("tools/call", {"name": "nope"}), -32602), (request("resources/list"), -32601)],
    )
    def test_refuses_unknown_tools_and_methods(self, message, code):
        assert handle(message)["error"]["code"] == code

    @pytest.mark.parametrize(
        "message",
        [{"jsonrpc": "2.0", "method": "notifications/initialized"}, {"jsonrpc": "2.0", "id": 4, "result": {}}],
    )
    def test_does_not_answer_notifications_or_replies(self, message):
        assert handle(message) is None


class TestServe:
    def test_answers_each_line_in_order(self):
        incoming = io.StringIO(
            json.dumps(request("ping", request_id=1))
            + "\n\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
            + "\nnot json\n"
        )
        outgoing = io.StringIO()
        serve(incoming, outgoing)
        replies = [json.loads(line) for line in outgoing.getvalue().splitlines()]

        assert replies == [
            {"jsonrpc": "2.0", "id": 1, "result": {}},
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Not valid JSON"}},
        ]
