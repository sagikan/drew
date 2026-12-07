import json
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from .tools.check_limits import check_limits
from .tools.list_routes import list_routes
from .tools.route_coverage import route_coverage
from .tools.run_tests import PROJECTS, run_tests

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
SERVER_INFO = {"name": "drew", "version": "1.0.0"}
# Used only when the client doesn't name the protocol version it speaks
PROTOCOL_VERSION = "2025-06-18"
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
PARSE_ERROR = -32700
PATH_FILTER = {
    "type": "string",
    "maxLength": 100,
    "description": 'Only routes whose path contains this text, for example "draw"',
}


@dataclass(frozen=True)
class Tool:
    """A tool the server offers: what it does, the arguments it takes, and what runs it with the checked arguments"""

    description: str
    arguments: dict[str, dict]
    run: Callable[[dict[str, str]], str]


TOOLS = {
    "run_tests": Tool(
        "Run the unit tests of the backend (default), the frontend or the training code (on the CPU), never the "
        "database tests, and return a short summary: the pass count and only the failing tests with trimmed messages. "
        "Use this instead of running pytest or npm test and reading their output.",
        {
            "project": {
                "type": "string",
                "enum": list(PROJECTS),
                "description": "Which project to test, backend by default",
            },
            "filter": {
                "type": "string",
                "maxLength": 200,
                "description": 'Only test files whose path contains this text, for example "ratelimit"',
            },
        },
        lambda arguments: run_tests(ROOT_DIR, arguments.get("project", "backend"), arguments.get("filter", "")),
    ),
    "list_routes": Tool(
        "List the API routes (method, path, handler and the first line of its docstring) and the middleware every "
        "request goes through, read from the API's router and app. Use this instead of reading routes.py and main.py.",
        {"filter": PATH_FILTER},
        lambda arguments: list_routes(arguments.get("filter", "")),
    ),
    "route_coverage": Tool(
        "Check which API routes the unit tests and the database tests call, and flag routes that reach the database "
        "(their handler calls drew.db) with no database test. It follows test helper functions one level, so confirm "
        "a flagged route by reading its tests.",
        {"filter": PATH_FILTER},
        lambda arguments: route_coverage(BACKEND_DIR, arguments.get("filter", "")),
    ),
    "check_limits": Tool(
        "List every limit on the server and the page (limit constants, settings defaults, limits passed as keyword "
        "arguments, and maxLength values), flag those that disagree between the two, and list those LIMITS.md "
        "doesn't mention. Use this instead of grepping for limits.",
        {},
        lambda arguments: check_limits(ROOT_DIR),
    ),
}


def argument_problem(tool: Tool, arguments: dict[str, Any]) -> str | None:
    """Explains what's wrong with a tool call's arguments, or returns None when they're fine"""
    for name, value in arguments.items():
        schema = tool.arguments.get(name)

        if schema is None:
            return f"Unknown argument {name!r}."

        if not isinstance(value, str):
            return f"{name} must be text."

        if "enum" in schema and value not in schema["enum"]:
            return f"{name} must be one of: {', '.join(schema['enum'])}."

        if len(value) > schema.get("maxLength", len(value)):
            return f"{name} is longer than {schema['maxLength']} characters."

    return None


def call_tool(params: dict[str, Any]) -> dict[str, Any]:
    """Runs a tool and wraps its text, or the problem, as an MCP tool result"""
    tool = TOOLS[params["name"]]
    arguments = params.get("arguments") or {}
    problem = argument_problem(tool, arguments)

    if problem:
        return {"content": [{"type": "text", "text": problem}], "isError": True}

    try:
        text = tool.run(arguments)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)

        return {"content": [{"type": "text", "text": f"The tool failed: {exc}"}], "isError": True}

    return {"content": [{"type": "text", "text": text}]}


def handle(message: dict[str, Any]) -> dict[str, Any] | None:
    """Answers one JSON-RPC message from the client; notifications and replies get no answer"""
    if "method" not in message or "id" not in message:
        return None

    method = message["method"]
    params = message.get("params") or {}
    reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"]}

    if method == "initialize":
        reply["result"] = {
            "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        }
    elif method == "ping":
        reply["result"] = {}
    elif method == "tools/list":
        reply["result"] = {
            "tools": [
                {
                    "name": name,
                    "description": tool.description,
                    "inputSchema": {"type": "object", "properties": tool.arguments, "additionalProperties": False},
                }
                for name, tool in TOOLS.items()
            ]
        }
    elif method == "tools/call" and params.get("name") in TOOLS:
        reply["result"] = call_tool(params)
    elif method == "tools/call":
        reply["error"] = {"code": INVALID_PARAMS, "message": f"Unknown tool {params.get('name')!r}"}
    else:
        reply["error"] = {"code": METHOD_NOT_FOUND, "message": f"Unknown method {method!r}"}

    return reply


def serve(incoming: TextIO, outgoing: TextIO) -> None:
    """Reads one JSON-RPC message per line and writes each answer on its own line"""
    for line in incoming:
        if not line.strip():
            continue

        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            answer = {"jsonrpc": "2.0", "id": None, "error": {"code": PARSE_ERROR, "message": "Not valid JSON"}}
        else:
            answer = handle(message) if isinstance(message, dict) else None

        if answer:
            outgoing.write(json.dumps(answer) + "\n")
            outgoing.flush()


if __name__ == "__main__":
    serve(sys.stdin, sys.stdout)
