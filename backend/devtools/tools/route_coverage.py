import ast
import inspect
import re
from pathlib import Path

from drew import db

from .list_routes import api_routes

CLIENT_METHODS = {"get", "post", "put", "patch", "delete", "options"}
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
DB_MARKER = "pytest.mark.db"
PARAMETER_PATTERN = re.compile(r"^(\{.*\}|\d+|:)$")
# Functions in drew.db: a handler that calls one of them reaches the database
DB_FUNCTIONS = {
    name for name, value in vars(db).items() if inspect.isfunction(value) and value.__module__ == db.__name__
}


def normalize_path(path: str) -> str:
    """Writes a route or test path with every parameter as ":", so the two can be compared"""
    segments = path.split("?")[0].rstrip("/").split("/")

    return "/".join(":" if PARAMETER_PATTERN.match(segment) else segment for segment in segments)


def path_text(node: ast.expr) -> str | None:
    """Reads the path a test passes to the client, with an f-string's fields as parameters"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value

    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else ":" for part in node.values)

    return None


def routes_called(node: ast.AST) -> set[str]:
    """Lists the "METHOD path" keys of the API calls in a piece of test code"""
    found = set()

    for call in ast.walk(node):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.args):
            continue

        path = path_text(call.args[0])

        if call.func.attr in CLIENT_METHODS and path and path.startswith("/api"):
            found.add(f"{call.func.attr.upper()} {normalize_path(path)}")

    return found


def marked_db(decorators: list[ast.expr]) -> bool:
    """Checks whether a list of decorators includes the database test marker"""
    return any(ast.unparse(decorator) == DB_MARKER for decorator in decorators)


def module_marked_db(tree: ast.Module) -> bool:
    """Checks whether a test module marks all its tests with pytestmark"""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(ast.unparse(target) == "pytestmark" for target in node.targets):
            return DB_MARKER in ast.unparse(node.value)

    return False


def parse_test_calls(source: str) -> tuple[set[str], set[str]]:
    """Finds the routes a test module calls from unit tests and from database tests, following its helper functions"""
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, FUNCTION_NODES)]
    helpers = {node.name: routes_called(node) for node in functions if not node.name.startswith("test_")}
    tests = [(node, []) for node in functions if node.name.startswith("test_")]
    tests += [
        (method, node.decorator_list)
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for method in node.body
        if isinstance(method, FUNCTION_NODES) and method.name.startswith("test_")
    ]
    whole_module = module_marked_db(tree)
    unit: set[str] = set()
    database: set[str] = set()

    for test, class_decorators in tests:
        used = {name.id for name in ast.walk(test) if isinstance(name, ast.Name)}
        called = routes_called(test).union(*(helpers[name] for name in used & helpers.keys()))
        is_db = whole_module or marked_db(test.decorator_list) or marked_db(class_decorators)
        (database if is_db else unit).update(called)

    return unit, database


def route_coverage(backend: Path, path_part: str = "") -> str:
    """Lists the tests that call each route, and flags routes that reach the database with no database test"""
    unit: set[str] = set()
    database: set[str] = set()

    for test_file in sorted((backend / "tests").rglob("test_*.py")):
        file_unit, file_database = parse_test_calls(test_file.read_text())
        unit |= file_unit
        database |= file_database

    routes = [route for route in api_routes() if path_part.lower() in route.path.lower()]
    width = max((len(route.path) for route in routes), default=0)
    lines = []
    untested = []
    no_db_test = []

    for route in routes:
        key = f"{route.method} {normalize_path(route.path)}"
        reaches_db = bool(DB_FUNCTIONS & set(route.endpoint.__code__.co_names))
        kinds = [kind for kind, keys in (("unit", unit), ("database", database)) if key in keys]
        label = f"{route.method:<7}{route.path}"
        lines.append(f"{route.method:<7}{route.path:<{width}}  {', '.join(kinds) or 'no tests'}")

        if not kinds:
            untested.append(label)
        elif reaches_db and key not in database:
            no_db_test.append(label)

    return "\n".join(
        [
            *lines,
            "No test calls them:",
            *([f"  {label}" for label in untested] or ["  none"]),
            "They reach the database (they call drew.db), but no database test calls them:",
            *([f"  {label}" for label in no_db_test] or ["  none"]),
        ]
    )
