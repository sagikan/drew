import ast
import operator
import re
from dataclasses import dataclass
from pathlib import Path

# Names that hold a limit (constants, settings fields and keyword arguments), whatever their case
LIMIT_NAME = re.compile(
    r"max|min|limit|length|size|bytes|timeout|keys|count|height|spacing|speed|concurrency|retry", re.IGNORECASE
)
JS_CONSTANT = re.compile(r"^(?:export )?const ([A-Z][A-Z0-9_]*) = ([^;]+);")
JS_MAX_LENGTH = re.compile(r"maxLength=\{(\w+)\}")
JS_SKIPPED_DIRS = {"__tests__", "node_modules", "dist"}
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
}


@dataclass(frozen=True)
class Limit:
    """A limit found in the code: where it is, what it's called, what it refers to and its value"""

    file: str
    line: int
    name: str
    value: float
    refers_to: str = ""

    def __str__(self) -> str:
        """Formats the limit as one line of the report"""
        target = f" ({self.refers_to})" if self.refers_to else ""

        return f"  {self.file}:{self.line} {self.name}{target} = {number(self.value)}"


def number(value: float) -> str:
    """Writes a value in full: whole numbers without a decimal point, never in scientific notation"""
    return str(int(value)) if float(value).is_integer() else str(value)


def evaluate(node: ast.expr, known: dict[str, float]) -> float | None:
    """Works out a number from literals, arithmetic and known constants, or None when it can't"""
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return node.value

    if isinstance(node, ast.Name):
        return known.get(node.id)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = evaluate(node.operand, known)

        return None if value is None else -value

    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = evaluate(node.left, known), evaluate(node.right, known)

        return None if left is None or right is None else OPERATORS[type(node.op)](left, right)

    return None


def scan_python(source: str, file: str) -> list[Limit]:
    """Finds the limits in a Python module: constants, settings defaults, and limits passed as keyword arguments"""
    tree = ast.parse(source)
    known: dict[str, float] = {}
    found = []

    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            value = evaluate(node.value, known)

            if value is not None and name.isupper():
                known[name] = value

                if LIMIT_NAME.search(name):
                    found.append(Limit(file, node.lineno, name, value))

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for field in node.body:
                if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name) and field.value:
                    value = evaluate(field.value, known)

                    if value is not None and LIMIT_NAME.search(field.target.id):
                        found.append(Limit(file, field.lineno, f"{node.name}.{field.target.id}", value))

        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                value = evaluate(keyword.value, known) if keyword.arg else None

                if value is not None and LIMIT_NAME.search(keyword.arg):
                    refers_to = keyword.value.id if isinstance(keyword.value, ast.Name) else ""
                    found.append(Limit(file, keyword.lineno, keyword.arg, value, refers_to))

    return found


def scan_javascript(sources: dict[str, str]) -> list[Limit]:
    """Finds the limit constants and the textareas' and inputs' maxLength across the page's modules"""
    known: dict[str, float] = {}
    constants = []
    max_lengths = []

    for file, source in sources.items():
        for number, line in enumerate(source.splitlines(), start=1):
            constant = JS_CONSTANT.match(line)

            if constant:
                constants.append((file, number, constant[1], constant[2]))

            max_lengths += [(file, number, match[1]) for match in JS_MAX_LENGTH.finditer(line)]

    found = []
    pending = constants

    # A constant may use one imported from a module read later, so read them again until nothing new resolves
    while pending:
        unresolved = []

        for file, number, name, expression in pending:
            value = evaluate_javascript(expression, known)

            if value is None:
                unresolved.append((file, number, name, expression))
            else:
                known[name] = value

                if LIMIT_NAME.search(name):
                    found.append(Limit(file, number, name, value))

        if len(unresolved) == len(pending):
            break

        pending = unresolved

    for file, number, reference in max_lengths:
        value = float(reference) if reference.isdigit() else known.get(reference)

        if value is not None:
            found.append(Limit(file, number, "maxLength", value, "" if reference.isdigit() else reference))

    return sorted(found, key=lambda limit: (limit.file, limit.line))


def evaluate_javascript(expression: str, known: dict[str, float]) -> float | None:
    """Works out a JS constant's value; an arithmetic expression of numbers and names reads the same in Python"""
    try:
        return evaluate(ast.parse(expression, mode="eval").body, known)
    except SyntaxError:
        return None


def javascript_sources(src: Path) -> dict[str, str]:
    """Reads the page's modules, skipping tests"""
    return {
        path.relative_to(src).as_posix(): path.read_text()
        for path in sorted(src.rglob("*.js*"))
        if path.suffix in (".js", ".jsx") and not JS_SKIPPED_DIRS & set(path.relative_to(src).parts)
    }


def compare(server: list[Limit], page: list[Limit]) -> list[str]:
    """Flags constants that differ between the page and the server, and fields that accept more than the server"""
    server_values = {limit.name: limit for limit in server if limit.name.isupper()}
    server_values |= {limit.refers_to: limit for limit in server if limit.refers_to}
    problems = []

    for limit in page:
        key = limit.refers_to or limit.name
        match = server_values.get(key)

        if limit.name == "maxLength" and match is None:
            problems.append(f"  {limit.file}:{limit.line} maxLength has no server limit called {key or 'the same'}")
        elif limit.name == "maxLength" and limit.value > match.value:
            where = f"{limit.file}:{limit.line}"
            problems.append(f"  {where} maxLength {number(limit.value)} is above the server's {number(match.value)}")
        elif limit.name != "maxLength" and match and match.value != limit.value:
            problems.append(
                f"  {limit.name} is {number(limit.value)} on the page and {number(match.value)} on the server"
            )

    return problems


def unrecorded(limits: list[Limit], notes: str) -> list[str]:
    """Lists the limits whose names LIMITS.md doesn't mention"""
    missing = []

    for limit in limits:
        names = {limit.name, limit.name.split(".")[-1], limit.name.split(".")[-1].upper(), limit.refers_to} - {""}

        if limit.name != "maxLength" and not any(name in notes for name in names):
            missing.append(str(limit))

    return missing


def check_limits(root: Path) -> str:
    """Lists every limit on the server and the page, flags limits that disagree, and those LIMITS.md doesn't mention"""
    backend = root / "backend"
    server = [
        limit
        for path in sorted((backend / "drew").rglob("*.py"))
        for limit in scan_python(path.read_text(), path.relative_to(backend).as_posix())
    ]
    page = scan_javascript(javascript_sources(root / "frontend" / "src"))
    notes_file = root / "LIMITS.md"
    notes = notes_file.read_text() if notes_file.is_file() else ""
    missing = unrecorded(server + page, notes) if notes else ["  LIMITS.md is missing"]
    problems = compare(server, page)

    return "\n".join(
        [
            "Server limits:",
            *map(str, server),
            "Page limits:",
            *map(str, page),
            "Limits that disagree between the page and the server:",
            *(problems or ["  none"]),
            "Not mentioned in LIMITS.md (check the row, or add one):",
            *(missing or ["  none"]),
        ]
    )
