import inspect
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import APIRouter
from fastapi.routing import APIRoute

from drew.config import Settings
from drew.main import create_app
from drew.routes import router


@dataclass(frozen=True)
class Route:
    """One method on one path, with the function that answers it"""

    method: str
    path: str
    endpoint: Callable

    @property
    def summary(self) -> str:
        """The handler's name and the first line of its docstring"""
        doc = inspect.getdoc(self.endpoint) or ""

        return f"{self.endpoint.__name__}: {doc.splitlines()[0]}" if doc else self.endpoint.__name__


def api_routes(source: APIRouter = router) -> list[Route]:
    """Lists every method and path of a router (the API's, by default), in the order they were added"""
    return [
        Route(method, route.path, route.endpoint)
        for route in source.routes
        if isinstance(route, APIRoute)
        for method in sorted(route.methods)
    ]


def middleware_names() -> list[str]:
    """Names the middleware every request goes through, outermost first, from an app built with the default settings"""
    return [entry.cls.__name__ for entry in create_app(Settings()).user_middleware]


def list_routes(path_part: str = "") -> str:
    """Lists the API routes (or those whose path holds the text) and the middleware every request goes through"""
    routes = [route for route in api_routes() if path_part.lower() in route.path.lower()]
    width = max((len(route.path) for route in routes), default=0)
    lines = [f"Every request goes through, outermost first: {', '.join(middleware_names())}"]

    for route in routes:
        lines.append(f"{route.method:<7}{route.path:<{width}}  {route.summary}")

    return "\n".join(lines) if routes else "No routes found."
