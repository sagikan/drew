from fastapi import APIRouter

from devtools.tools.list_routes import Route, api_routes, list_routes, middleware_names


# The docstring is the test's data: only its first line should show
async def documented():
    """Does something

    More detail"""


class TestRoute:
    def test_summarizes_the_handler_with_its_first_docstring_line(self):
        route = Route("GET", "/api/x", documented)

        assert route.summary == "documented: Does something"


class TestApiRoutes:
    def test_lists_each_method_and_path_of_the_api(self):
        routes = api_routes()

        assert [(route.method, route.path) for route in routes] == [
            ("GET", "/api/health"),
            ("POST", "/api/draw"),
            ("POST", "/api/drawings"),
        ]

    def test_lists_another_router_when_given_one(self):
        other = APIRouter(prefix="/api/items")
        other.add_api_route("/{item_id}", documented, methods=["GET", "DELETE"])

        assert [(route.method, route.path) for route in api_routes(other)] == [
            ("DELETE", "/api/items/{item_id}"),
            ("GET", "/api/items/{item_id}"),
        ]


class TestMiddlewareNames:
    def test_names_the_middleware_outermost_first(self):
        assert middleware_names() == ["SecurityHeaders", "CORSMiddleware", "BodyLimit"]


class TestListRoutes:
    def test_lists_the_routes_and_the_middleware(self):
        text = list_routes()

        assert text.splitlines()[0].endswith("outermost first: SecurityHeaders, CORSMiddleware, BodyLimit")
        assert "POST   /api/draw      draw: Draws the prompt on the grid" in text
        assert "POST   /api/drawings  keep: Keeps a drawing the page drew itself" in text

    def test_keeps_only_the_paths_with_the_given_text(self):
        text = list_routes("health")

        assert "/api/health" in text
        assert "/api/draw" not in text

    def test_says_when_nothing_matches(self):
        assert list_routes("nothing") == "No routes found."
