import psycopg
import pytest
from pydantic import ValidationError

from drew.drawer import GRID_SIZE
from drew.routes import MAX_PROMPT_LENGTH, DrawRequest

PROMPT = {"prompt": "a cat"}


class OffTheGrid:
    """A model that draws past the grid's edge"""

    name = "off-the-grid"

    def draw(self, prompt, size):
        """Draws one dot just off the right edge"""
        return [[(size, 0)]]


class TestDrawRequest:
    def test_trims_the_prompt(self):
        request = DrawRequest(prompt="  a cat \n")

        assert request.prompt == "a cat"

    @pytest.mark.parametrize(
        "body",
        [
            {"prompt": ""},
            {"prompt": "  \n "},
            {"prompt": "x" * (MAX_PROMPT_LENGTH + 1)},
            {"prompt": "a cat", "admin": True},
        ],
    )
    def test_refuses_a_blank_long_or_padded_request(self, body):
        with pytest.raises(ValidationError):
            DrawRequest(**body)


class TestHealth:
    def test_reports_the_api_is_up(self, client):
        response = client.get("/api/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestDraw:
    def test_returns_strokes_on_the_grid(self, client):
        response = client.post("/api/draw", json=PROMPT)
        data = response.json()
        points = [point for stroke in data["strokes"] for point in stroke]

        assert response.status_code == 200
        assert data["size"] == GRID_SIZE
        assert data["model"] == "placeholder"
        assert points
        assert all(0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE for x, y in points)

    def test_draws_a_prompt_the_same_way_every_time(self, client):
        first = client.post("/api/draw", json=PROMPT).json()
        again = client.post("/api/draw", json={"prompt": "  A   CAT "}).json()

        assert first == again

    def test_limits_each_caller(self, make_client):
        client = make_client(draw_limit_per_minute=2, trust_proxy=1)
        first_caller = {"X-Forwarded-For": "203.0.113.1"}
        allowed = [client.post("/api/draw", json=PROMPT, headers=first_caller) for _ in range(2)]
        limited = client.post("/api/draw", json=PROMPT, headers=first_caller)
        other = client.post("/api/draw", json=PROMPT, headers={"X-Forwarded-For": "203.0.113.2"})

        assert [response.status_code for response in allowed] == [200, 200]
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) >= 1
        assert limited.json() == {"error": "Drew needs a moment. Try again shortly."}
        assert other.status_code == 200

    def test_reports_a_model_that_breaks_the_grid(self, client):
        client.app.state.drawer = OffTheGrid()
        response = client.post("/api/draw", json=PROMPT)

        assert response.status_code == 500
        assert response.json() == {"error": "Drew couldn't draw that."}

    def test_keeps_nothing_without_a_database(self, client, monkeypatch):
        saved = []
        monkeypatch.setattr("drew.routes.save_drawing", lambda *args: saved.append(args))
        client.post("/api/draw", json=PROMPT)

        assert saved == []

    @pytest.mark.db
    def test_keeps_the_prompt_with_its_drawing(self, make_client, database):
        client = make_client(database_url=database)
        drawing = client.post("/api/draw", json={"prompt": "  a cat "}).json()

        with psycopg.connect(database) as conn:
            rows = conn.execute("SELECT prompt, model, grid_size, strokes FROM drawings").fetchall()

        assert rows == [("a cat", drawing["model"], drawing["size"], drawing["strokes"])]
