import psycopg
import pytest
from pydantic import ValidationError

from drew.drawer import GRID_SIZE, ModelSlots, Weights
from drew.drawer.weights import version_of
from drew.routes import MAX_MODEL_LABEL_LENGTH, MAX_PROMPT_LENGTH, DrawRequest, KeepRequest

PROMPT = {"prompt": "a cat"}
# A drawing the page made with its own model
DRAWN = {"size": GRID_SIZE, "strokes": [[[1, 2], [3, 4]], [[5, 5]]], "model": "drew@model-v1"}
KEPT = {"prompt": "a cat", "drawing": DRAWN}
WEIGHTS = (Weights("tiny.bin", "https://example.com/tiny.bin", "0" * 64),)


class OffTheGrid:
    """A model that draws past the grid's edge"""

    name = "off-the-grid"
    weights = ()

    def draw(self, prompt, size):
        """Draws one dot just off the right edge"""
        return [[(size, 0)]]


class Trained:
    """A model with weights, standing in for a trained one"""

    name = "trained"
    weights = WEIGHTS

    def draw(self, prompt, size):
        """Draws one dot in the corner"""
        return [[(0, 0)]]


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


class TestKeepRequest:
    def test_takes_the_prompt_trimmed_with_its_drawing(self):
        request = KeepRequest(prompt=" a cat ", drawing=DRAWN)

        assert request.prompt == "a cat"
        assert request.drawing.strokes == [[(1, 2), (3, 4)], [(5, 5)]]

    @pytest.mark.parametrize(
        "drawing",
        [
            DRAWN | {"size": 16},
            DRAWN | {"strokes": [[[GRID_SIZE, 0]]]},
            DRAWN | {"strokes": [[]]},
            DRAWN | {"model": "drew"},
            DRAWN | {"model": "Drew@1"},
            DRAWN | {"model": "drew@version with spaces"},
            DRAWN | {"model": "drew@" + "1" * MAX_MODEL_LABEL_LENGTH},
        ],
    )
    def test_refuses_a_drawing_off_the_grid_or_without_its_models_version(self, drawing):
        with pytest.raises(ValidationError):
            KeepRequest(prompt="a cat", drawing=drawing)

    @pytest.mark.parametrize("body", [{"prompt": "  ", "drawing": DRAWN}, KEPT | {"admin": True}, PROMPT])
    def test_refuses_a_blank_prompt_a_padded_request_or_no_drawing(self, body):
        with pytest.raises(ValidationError):
            KeepRequest(**body)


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

    def test_names_the_weights_a_drawing_came_from(self, client):
        client.app.state.drawer = Trained()
        response = client.post("/api/draw", json=PROMPT)

        assert response.json()["model"] == f"trained@{version_of(WEIGHTS)}"

    def test_reports_a_model_that_breaks_the_grid(self, client):
        client.app.state.drawer = OffTheGrid()
        response = client.post("/api/draw", json=PROMPT)

        assert response.status_code == 500
        assert response.json() == {"error": "Drew couldn't draw that."}
        assert client.app.state.slots.running == 0

    def test_turns_away_a_drawing_while_every_slot_is_in_use(self, client):
        client.app.state.slots = ModelSlots(1)
        client.app.state.slots.take()
        busy = client.post("/api/draw", json=PROMPT)
        client.app.state.slots.release()
        free = client.post("/api/draw", json=PROMPT)

        assert busy.status_code == 503
        assert busy.headers["Retry-After"] == "1"
        assert busy.json() == {"error": "Drew needs a moment. Try again shortly."}
        assert free.status_code == 200
        assert client.app.state.slots.running == 0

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


class TestKeep:
    def test_answers_with_no_content(self, client):
        response = client.post("/api/drawings", json=KEPT)

        assert response.status_code == 204
        assert response.content == b""

    def test_refuses_a_drawing_off_the_grid(self, client):
        response = client.post("/api/drawings", json=KEPT | {"drawing": DRAWN | {"strokes": [[[-1, 0]]]}})

        assert response.status_code == 400
        assert response.json() == {"error": "That request isn't valid."}

    def test_counts_toward_the_callers_limit(self, make_client):
        client = make_client(draw_limit_per_minute=2)
        drawn = client.post("/api/draw", json=PROMPT)
        kept = client.post("/api/drawings", json=KEPT)
        limited = client.post("/api/drawings", json=KEPT)

        assert [drawn.status_code, kept.status_code] == [200, 204]
        assert limited.status_code == 429
        assert limited.json() == {"error": "Drew needs a moment. Try again shortly."}

    def test_keeps_nothing_without_a_database(self, client, monkeypatch):
        saved = []
        monkeypatch.setattr("drew.routes.save_drawing", lambda *args: saved.append(args))
        client.post("/api/drawings", json=KEPT)

        assert saved == []

    @pytest.mark.db
    def test_keeps_the_prompt_with_the_pages_drawing(self, make_client, database):
        client = make_client(database_url=database)
        response = client.post("/api/drawings", json=KEPT | {"prompt": "  a cat "})

        with psycopg.connect(database) as conn:
            rows = conn.execute("SELECT prompt, model, grid_size, strokes FROM drawings").fetchall()

        assert response.status_code == 204
        assert rows == [("a cat", DRAWN["model"], GRID_SIZE, DRAWN["strokes"])]
