import logging

import pytest
from fastapi.testclient import TestClient

from drew.config import Settings
from drew.main import create_app, setup_logging
from drew.routes import MAX_PROMPT_LENGTH

ORIGIN = "http://localhost:5173"
PROMPT = {"prompt": "a cat"}


def explode():
    """Fails the way an unexpected bug would"""
    raise ValueError("a detail the caller must not see")


class TestCreateApp:
    def test_allows_cross_origin_calls_from_the_site_only(self, client):
        allowed = client.post("/api/draw", json=PROMPT, headers={"Origin": ORIGIN})
        other = client.post("/api/draw", json=PROMPT, headers={"Origin": "https://evil.example"})
        preflight = client.options(
            "/api/draw",
            headers={
                "Origin": ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

        assert allowed.headers["Access-Control-Allow-Origin"] == ORIGIN
        assert "Access-Control-Allow-Origin" not in other.headers
        assert preflight.status_code == 200

    def test_loads_the_configured_model_at_startup(self, make_client):
        client = make_client(model="placeholder")

        assert client.app.state.drawer.name == "placeholder"

    def test_refuses_an_unknown_model_at_startup(self):
        app = create_app(Settings(model="nope"))

        with pytest.raises(RuntimeError, match="Unknown DREW_MODEL"), TestClient(app):
            pass

    def test_refuses_unsafe_settings(self):
        with pytest.raises(RuntimeError, match="FRONTEND_ORIGIN"):
            create_app(Settings(production=True, frontend_origins=("http://example.com",)))

    def test_hides_the_api_docs(self, client):
        responses = [client.get(path) for path in ("/docs", "/redoc", "/openapi.json")]

        assert [response.status_code for response in responses] == [404, 404, 404]


class TestHttpError:
    def test_words_the_framework_errors_as_sentences(self, client):
        missing = client.get("/api/nothing")
        wrong_method = client.get("/api/draw")

        assert missing.status_code == 404
        assert missing.json() == {"error": "Not found."}
        assert wrong_method.status_code == 405
        assert wrong_method.json() == {"error": "Method not allowed."}


class TestValidationError:
    @pytest.mark.parametrize("body", [{"prompt": ""}, {"prompt": "  \n "}, {}, {"prompt": 7}])
    def test_asks_for_a_prompt(self, client, body):
        response = client.post("/api/draw", json=body)

        assert response.status_code == 400
        assert response.json() == {"error": "Tell Drew what to draw."}

    def test_names_the_length_limit(self, client):
        response = client.post("/api/draw", json={"prompt": "x" * (MAX_PROMPT_LENGTH + 1)})

        assert response.status_code == 400
        assert response.json() == {"error": f"Keep it under {MAX_PROMPT_LENGTH} characters."}

    @pytest.mark.parametrize("content", [b"{", b'{"prompt": "a cat", "admin": true}', b'"a cat"'])
    def test_refuses_other_bad_bodies_plainly(self, client, content):
        response = client.post("/api/draw", content=content, headers={"Content-Type": "application/json"})

        assert response.status_code == 400
        assert response.json() == {"error": "That request isn't valid."}


class TestServerError:
    def test_hides_the_details(self):
        app = create_app(Settings())
        app.add_api_route("/api/explode", explode)

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/api/explode")

        assert response.status_code == 500
        assert response.json() == {"error": "Something went wrong."}


class TestSetupLogging:
    def test_adds_one_handler_however_often_it_runs(self):
        setup_logging()
        setup_logging()
        own = [handler for handler in logging.getLogger("drew").handlers if type(handler) is logging.StreamHandler]

        assert len(own) == 1
