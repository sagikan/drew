import pytest

ORIGIN = "http://localhost:5173"
JSON = {"Content-Type": "application/json"}


class TestSecurityHeaders:
    @pytest.mark.parametrize("path", ["/api/health", "/api/nothing"])
    def test_adds_restrictive_headers_to_every_response(self, client, path):
        response = client.get(path)

        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["Content-Security-Policy"] == "default-src 'none'; frame-ancestors 'none'"
        assert response.headers["Referrer-Policy"] == "no-referrer"
        assert response.headers["Cache-Control"] == "no-store"

    def test_adds_hsts_only_in_production(self, client, make_client):
        production = make_client(production=True, frontend_origins=("https://example.com",)).get("/api/health")
        development = client.get("/api/health")

        assert production.headers["Strict-Transport-Security"].startswith("max-age=")
        assert "Strict-Transport-Security" not in development.headers


class TestBodyLimit:
    def test_refuses_a_large_body_by_its_declared_length(self, client):
        response = client.post("/api/draw", content=b"x" * 9000, headers={**JSON, "Origin": ORIGIN})

        assert response.status_code == 413
        assert response.json() == {"error": "That request is too large."}
        assert response.headers["Access-Control-Allow-Origin"] == ORIGIN

    def test_refuses_a_large_body_sent_in_chunks(self, client):
        response = client.post("/api/draw", content=(b"x" * 1000 for _ in range(9)), headers=JSON)

        assert response.status_code == 413
        assert response.json() == {"error": "That request is too large."}

    def test_lets_a_body_within_the_limit_through(self, client):
        response = client.post("/api/draw", json={"prompt": "é" * 500})

        assert response.status_code == 200
