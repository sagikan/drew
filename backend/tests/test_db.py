import logging
from pathlib import Path

import psycopg
import pytest

from drew.config import Settings
from drew.db import connect, is_local, save_drawing, ssl_params
from drew.drawer import Drawing
from tests.db import SCHEMA

LOCAL_URL = "postgresql://u:p@localhost/drew"
NEON_URL = "postgresql://u:p@ep-quiet-sky-123.eu-central-1.aws.neon.tech/neondb?sslmode=require"
DRAWING = Drawing(size=32, strokes=[[(0, 0), (3, 4)]], model="test")
COLUMNS = "SELECT table_name, column_name, data_type FROM information_schema.columns WHERE table_schema = 'public'"


class TestIsLocal:
    @pytest.mark.parametrize(
        "url", [LOCAL_URL, "postgresql://u@127.0.0.1:5432/drew", "postgresql://u@[::1]/drew", "postgresql:///drew"]
    )
    def test_finds_databases_on_this_machine(self, url):
        assert is_local(url)

    @pytest.mark.parametrize("url", [NEON_URL, "postgresql://u@localhost/drew?host=db.example.com"])
    def test_finds_remote_databases(self, url):
        assert not is_local(url)


class TestSslParams:
    def test_skips_ssl_for_a_local_database(self):
        assert ssl_params(LOCAL_URL, verify=True) == {}

    def test_verifies_a_remote_certificate(self):
        params = ssl_params(NEON_URL, verify=True)

        assert params["sslmode"] == "verify-full"
        assert Path(params["sslrootcert"]).is_file()

    def test_only_requires_ssl_when_told_not_to_verify(self):
        assert ssl_params(NEON_URL, verify=False) == {"sslmode": "require"}


class TestConnect:
    @pytest.mark.anyio
    async def test_checks_a_remote_certificate_and_gives_up_after_a_while(self, monkeypatch):
        calls = []

        async def record(*args, **kwargs):
            """Stands in for psycopg's connect and records how it was called"""
            calls.append((args, kwargs))

        monkeypatch.setattr(psycopg.AsyncConnection, "connect", record)
        await connect(Settings(database_url=NEON_URL))

        assert calls == [((NEON_URL,), {"connect_timeout": 10, **ssl_params(NEON_URL, verify=True)})]


class TestSaveDrawing:
    @pytest.mark.anyio
    async def test_logs_instead_of_raising_when_the_database_fails(self, caplog, monkeypatch):
        monkeypatch.setattr(logging.getLogger("drew"), "propagate", True)
        await save_drawing(Settings(database_url=NEON_URL), "a line", DRAWING)

        assert "Could not save a drawing" in caplog.text

    @pytest.mark.db
    @pytest.mark.anyio
    async def test_keeps_the_prompt_with_its_drawing(self, database):
        await save_drawing(Settings(database_url=database), "a line", DRAWING)

        async with await psycopg.AsyncConnection.connect(database) as conn:
            cursor = await conn.execute("SELECT prompt, model, grid_size, strokes FROM drawings")
            rows = await cursor.fetchall()

        assert rows == [("a line", "test", 32, [[[0, 0], [3, 4]]])]


class TestSchema:
    @pytest.mark.db
    def test_applies_again_without_changes(self, database):
        with psycopg.connect(database, autocommit=True) as conn:
            before = conn.execute(COLUMNS).fetchall()
            conn.execute(SCHEMA.read_text())
            after = conn.execute(COLUMNS).fetchall()

        assert sorted(after) == sorted(before)
        assert ("drawings", "strokes", "jsonb") in after
