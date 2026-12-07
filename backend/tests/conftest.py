import ipaddress
import os
import socket

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from drew.config import Settings
from drew.main import create_app
from tests.db import SCHEMA
from tests.db.guard import check_test_database_url

REAL_CONNECT = socket.socket.connect
REAL_CONNECT_EX = socket.socket.connect_ex


def is_loopback(address) -> bool:
    """Checks whether a socket address is on this machine (a Unix socket always is)"""
    if not isinstance(address, tuple):
        return True

    try:
        return address[0] == "localhost" or ipaddress.ip_address(address[0]).is_loopback
    except ValueError:
        return False


def local_only(connect):
    """Wraps a socket connect method so it refuses any address off this machine"""

    def guarded(sock, address):
        """Connects only to this machine"""
        if not is_loopback(address):
            raise RuntimeError(f"Tests never reach the network (tried {address[0]}): mock the call.")

        return connect(sock, address)

    return guarded


def refuse_database(*args, **kwargs):
    """Stands in for psycopg's connect in unit tests"""
    raise RuntimeError("Unit tests never touch a database: mock the call, or make it a database test (pytest.mark.db).")


@pytest.fixture(autouse=True)
def no_outside_calls(request, monkeypatch):
    """Fails a test that reaches the network, or a database unless it's a database test"""
    monkeypatch.setattr(socket.socket, "connect", local_only(REAL_CONNECT))
    monkeypatch.setattr(socket.socket, "connect_ex", local_only(REAL_CONNECT_EX))

    if not request.node.get_closest_marker("db"):
        monkeypatch.setattr(psycopg.Connection, "connect", refuse_database)
        monkeypatch.setattr(psycopg.AsyncConnection, "connect", refuse_database)


@pytest.fixture
def make_client():
    """Builds started test clients for the given settings; the database is off unless a test sets one"""
    clients = []

    def make(**overrides) -> TestClient:
        """Starts a client for an app built with these settings"""
        client = TestClient(create_app(Settings(**overrides)))
        client.__enter__()
        clients.append(client)

        return client

    yield make

    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client) -> TestClient:
    """A started test client with the default (development) settings"""
    return make_client()


@pytest.fixture(scope="session")
def test_database_url() -> str:
    """Checks TEST_DATABASE_URL with the guard, then rebuilds its schema from schema.sql, once per run"""
    url = check_test_database_url(os.environ.get("TEST_DATABASE_URL", ""))

    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
        conn.execute(SCHEMA.read_text())

    return url


@pytest.fixture
def database(test_database_url) -> str:
    """Empties every table before a database test, and returns the database's URL"""
    with psycopg.connect(test_database_url, autocommit=True) as conn:
        tables = [row[0] for row in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")]

        if tables:
            conn.execute(
                sql.SQL("TRUNCATE {} RESTART IDENTITY CASCADE").format(sql.SQL(", ").join(map(sql.Identifier, tables)))
            )

    return test_database_url
