import logging

import certifi
import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.types.json import Jsonb

from .config import Settings
from .drawer import Drawing

log = logging.getLogger("drew")

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local(url: str) -> bool:
    """Checks whether the connection string points at this machine or a Unix socket"""
    try:
        host = conninfo_to_dict(url).get("host") or ""
    except psycopg.ProgrammingError:
        return False

    return not host or host.startswith("/") or host in LOCAL_HOSTS


def ssl_params(url: str, verify: bool) -> dict[str, str]:
    """Builds the SSL settings: a remote database must prove who it is against certifi's CA bundle"""
    # These override any sslmode in the URL: Neon's own URLs only ask for require
    if is_local(url):
        return {}

    if not verify:
        log.warning("DATABASE_SSL_VERIFY=false: the database certificate is not checked.")

        return {"sslmode": "require"}

    return {"sslmode": "verify-full", "sslrootcert": certifi.where()}


async def connect(settings: Settings) -> psycopg.AsyncConnection:
    """Opens a connection. There's no pool on purpose: an idle connection would keep Neon from scaling to zero"""
    return await psycopg.AsyncConnection.connect(
        settings.database_url,
        connect_timeout=10,
        **ssl_params(settings.database_url, settings.database_ssl_verify),
    )


async def save_drawing(settings: Settings, prompt: str, drawing: Drawing) -> None:
    """Keeps a prompt with its drawing. Runs after the response is sent, so a failure only loses the row"""
    try:
        async with await connect(settings) as conn:
            await conn.execute(
                "INSERT INTO drawings (prompt, model, grid_size, strokes) VALUES (%s, %s, %s, %s)",
                (prompt, drawing.model, drawing.size, Jsonb(drawing.strokes)),
            )
    except Exception:
        log.exception("Could not save a drawing")
