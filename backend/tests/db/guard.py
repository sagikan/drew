import os
from collections.abc import Mapping

import psycopg
from psycopg.conninfo import conninfo_to_dict

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
# Settings that make libpq connect somewhere other than the host the URL names
REDIRECTING_PARAMS = {"hostaddr", "service", "servicefile"}
REDIRECTING_ENV = ("PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE")


class UnsafeTestDatabase(Exception):
    """Raised when TEST_DATABASE_URL could reach anything but a throwaway database on this machine"""


def check_test_database_url(url: str, env: Mapping[str, str] = os.environ) -> str:
    """Returns the URL when it names a local database ending in _test that nothing can redirect, or else raises"""
    if not url:
        raise UnsafeTestDatabase("Set TEST_DATABASE_URL to a local database whose name ends in _test.")

    try:
        params = conninfo_to_dict(url)
    except psycopg.ProgrammingError as exc:
        raise UnsafeTestDatabase("TEST_DATABASE_URL isn't a valid connection string.") from exc

    hosts = str(params.get("host") or "").split(",")
    redirecting = sorted(REDIRECTING_PARAMS & params.keys()) + [name for name in REDIRECTING_ENV if env.get(name)]

    if not all(host in LOCAL_HOSTS for host in hosts):
        raise UnsafeTestDatabase("TEST_DATABASE_URL must point at this machine (localhost).")

    if not str(params.get("dbname") or "").endswith("_test"):
        raise UnsafeTestDatabase("TEST_DATABASE_URL must name a database ending in _test.")

    if redirecting:
        raise UnsafeTestDatabase(f"Remove {', '.join(redirecting)}: it can redirect the test database connection.")

    return url
