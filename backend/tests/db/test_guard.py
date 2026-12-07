import pytest

from tests.db.guard import UnsafeTestDatabase, check_test_database_url

SAFE_URL = "postgresql://postgres:postgres@localhost:5432/drew_test"


class TestCheckTestDatabaseUrl:
    @pytest.mark.parametrize(
        "url",
        [
            SAFE_URL,
            "postgresql://u@127.0.0.1/drew_test",
            "postgresql://u@[::1]:5432/other_test",
            "host=localhost dbname=drew_test user=u",
        ],
    )
    def test_accepts_a_local_database_ending_in_test(self, url):
        assert check_test_database_url(url, env={}) == url

    @pytest.mark.parametrize(
        "url, problem",
        [
            ("", "Set TEST_DATABASE_URL"),
            ("not a url", "valid connection string"),
            ("postgresql://u:p@ep-quiet-sky-123.eu-central-1.aws.neon.tech/neondb_test", "this machine"),
            ("postgresql:///drew_test", "this machine"),
            ("postgresql://u@localhost/drew_test?host=db.example.com", "this machine"),
            ("postgresql://u@localhost,db.example.com/drew_test", "this machine"),
            ("postgresql://u@localhost/drew", "ending in _test"),
            ("postgresql://u@localhost/drew_test?dbname=neondb", "ending in _test"),
            ("postgresql://u@localhost/drew_test?hostaddr=203.0.113.5", "hostaddr"),
            ("postgresql://u@localhost/drew_test?service=prod", "service"),
        ],
    )
    def test_refuses_anything_else(self, url, problem):
        with pytest.raises(UnsafeTestDatabase, match=problem):
            check_test_database_url(url, env={})

    @pytest.mark.parametrize("name", ["PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE"])
    def test_refuses_environment_variables_that_redirect(self, name):
        with pytest.raises(UnsafeTestDatabase, match=name):
            check_test_database_url(SAFE_URL, env={name: "prod"})
