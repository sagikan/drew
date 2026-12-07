import pytest

from drew.config import DEV_ORIGINS, Settings

ENV_NAMES = (
    "APP_ENV",
    "FRONTEND_ORIGIN",
    "TRUST_PROXY",
    "DATABASE_URL",
    "DREW_MODEL",
    "DRAW_LIMIT_PER_MINUTE",
    "DRAW_CONCURRENCY",
)


@pytest.fixture
def clean_env(monkeypatch):
    """Clears every variable the settings read"""
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)

    return monkeypatch


class TestSettingsFromEnv:
    def test_reads_production_settings(self, clean_env):
        clean_env.setenv("APP_ENV", "production")
        clean_env.setenv("FRONTEND_ORIGIN", "https://a.example/, https://b.example")
        clean_env.setenv("DRAW_LIMIT_PER_MINUTE", "5")
        clean_env.setenv("DRAW_CONCURRENCY", "1")
        settings = Settings.from_env()

        assert settings.production
        assert settings.frontend_origins == ("https://a.example", "https://b.example")
        assert settings.trust_proxy == 1
        assert settings.draw_limit_per_minute == 5
        assert settings.draw_concurrency == 1

    def test_falls_back_to_development_defaults(self, clean_env):
        settings = Settings.from_env()

        assert not settings.production
        assert settings.frontend_origins == DEV_ORIGINS
        assert settings.trust_proxy == 0
        assert settings.database_url == ""
        assert settings.model == "placeholder"
        assert settings.draw_concurrency == 2


class TestSettingsCheck:
    @pytest.mark.parametrize(
        "settings, problem",
        [
            (Settings(production=True, frontend_origins=()), "FRONTEND_ORIGIN"),
            (Settings(production=True, frontend_origins=("http://example.com",)), "FRONTEND_ORIGIN"),
            (Settings(trust_proxy=-1), "TRUST_PROXY"),
            (Settings(draw_limit_per_minute=0), "DRAW_LIMIT_PER_MINUTE"),
            (Settings(draw_concurrency=0), "DRAW_CONCURRENCY"),
        ],
    )
    def test_refuses_unsafe_settings(self, settings, problem):
        with pytest.raises(RuntimeError, match=problem):
            settings.check()

    def test_accepts_the_defaults(self):
        settings = Settings()

        assert settings.check() is None
