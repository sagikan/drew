import os
from dataclasses import dataclass

DEV_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")


@dataclass(frozen=True)
class Settings:
    """Everything the API reads from its environment"""

    production: bool = False
    frontend_origins: tuple[str, ...] = DEV_ORIGINS
    database_url: str = ""
    database_ssl_verify: bool = True
    trust_proxy: int = 0
    model: str = "placeholder"
    draw_limit_per_minute: int = 20
    draw_concurrency: int = 2

    @classmethod
    def from_env(cls) -> Settings:
        """Reads the settings from environment variables"""
        production = os.environ.get("APP_ENV") == "production"
        origins = tuple(
            origin.strip().rstrip("/") for origin in os.environ.get("FRONTEND_ORIGIN", "").split(",") if origin.strip()
        )

        return cls(
            production=production,
            frontend_origins=origins or (() if production else DEV_ORIGINS),
            database_url=os.environ.get("DATABASE_URL", "").strip(),
            database_ssl_verify=os.environ.get("DATABASE_SSL_VERIFY", "").lower() != "false",
            trust_proxy=int(os.environ.get("TRUST_PROXY") or (1 if production else 0)),
            model=os.environ.get("DREW_MODEL") or "placeholder",
            draw_limit_per_minute=int(os.environ.get("DRAW_LIMIT_PER_MINUTE") or 20),
            draw_concurrency=int(os.environ.get("DRAW_CONCURRENCY") or 2),
        )

    def check(self) -> None:
        """Refuses to start with an unsafe or broken setup"""
        problems = []

        if self.production and not (
            self.frontend_origins and all(origin.startswith("https://") for origin in self.frontend_origins)
        ):
            problems.append("FRONTEND_ORIGIN must be the site's https:// origin in production.")

        if self.trust_proxy < 0:
            problems.append("TRUST_PROXY must be 0 or more.")

        if self.draw_limit_per_minute < 1:
            problems.append("DRAW_LIMIT_PER_MINUTE must be 1 or more.")

        if self.draw_concurrency < 1:
            problems.append("DRAW_CONCURRENCY must be 1 or more.")

        if problems:
            raise RuntimeError("Unsafe configuration:\n- " + "\n- ".join(problems))
