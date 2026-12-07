import logging
from contextlib import asynccontextmanager
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings
from .drawer import ModelSlots, load_drawer, model_label
from .middleware import BodyLimit, SecurityHeaders
from .ratelimit import RateLimiter
from .routes import MAX_PROMPT_LENGTH, router

log = logging.getLogger("drew")

# A prompt at the length limit, every character escaped as \uXXXX, still fits
MAX_BODY_BYTES = 8 * 1024


def create_app(settings: Settings | None = None) -> FastAPI:
    """Builds the API: middleware, routes and error handlers. Uvicorn calls it with --factory"""
    settings = settings or Settings.from_env()
    settings.check()
    setup_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Loads the model once, before the first request"""
        app.state.drawer = load_drawer(settings.model)
        log.info(
            "Drawing with the %s model, %d at a time; drawings are %s",
            model_label(app.state.drawer),
            settings.draw_concurrency,
            "saved" if settings.database_url else "not saved (no DATABASE_URL)",
        )
        yield

    app = FastAPI(title="Drew", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.limiter = RateLimiter(settings.draw_limit_per_minute, 60)
    app.state.slots = ModelSlots(settings.draw_concurrency)

    # Listed innermost first: security headers wrap everything, and CORS wraps the size check so a 413 stays readable
    app.add_middleware(BodyLimit, max_bytes=MAX_BODY_BYTES)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.frontend_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        max_age=600,
    )
    app.add_middleware(SecurityHeaders, production=settings.production)

    app.include_router(router)
    app.add_exception_handler(StarletteHTTPException, http_error)
    app.add_exception_handler(RequestValidationError, validation_error)
    app.add_exception_handler(Exception, server_error)

    return app


async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Sends HTTP errors as {"error": message}, wording the framework's own ones (404, 405) as sentences"""
    phrase = HTTPStatus(exc.status_code).phrase
    message = f"{phrase.capitalize()}." if exc.detail == phrase else exc.detail

    return JSONResponse({"error": message}, status_code=exc.status_code, headers=exc.headers)


async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Explains what's wrong with the request body in a sentence the page can show as-is"""
    message = "That request isn't valid."

    for error in exc.errors():
        if error["loc"][-1:] == ("prompt",):
            message = (
                f"Keep it under {MAX_PROMPT_LENGTH} characters."
                if error["type"] == "string_too_long"
                else "Tell Drew what to draw."
            )

            break

    return JSONResponse({"error": message}, status_code=400)


async def server_error(request: Request, exc: Exception) -> JSONResponse:
    """Hides the details of unexpected errors"""
    log.exception("Unhandled error", exc_info=exc)

    return JSONResponse({"error": "Something went wrong."}, status_code=500)


def setup_logging() -> None:
    """Prints the API's own logs in uvicorn's format"""
    if log.handlers:
        return

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
