import logging
import re

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from .db import save_drawing
from .drawer import GRID_SIZE, Drawing, model_label
from .ratelimit import client_ip

log = logging.getLogger("drew")
router = APIRouter(prefix="/api")

MAX_PROMPT_LENGTH = 500
BUSY_RETRY_SECONDS = 1
WAIT_MESSAGE = "Drew needs a moment. Try again shortly."
MAX_MODEL_LABEL_LENGTH = 64
MODEL_LABEL = r"^[a-z0-9-]+@[A-Za-z0-9._-]+$"  # <name>@<version>


class DrawRequest(BaseModel):
    """What the page sends: the prompt as typed"""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(max_length=MAX_PROMPT_LENGTH)

    @field_validator("prompt")
    @classmethod
    def not_blank(cls, prompt: str) -> str:
        """Trims the prompt and refuses an empty one"""
        prompt = prompt.strip()

        if not prompt:
            raise ValueError("The prompt is empty.")

        return prompt


class KeepRequest(DrawRequest):
    """What the page sends once it has drawn a prompt itself: the prompt, and the drawing it made"""

    drawing: Drawing

    @field_validator("drawing")
    @classmethod
    def on_the_grid(cls, drawing: Drawing) -> Drawing:
        """Refuses a drawing on another grid, or one that doesn't say which model and files made it"""
        if drawing.size != GRID_SIZE:
            raise ValueError(f"A drawing is {GRID_SIZE} dots a side.")

        if len(drawing.model) > MAX_MODEL_LABEL_LENGTH or not re.fullmatch(MODEL_LABEL, drawing.model):
            raise ValueError("A drawing names its model as name@version.")

        return drawing


@router.get("/health")
async def health() -> dict[str, str]:
    """Reports that the API is up; the page calls it on load to wake a sleeping server"""
    return {"status": "ok"}


@router.post("/draw")
async def draw(body: DrawRequest, request: Request, background: BackgroundTasks) -> Drawing:
    """Draws the prompt on the grid, and keeps it when a database is set"""
    state = request.app.state
    wait = state.limiter.hit(client_ip(request, state.settings.trust_proxy))

    if wait:
        raise HTTPException(status_code=429, detail=WAIT_MESSAGE, headers={"Retry-After": str(wait)})

    if not state.slots.take():
        raise HTTPException(status_code=503, detail=WAIT_MESSAGE, headers={"Retry-After": str(BUSY_RETRY_SECONDS)})

    drawer = state.drawer

    try:
        # Models are CPU-bound, so they run off the event loop. The await lasts until the thread is done, even if
        # the request is cancelled, so the slot is only given back once the model has stopped
        strokes = await run_in_threadpool(drawer.draw, body.prompt, GRID_SIZE)
        drawing = Drawing(size=GRID_SIZE, strokes=strokes, model=model_label(drawer))
    except Exception:
        log.exception("The %s model failed to draw a prompt", drawer.name)

        raise HTTPException(status_code=500, detail="Drew couldn't draw that.") from None
    finally:
        state.slots.release()

    if state.settings.database_url:
        background.add_task(save_drawing, state.settings, body.prompt, drawing)

    return drawing


@router.post("/drawings", status_code=204)
async def keep(body: KeepRequest, request: Request, background: BackgroundTasks) -> Response:
    """Keeps a drawing the page drew itself, when a database is set; counts toward the caller's limit like /draw"""
    state = request.app.state
    wait = state.limiter.hit(client_ip(request, state.settings.trust_proxy))

    if wait:
        raise HTTPException(status_code=429, detail=WAIT_MESSAGE, headers={"Retry-After": str(wait)})

    if state.settings.database_url:
        background.add_task(save_drawing, state.settings, body.prompt, body.drawing)

    return Response(status_code=204)
