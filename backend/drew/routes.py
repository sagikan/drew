import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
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
