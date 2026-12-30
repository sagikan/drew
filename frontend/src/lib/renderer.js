import { PEN } from "./drawingMachines";
import { GRID_SIZE, clamp, drawingLength, firstDot, layoutGrid, partialDrawing, toScreen } from "./grid";

// The pen moves at this many grid units per second, but takes between these times over the drawing so far
const INK_SPEED = 30;
const MIN_INK_MS = 600;
const MAX_INK_MS = 3200;
// While Drew thinks, a ripple leaves the center this often and fades out behind its front
const RIPPLE_EVERY_MS = 1600;
const RIPPLE_TAIL_MS = 520;
const RIPPLE_FADE_IN_MS = 300;

/* Paints the dot grid and the current drawing on a canvas, and animates the pen and the thinking ripple
   Returns no-op methods where canvas isn't available (tests) */
export function createRenderer(canvas) {
  const ctx = canvas.getContext("2d");

  if (!ctx) {
    return { setDrawing() {}, setBusy() {}, destroy() {} };
  }

  const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const schemeQuery = window.matchMedia("(prefers-color-scheme: dark)");
  const dots = document.createElement("canvas");
  let width = 0;
  let height = 0;
  let dpr = 1;
  let layout = layoutGrid(0, 0);
  let colors = { dot: "", ink: "" };
  let drawing = null;
  let pen = PEN.initial;
  let inkLength = 0;
  let inked = 0;
  let inkFrame = 0;
  let busy = false;
  let busyStart = 0;
  let frame = 0;

  // Checks whether the visitor asked for less motion
  const still = () => motionQuery.matches;

  // Reads the theme colors from the page's CSS
  function readColors() {
    const style = getComputedStyle(canvas);

    colors = { dot: style.getPropertyValue("--dot").trim(), ink: style.getPropertyValue("--ink").trim() };
  }

  // Sizes the canvas to its box and pre-paints the dots, which only change with the size or theme
  function resize() {
    const rect = canvas.getBoundingClientRect();

    width = rect.width;
    height = rect.height;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = dots.width = Math.round(width * dpr);
    canvas.height = dots.height = Math.round(height * dpr);
    layout = layoutGrid(width, height, drawing?.size ?? GRID_SIZE);
    paintDots();
    paint(performance.now());
  }

  // Paints every dot that fits on screen, lined up with the drawing grid
  function paintDots() {
    const dotsCtx = dots.getContext("2d");
    const { spacing, originX, originY } = layout;
    const radius = dotRadius();

    dotsCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    dotsCtx.clearRect(0, 0, width, height);
    dotsCtx.fillStyle = colors.dot;
    dotsCtx.beginPath();

    for (let y = firstDot(originY, spacing); y < height; y += spacing) {
      for (let x = firstDot(originX, spacing); x < width; x += spacing) {
        dotsCtx.moveTo(x + radius, y);
        dotsCtx.arc(x, y, radius, 0, Math.PI * 2);
      }
    }

    dotsCtx.fill();
  }

  // Sizes the dots to the spacing
  function dotRadius() {
    return layout.spacing >= 16 ? 1.25 : 1;
  }

  // Moves the pen on by the time since the last frame, up to the last point so far; it finishes a finished drawing
  function movePen(now) {
    const speed = clamp(INK_SPEED, (inkLength * 1000) / MAX_INK_MS, (inkLength * 1000) / MIN_INK_MS);

    inked = still() ? inkLength : Math.min(inkLength, inked + (speed * Math.max(0, now - inkFrame)) / 1000);
    inkFrame = now;

    if (drawing.done !== false && inked >= inkLength) {
      pen = PEN.follow(pen, "finish");
    }
  }

  // Paints one frame: dots, the thinking ripple, then the drawing so far
  function paint(now) {
    if (pen === "inking") {
      movePen(now);
    }

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(dots, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (busy && !still()) {
      paintRipple(now - busyStart);
    }

    if (pen !== "empty") {
      paintInk();
    }
  }

  // Lights up the dots under rings that spread out from the center of the grid
  function paintRipple(elapsed) {
    const { spacing, originX, originY, span } = layout;
    const centerX = originX + span / 2;
    const centerY = originY + span / 2;
    const reach = span * 0.75;
    const speed = reach / RIPPLE_EVERY_MS;
    const fadeIn = Math.min(1, elapsed / RIPPLE_FADE_IN_MS);
    const radius = dotRadius();

    ctx.fillStyle = colors.ink;

    for (let y = centerY - reach + firstDot(originY - (centerY - reach), spacing); y <= centerY + reach; y += spacing) {
      for (let x = centerX - reach + firstDot(originX - (centerX - reach), spacing); x <= centerX + reach; x += spacing) {
        const distance = Math.hypot(x - centerX, y - centerY);
        const reachedAt = distance / speed;

        if (distance > reach || elapsed < reachedAt) {
          continue;
        }

        const sinceFront = (elapsed - reachedAt) % RIPPLE_EVERY_MS;
        const glow = Math.max(0, 1 - sinceFront / RIPPLE_TAIL_MS) ** 2 * (1 - distance / reach) * fadeIn;

        if (glow < 0.02) {
          continue;
        }

        ctx.globalAlpha = glow * 0.7;
        ctx.beginPath();
        ctx.arc(x, y, radius * (1 + glow * 0.8), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.globalAlpha = 1;
  }

  // Draws the strokes as far as the pen has got
  function paintInk() {
    const lineWidth = clamp(layout.spacing * 0.15, 1.5, 3.5);

    ctx.strokeStyle = colors.ink;
    ctx.fillStyle = colors.ink;
    ctx.lineWidth = lineWidth;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (const stroke of partialDrawing(drawing.strokes, pen === "inked" ? inkLength : inked)) {
      const [startX, startY] = toScreen(stroke[0], layout);

      ctx.beginPath();

      if (stroke.length === 1) {
        ctx.arc(startX, startY, lineWidth, 0, Math.PI * 2);
        ctx.fill();
        continue;
      }

      ctx.moveTo(startX, startY);

      for (const point of stroke.slice(1)) {
        ctx.lineTo(...toScreen(point, layout));
      }

      ctx.stroke();
    }
  }

  // Checks whether anything on screen is still moving
  function moving() {
    if (still()) {
      return false;
    }

    return busy || pen === "inking";
  }

  // Paints a frame and asks for the next one while something moves
  function tick(now) {
    frame = 0;
    paint(now);

    if (moving()) {
      frame = requestAnimationFrame(tick);
    }
  }

  // Makes sure a frame is coming
  function schedule() {
    if (!frame) {
      frame = requestAnimationFrame(tick);
    }
  }

  // Repaints in the new colors when the system theme flips
  function changeTheme() {
    readColors();
    paintDots();
    schedule();
  }

  readColors();
  resize();
  window.addEventListener("resize", resize);
  schemeQuery.addEventListener("change", changeTheme);

  return {
    /* Shows a new drawing (or none), drawn from its first stroke. The same drawing again (by its id) with more strokes
       keeps the pen where it is; one marked `done: false` keeps the pen waiting for more */
    setDrawing(next) {
      const grows = next?.id !== undefined && next.id === drawing?.id;

      drawing = next?.strokes.length ? next : null;
      inkLength = drawing ? drawingLength(drawing.strokes) : 0;

      if (!grows) {
        pen = PEN.follow(pen, drawing ? "draw" : "clear");
        inked = 0;
        inkFrame = performance.now();
      }

      if ((drawing?.size ?? GRID_SIZE) !== layout.size) {
        layout = layoutGrid(width, height, drawing?.size ?? GRID_SIZE);
        paintDots();
      }

      schedule();
    },

    // Starts or stops the thinking ripple
    setBusy(next) {
      if (next && !busy) {
        busyStart = performance.now();
      }

      busy = next;
      schedule();
    },

    // Stops painting and listening
    destroy() {
      cancelAnimationFrame(frame);
      frame = 0;
      window.removeEventListener("resize", resize);
      schemeQuery.removeEventListener("change", changeTheme);
    }
  };
}
