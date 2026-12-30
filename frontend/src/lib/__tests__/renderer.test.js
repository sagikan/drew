import { afterEach, describe, expect, it, vi } from "vitest";
import { firstDot, layoutGrid, toScreen } from "../grid";
import { createRenderer } from "../renderer";

const WIDTH = 1440;
const HEIGHT = 900;
const LAYOUT = layoutGrid(WIDTH, HEIGHT, 32);
const DRAWING = { size: 32, strokes: [[[0, 0], [2, 0]], [[5, 5]]], model: "test" };
const CONTEXT_METHODS = ["setTransform", "clearRect", "drawImage", "beginPath", "moveTo", "lineTo", "arc", "fill", "stroke"];

// Gives every canvas a context that records its calls and a desktop-sized box, and queues animation frames and theme listeners
function setup({ reducedMotion = false } = {}) {
  const ctx = Object.fromEntries(CONTEXT_METHODS.map((name) => [name, vi.fn()]));
  const frames = [];
  const themeChanges = [];

  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(ctx);
  vi.spyOn(HTMLCanvasElement.prototype, "getBoundingClientRect").mockReturnValue({ width: WIDTH, height: HEIGHT });
  vi.stubGlobal("requestAnimationFrame", (callback) => frames.push(callback));
  vi.stubGlobal("cancelAnimationFrame", vi.fn());
  window.matchMedia = (query) => ({
    matches: reducedMotion && query.includes("reduce"),
    addEventListener: (type, listener) => query.includes("color-scheme") && themeChanges.push(listener),
    removeEventListener() {}
  });

  return { ctx, frames, themeChanges, renderer: createRenderer(document.createElement("canvas")) };
}

// Runs the queued frames as if `later` ms had passed
function runFrames(frames, later = 60_000) {
  frames.splice(0).forEach((callback) => callback(performance.now() + later));
}

afterEach(() => {
  delete window.matchMedia;
});

describe("createRenderer", () => {
  it("does nothing on a canvas without a 2D context", () => {
    const renderer = createRenderer(document.createElement("canvas"));

    expect(() => {
      renderer.setDrawing(DRAWING);
      renderer.setBusy(true);
      renderer.destroy();
    }).not.toThrow();
  });

  it("paints the dot grid right away", () => {
    const { ctx } = setup();

    expect(ctx.arc).toHaveBeenCalledWith(firstDot(LAYOUT.originX, LAYOUT.spacing), firstDot(LAYOUT.originY, LAYOUT.spacing), 1.25, 0, Math.PI * 2);
    expect(ctx.drawImage).toHaveBeenCalled();
  });

  it("draws part of the strokes while the pen moves", () => {
    const { ctx, frames, renderer } = setup();
    renderer.setDrawing(DRAWING);
    runFrames(frames, 0);

    expect(ctx.moveTo).toHaveBeenCalledWith(...toScreen([0, 0], LAYOUT));
    expect(ctx.lineTo).not.toHaveBeenCalledWith(...toScreen([2, 0], LAYOUT));
    expect(frames).toHaveLength(1);
  });

  it("draws every stroke once the pen has finished, then stops", () => {
    const { ctx, frames, renderer } = setup();
    renderer.setDrawing(DRAWING);
    runFrames(frames);

    expect(ctx.lineTo).toHaveBeenCalledWith(...toScreen([2, 0], LAYOUT));
    expect(ctx.arc).toHaveBeenCalledWith(...toScreen([5, 5], LAYOUT), 3.5, 0, Math.PI * 2);
    expect(frames).toHaveLength(0);
  });

  it("draws the strokes so far, then waits for more", () => {
    const { ctx, frames, renderer } = setup();
    renderer.setDrawing({ id: 1, size: 32, strokes: DRAWING.strokes.slice(0, 1), done: false });
    runFrames(frames);

    expect(ctx.lineTo).toHaveBeenCalledWith(...toScreen([2, 0], LAYOUT));
    expect(frames).toHaveLength(1);
  });

  it("keeps the pen where it got to when more strokes come, and finishes once the drawing is done", () => {
    const { ctx, frames, renderer } = setup();
    renderer.setDrawing({ id: 1, size: 32, strokes: DRAWING.strokes.slice(0, 1), done: false });
    runFrames(frames);
    vi.clearAllMocks();
    renderer.setDrawing({ id: 1, size: 32, strokes: DRAWING.strokes, done: true });
    runFrames(frames, 0);
    const firstStrokeStill = ctx.lineTo.mock.calls.some(([x, y]) => x === toScreen([2, 0], LAYOUT)[0] && y === toScreen([2, 0], LAYOUT)[1]);
    runFrames(frames);

    expect(firstStrokeStill).toBe(true);
    expect(ctx.arc).toHaveBeenCalledWith(...toScreen([5, 5], LAYOUT), 3.5, 0, Math.PI * 2);
    expect(frames).toHaveLength(0);
  });

  it("starts the pen again for another drawing", () => {
    const { ctx, frames, renderer } = setup();
    renderer.setDrawing({ id: 1, ...DRAWING });
    runFrames(frames);
    renderer.setDrawing(null);
    renderer.setDrawing({ id: 2, ...DRAWING });
    vi.clearAllMocks();
    runFrames(frames, 0);

    expect(ctx.lineTo).not.toHaveBeenCalledWith(...toScreen([2, 0], LAYOUT));
  });

  it("clears the drawing off the grid", () => {
    const { ctx, frames, renderer } = setup();
    renderer.setDrawing(DRAWING);
    runFrames(frames);
    vi.clearAllMocks();
    renderer.setDrawing(null);
    runFrames(frames);

    expect(ctx.drawImage).toHaveBeenCalled();
    expect(ctx.lineTo).not.toHaveBeenCalled();
  });

  it("lays the grid out again for a drawing of another size", () => {
    const { ctx, frames, renderer } = setup();
    renderer.setDrawing({ size: 16, strokes: [[[0, 0], [15, 15]]], model: "test" });
    runFrames(frames);

    expect(ctx.lineTo).toHaveBeenCalledWith(...toScreen([15, 15], layoutGrid(WIDTH, HEIGHT, 16)));
  });

  it("repaints the dots when the system theme flips", () => {
    const { ctx, frames, themeChanges } = setup();
    vi.clearAllMocks();
    themeChanges.forEach((listener) => listener());
    runFrames(frames);

    expect(ctx.arc).toHaveBeenCalledWith(firstDot(LAYOUT.originX, LAYOUT.spacing), firstDot(LAYOUT.originY, LAYOUT.spacing), 1.25, 0, Math.PI * 2);
    expect(ctx.drawImage).toHaveBeenCalled();
  });

  it("keeps animating while Drew thinks, and stops after", () => {
    const { frames, renderer } = setup();
    renderer.setBusy(true);
    runFrames(frames);
    const whileBusy = frames.length;
    renderer.setBusy(false);
    runFrames(frames);

    expect(whileBusy).toBe(1);
    expect(frames).toHaveLength(0);
  });

  it("holds still when the visitor asks for less motion", () => {
    const { ctx, frames, renderer } = setup({ reducedMotion: true });
    renderer.setBusy(true);
    renderer.setDrawing(DRAWING);
    runFrames(frames, 0);

    expect(ctx.lineTo).toHaveBeenCalledWith(...toScreen([2, 0], LAYOUT));
    expect(frames).toHaveLength(0);
  });

  it("shows the strokes so far at once when the visitor asks for less motion, and waits for more", () => {
    const { ctx, frames, renderer } = setup({ reducedMotion: true });
    renderer.setDrawing({ id: 1, size: 32, strokes: DRAWING.strokes.slice(0, 1), done: false });
    runFrames(frames, 0);

    expect(ctx.lineTo).toHaveBeenCalledWith(...toScreen([2, 0], LAYOUT));
    expect(frames).toHaveLength(0);
  });

  it("stops listening once destroyed", () => {
    const removeListener = vi.spyOn(window, "removeEventListener");
    const { renderer } = setup();
    renderer.destroy();

    expect(removeListener).toHaveBeenCalledWith("resize", expect.any(Function));
  });
});
