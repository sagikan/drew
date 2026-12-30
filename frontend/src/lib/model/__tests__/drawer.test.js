import { describe, expect, it, vi } from "vitest";
import { createDrawer, serveDrawer } from "../drawer";
import { MODEL_LABEL } from "../files";
import { tokenize } from "../tokenizer";
import { numbers, unpackLogits } from "./fixtures/recorded";
import shared from "./fixtures/sampling.json";

// Written by training/drew_training/export/cases.py: drawings Python drew with the default settings, with their logits
const DRAWINGS = shared.drawings.filter(({ settings }) => settings.guidance === 2 && settings.temperature === 0.6 && settings.top_p === 0.8);
const [CAT] = DRAWINGS;

// Returns a model that answers like openModel's with a recorded drawing's logits, and the ids it was asked to encode
function replayModel(drawing) {
  const logits = unpackLogits(drawing);
  const encoded = [];
  const vocab = new Map(tokenize(drawing.prompt).map((word, i) => [word, drawing.ids[i]]));
  const encode = vi.fn(async (ids) => encoded.push(ids) && { prefix: "prefix", real: "real" });
  const createStep = () => {
    let steps = 0;

    return async () => logits[steps++];
  };

  return { model: { vocab, encode, createStep }, encoded };
}

// A worker's side of the message channel: what the drawer posts is kept, and `send` delivers a message to it
function fakeScope() {
  const scope = new EventTarget();
  const posted = [];

  scope.postMessage = (message) => posted.push(message);
  scope.send = (data) => scope.dispatchEvent(new MessageEvent("message", { data }));

  return { scope, posted };
}

// Waits until the drawer has posted the message type for a drawing
async function postedFor(posted, id, type) {
  await vi.waitFor(() => expect(posted).toContainEqual(expect.objectContaining({ id, type })));

  return posted.filter((message) => message.id === id);
}

describe("createDrawer", () => {
  it.each(DRAWINGS.map((drawing) => [drawing.prompt, drawing]))("draws %j the strokes Python drew", async (_prompt, drawing) => {
    const { model } = replayModel(drawing);
    const result = await createDrawer(async () => model).draw(drawing.prompt, { random: numbers(drawing.uniforms) });

    expect(result).toEqual({ size: 32, strokes: drawing.strokes, model: MODEL_LABEL });
  });

  it("encodes the prompt's word ids", async () => {
    const { model, encoded } = replayModel(CAT);
    await createDrawer(async () => model).draw(CAT.prompt, { random: numbers(CAT.uniforms) });

    expect(encoded).toEqual([CAT.ids]);
  });

  it("tells the listener the strokes so far after each new point", async () => {
    const { model } = replayModel(CAT);
    const onStrokes = vi.fn();
    await createDrawer(async () => model).draw(CAT.prompt, { random: numbers(CAT.uniforms), onStrokes });
    const points = CAT.strokes.reduce((total, stroke) => total + stroke.length, 0);

    expect(onStrokes).toHaveBeenCalledTimes(points);
    expect(onStrokes).toHaveBeenNthCalledWith(1, [CAT.strokes[0].slice(0, 1)]);
    expect(onStrokes).toHaveBeenLastCalledWith(CAT.strokes);
  });

  it("loads the model once", async () => {
    const { model } = replayModel(CAT);
    const load = vi.fn(async () => model);
    const drawer = createDrawer(load);
    drawer.prepare();
    await drawer.draw(CAT.prompt, { random: numbers(CAT.uniforms) });

    expect(load).toHaveBeenCalledTimes(1);
  });

  it("passes on the load's error, and tries again on the next drawing", async () => {
    const { model } = replayModel(CAT);
    const load = vi.fn().mockRejectedValueOnce(new Error("Can't reach Drew right now.")).mockResolvedValue(model);
    const drawer = createDrawer(load);

    await expect(drawer.draw(CAT.prompt)).rejects.toThrow("Can't reach Drew right now.");
    await expect(drawer.draw(CAT.prompt, { random: numbers(CAT.uniforms) })).resolves.toMatchObject({ strokes: CAT.strokes });
  });

  it("words an error while drawing for the page", async () => {
    const model = { vocab: new Map(), encode: async () => ({}), createStep: () => async () => { throw new Error("RuntimeError: memory access out of bounds"); } };

    await expect(createDrawer(async () => model).draw("a cat")).rejects.toThrow("Something went wrong.");
  });

  it("stops when the signal aborts", async () => {
    const { model } = replayModel(CAT);
    const controller = new AbortController();
    const drawing = createDrawer(async () => model).draw(CAT.prompt, { random: numbers(CAT.uniforms), signal: controller.signal, onStrokes: () => controller.abort() });

    await expect(drawing).rejects.toMatchObject({ name: "AbortError" });
  });
});

describe("serveDrawer", () => {
  it("posts the strokes as they come, then the drawing", async () => {
    const { scope, posted } = fakeScope();
    const drawer = {
      prepare: vi.fn(),
      draw: async (_prompt, { onStrokes }) => {
        onStrokes([[[1, 2]]]);
        onStrokes([[[1, 2], [3, 4]]]);

        return { size: 32, strokes: [[[1, 2], [3, 4]]], model: MODEL_LABEL };
      }
    };
    serveDrawer(scope, drawer);
    scope.send({ type: "draw", id: 1, prompt: "a cat" });

    expect(await postedFor(posted, 1, "drawn")).toEqual([
      { type: "strokes", id: 1, strokes: [[[1, 2]]] },
      { type: "strokes", id: 1, strokes: [[[1, 2], [3, 4]]] },
      { type: "drawn", id: 1, drawing: { size: 32, strokes: [[[1, 2], [3, 4]]], model: MODEL_LABEL } }
    ]);
  });

  it("posts why a drawing failed", async () => {
    const { scope, posted } = fakeScope();
    serveDrawer(scope, createDrawer(() => Promise.reject(new Error("Drew can't draw in this browser."))));
    scope.send({ type: "draw", id: 1, prompt: "a cat" });

    expect(await postedFor(posted, 1, "failed")).toEqual([{ type: "failed", id: 1, message: "Drew can't draw in this browser." }]);
  });

  it("stops a drawing that hasn't started yet without drawing it, and goes on to the next", async () => {
    const { scope, posted } = fakeScope();
    const drawer = { prepare: vi.fn(), draw: vi.fn(async (prompt) => ({ prompt })) };
    serveDrawer(scope, drawer);
    scope.send({ type: "draw", id: 1, prompt: "a cat" });
    scope.send({ type: "stop", id: 1 });
    scope.send({ type: "draw", id: 2, prompt: "a dog" });
    await postedFor(posted, 2, "drawn");

    expect(drawer.draw.mock.calls.map(([prompt]) => prompt)).toEqual(["a dog"]);
    expect(posted).toEqual([{ type: "drawn", id: 2, drawing: { prompt: "a dog" } }]);
  });

  it("stops a drawing under way, posting nothing more about it, and goes on to the next", async () => {
    const { scope, posted } = fakeScope();
    const draw = vi.fn((prompt, { signal }) => (prompt === "a cat" ? new Promise((_resolve, reject) => signal.addEventListener("abort", () => reject(signal.reason))) : Promise.resolve({ prompt })));
    serveDrawer(scope, { prepare: vi.fn(), draw });
    scope.send({ type: "draw", id: 1, prompt: "a cat" });
    await vi.waitFor(() => expect(draw).toHaveBeenCalled());
    scope.send({ type: "stop", id: 1 });
    scope.send({ type: "draw", id: 2, prompt: "a dog" });
    await postedFor(posted, 2, "drawn");

    expect(posted).toEqual([{ type: "drawn", id: 2, drawing: { prompt: "a dog" } }]);
  });

  it("draws one prompt at a time, in order", async () => {
    const { scope, posted } = fakeScope();
    const started = [];
    const finish = [];
    const drawer = { prepare: vi.fn(), draw: (prompt) => new Promise((resolve) => started.push(prompt) && finish.push(() => resolve({ prompt }))) };
    serveDrawer(scope, drawer);
    scope.send({ type: "draw", id: 1, prompt: "first" });
    scope.send({ type: "draw", id: 2, prompt: "second" });
    await vi.waitFor(() => expect(started).toEqual(["first"]));
    finish[0]();
    await vi.waitFor(() => expect(started).toEqual(["first", "second"]));
    finish[1]();
    await postedFor(posted, 2, "drawn");

    expect(posted.map(({ id, type }) => [id, type])).toEqual([[1, "drawn"], [2, "drawn"]]);
  });

  it("starts loading the model when asked to prepare", () => {
    const { scope } = fakeScope();
    const drawer = { prepare: vi.fn(async () => {}), draw: vi.fn() };
    serveDrawer(scope, drawer);
    scope.send({ type: "prepare" });

    expect(drawer.prepare).toHaveBeenCalledTimes(1);
  });
});
