import { describe, expect, it, vi } from "vitest";
import { createBrowserDrawer } from "../client";

const DRAWING = { size: 32, strokes: [[[1, 2], [3, 4]]], model: "drew@test" };

// A worker that keeps what the page posts to it, and lets the test answer as the model's worker would
class FakeWorker extends EventTarget {
  // Starts with nothing posted
  constructor() {
    super();
    this.posted = [];
    this.terminate = vi.fn();
  }

  // Keeps a message from the page
  postMessage(message) {
    this.posted.push(message);
  }

  // Sends the page a message from the worker
  answer(data) {
    this.dispatchEvent(new MessageEvent("message", { data }));
  }

  // Returns the id of the last drawing the page asked for
  lastId() {
    return this.posted.findLast((message) => message.type === "draw").id;
  }
}

// Returns a drawer whose workers are fakes, and the workers it started
function setup() {
  const workers = [];
  const drawer = createBrowserDrawer(() => workers.at(workers.push(new FakeWorker()) - 1));

  return { drawer, workers };
}

describe("createBrowserDrawer", () => {
  it("starts one worker, on the first call", () => {
    const { drawer, workers } = setup();
    const before = workers.length;
    drawer.prepare();
    drawer.draw("a cat");

    expect(before).toBe(0);
    expect(workers).toHaveLength(1);
    expect(workers[0].posted).toEqual([{ type: "prepare" }, { type: "draw", id: 1, prompt: "a cat" }]);
  });

  it("resolves to the worker's drawing, passing on the strokes as they come", async () => {
    const { drawer, workers } = setup();
    const onStrokes = vi.fn();
    const drawing = drawer.draw("a cat", { onStrokes });
    const [worker] = workers;
    worker.answer({ type: "strokes", id: worker.lastId(), strokes: [[[1, 2]]] });
    worker.answer({ type: "drawn", id: worker.lastId(), drawing: DRAWING });

    await expect(drawing).resolves.toEqual(DRAWING);
    expect(onStrokes).toHaveBeenCalledWith([[[1, 2]]]);
  });

  it("rejects with the worker's message", async () => {
    const { drawer, workers } = setup();
    const drawing = drawer.draw("a cat");
    workers[0].answer({ type: "failed", id: workers[0].lastId(), message: "Can't reach Drew right now." });

    await expect(drawing).rejects.toThrow("Can't reach Drew right now.");
  });

  it("ignores messages about other drawings", async () => {
    const { drawer, workers } = setup();
    const onStrokes = vi.fn();
    drawer.draw("a cat", { onStrokes });
    workers[0].answer({ type: "strokes", id: 99, strokes: [] });

    expect(onStrokes).not.toHaveBeenCalled();
  });

  it("tells the worker to stop, and rejects as aborted", async () => {
    const { drawer, workers } = setup();
    const controller = new AbortController();
    const drawing = drawer.draw("a cat", { signal: controller.signal });
    controller.abort();

    await expect(drawing).rejects.toMatchObject({ name: "AbortError" });
    expect(workers[0].posted.at(-1)).toEqual({ type: "stop", id: 1 });
  });

  it("asks nothing for a signal already aborted", async () => {
    const { drawer, workers } = setup();
    const drawing = drawer.draw("a cat", { signal: AbortSignal.abort() });

    await expect(drawing).rejects.toMatchObject({ name: "AbortError" });
    expect(workers).toHaveLength(0);
  });

  it("fails the drawings under way when the worker crashes, and starts another for the next", async () => {
    const { drawer, workers } = setup();
    const drawing = drawer.draw("a cat");
    workers[0].dispatchEvent(new Event("error"));
    drawer.draw("a dog");

    await expect(drawing).rejects.toThrow("Drew can't draw in this browser.");
    expect(workers[0].terminate).toHaveBeenCalled();
    expect(workers).toHaveLength(2);
  });

  it("rejects where no worker can start", async () => {
    const drawer = createBrowserDrawer(() => {
      throw new TypeError("Module scripts are not supported in workers");
    });

    expect(() => drawer.prepare()).not.toThrow();
    await expect(drawer.draw("a cat")).rejects.toThrow("Drew can't draw in this browser.");
  });
});
