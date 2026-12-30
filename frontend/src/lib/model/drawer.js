import { MODEL_LABEL } from "./files";
import { MODEL_GRID_SIZE, moveOf, tokensToStrokes } from "./grammar";
import { drawTokens } from "./sampler";
import { encode } from "./tokenizer";

/* Draws prompts with the model that `load` opens (see openModel), loading it once, on the first call that needs it.
   A load that fails is tried again by the next call; its errors are already worded for the page */
export function createDrawer(load) {
  let model = null;

  // Starts loading the model, unless it has
  function prepare() {
    model ??= load().catch((err) => {
      model = null;

      throw err;
    });

    return model;
  }

  // Draws a prompt; `onStrokes` hears the strokes so far after each new point, and the signal stops it
  async function draw(prompt, { random, signal, onStrokes } = {}) {
    const { vocab, encode: encodeIds, createStep } = await prepare();

    signal?.throwIfAborted();

    try {
      const step = createStep(await encodeIds(encode(prompt, vocab)));
      const onToken = (token, tokens) => {
        if (moveOf(token) === "point") {
          onStrokes?.(tokensToStrokes(tokens));
        }
      };
      const tokens = await drawTokens({ step, random, signal, onToken });

      return { size: MODEL_GRID_SIZE, strokes: tokensToStrokes(tokens), model: MODEL_LABEL };
    } catch (err) {
      if (err.name === "AbortError") {
        throw err;
      }

      throw new Error("Something went wrong.", { cause: err });
    }
  }

  return { prepare, draw };
}

/* Answers a worker's messages with a drawer: "prepare" starts loading, "draw" draws (one prompt at a time, in order)
   and "stop" stops one. It posts the strokes so far, then the drawing or why it failed; a stopped one posts nothing
   more, since the page has already let it go */
export function serveDrawer(scope, drawer) {
  const controllers = new Map();
  let queue = Promise.resolve();

  // Draws one prompt and posts how it went
  async function run(id, prompt, signal) {
    try {
      signal.throwIfAborted();

      const drawing = await drawer.draw(prompt, { signal, onStrokes: (strokes) => scope.postMessage({ type: "strokes", id, strokes }) });

      scope.postMessage({ type: "drawn", id, drawing });
    } catch (err) {
      if (err.name !== "AbortError") {
        scope.postMessage({ type: "failed", id, message: err.message });
      }
    } finally {
      controllers.delete(id);
    }
  }

  scope.addEventListener("message", ({ data }) => {
    if (data.type === "prepare") {
      drawer.prepare().catch(() => {});
    } else if (data.type === "draw") {
      const controller = new AbortController();

      controllers.set(data.id, controller);
      queue = queue.then(() => run(data.id, data.prompt, controller.signal));
    } else if (data.type === "stop") {
      controllers.get(data.id)?.abort();
    }
  });
}
