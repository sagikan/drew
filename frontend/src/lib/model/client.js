// Starts the worker that runs the model, so the page stays responsive while Drew draws
function startWorker() {
  return new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
}

/* Draws prompts in the browser, through the model's worker (`makeWorker` starts one); the worker starts on the first
   call, and a worker that can't start or crashes fails the drawings under way */
export function createBrowserDrawer(makeWorker = startWorker) {
  const pending = new Map();
  let worker = null;
  let lastId = 0;

  // Fails every drawing under way, and lets the next call start a new worker
  function failAll(message) {
    for (const { reject } of pending.values()) {
      reject(new Error(message));
    }

    pending.clear();
    worker.terminate();
    worker = null;
  }

  // Hands a worker's message to the drawing it's about
  function receive({ data }) {
    const drawing = pending.get(data.id);
    if (!drawing) {
      return;
    }

    if (data.type === "strokes") {
      drawing.onStrokes?.(data.strokes);
    } else if (data.type === "drawn") {
      pending.delete(data.id);
      drawing.resolve(data.drawing);
    } else if (data.type === "failed") {
      pending.delete(data.id);
      drawing.reject(new Error(data.message));
    }
  }

  // Returns the worker, starting it if it isn't running
  function start() {
    if (!worker) {
      worker = makeWorker();
      worker.addEventListener("message", receive);
      worker.addEventListener("error", () => failAll("Drew can't draw in this browser."));
    }

    return worker;
  }

  return {
    // Starts loading the model, so the first drawing doesn't wait for it; does nothing where workers can't start
    prepare() {
      try {
        start().postMessage({ type: "prepare" });
      } catch {
        // The drawing that follows says so
      }
    },

    // Draws a prompt, resolving to { size, strokes, model }; `onStrokes` hears the strokes so far as they come
    draw(prompt, { signal, onStrokes } = {}) {
      return new Promise((resolve, reject) => {
        const id = ++lastId;

        if (signal?.aborted) {
          reject(signal.reason);

          return;
        }

        try {
          start().postMessage({ type: "draw", id, prompt });
        } catch (err) {
          reject(new Error("Drew can't draw in this browser.", { cause: err }));

          return;
        }

        pending.set(id, { resolve, reject, onStrokes });
        signal?.addEventListener("abort", () => {
          if (pending.delete(id)) {
            worker.postMessage({ type: "stop", id });
            reject(signal.reason);
          }
        }, { once: true });
      });
    }
  };
}

// The page's drawer: one worker for the whole visit
export const browserDrawer = createBrowserDrawer();
