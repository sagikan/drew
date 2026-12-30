import { createMachine } from "./stateMachine";

/* A prompt's trip to Drew: asking clears the grid while Drew thinks (loading the model the first time), and its first
   point starts the drawing, which more points keep going until it ends drawn. Either can fail, or (stopped) leave an empty grid. The prompt box can't
   ask again until Drew has finished */
export const DRAWING = createMachine("drawing", {
  initial: "empty",
  states: {
    empty: { ask: "thinking" },
    thinking: { draw: "drawing", fail: "failed", stop: "empty" },
    drawing: { draw: "drawing", finish: "drawn", fail: "failed", stop: "empty" },
    drawn: { ask: "thinking" },
    failed: { ask: "thinking" }
  }
});

/* The pen on the canvas: it draws a new drawing a bit at a time as its points come, until it has drawn every stroke of
   a finished drawing or the grid is cleared */
export const PEN = createMachine("pen", {
  initial: "empty",
  states: {
    empty: { draw: "inking", clear: "empty" },
    inking: { finish: "inked", clear: "empty" },
    inked: { clear: "empty" }
  }
});
