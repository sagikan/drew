import { createMachine } from "./stateMachine";

/* A prompt's trip to Drew: asking clears the grid while Drew thinks, which ends in a drawing, an error, or (stopped)
   an empty grid. The prompt box can't ask again until Drew has answered */
export const DRAWING = createMachine("drawing", {
  initial: "empty",
  states: {
    empty: { ask: "thinking" },
    thinking: { draw: "drawn", fail: "failed", stop: "empty" },
    drawn: { ask: "thinking" },
    failed: { ask: "thinking" }
  }
});

// The pen on the canvas: it draws a new drawing a bit at a time, until it has drawn every stroke or the grid is cleared
export const PEN = createMachine("pen", {
  initial: "empty",
  states: {
    empty: { draw: "inking", clear: "empty" },
    inking: { finish: "inked", clear: "empty" },
    inked: { clear: "empty" }
  }
});
