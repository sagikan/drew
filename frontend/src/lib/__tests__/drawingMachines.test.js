import { describe, expect, it } from "vitest";
import { DRAWING, PEN } from "../drawingMachines";

describe("DRAWING", () => {
  it.each([
    ["empty", "ask", "thinking"],
    ["thinking", "draw", "drawing"],
    ["thinking", "fail", "failed"],
    ["thinking", "stop", "empty"],
    ["drawing", "draw", "drawing"],
    ["drawing", "finish", "drawn"],
    ["drawing", "fail", "failed"],
    ["drawing", "stop", "empty"],
    ["drawn", "ask", "thinking"],
    ["failed", "ask", "thinking"]
  ])("moves from %s on %s to %s", (state, event, expected) => {
    expect(DRAWING.next(state, event)).toBe(expected);
  });

  it("can't ask again while Drew is thinking or drawing", () => {
    expect(DRAWING.sources("ask")).toEqual(["empty", "drawn", "failed"]);
  });
});

describe("PEN", () => {
  it.each([
    ["empty", "draw", "inking"],
    ["inking", "finish", "inked"],
    ["inking", "clear", "empty"],
    ["inked", "clear", "empty"],
    ["empty", "clear", "empty"]
  ])("moves from %s on %s to %s", (state, event, expected) => {
    expect(PEN.next(state, event)).toBe(expected);
  });

  it("only starts a drawing on a cleared grid", () => {
    expect(PEN.sources("draw")).toEqual(["empty"]);
  });
});
