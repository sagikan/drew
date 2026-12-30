import { describe, expect, it } from "vitest";
import {
  MAX_POINTS,
  MAX_STROKES,
  MAX_TOKENS,
  MODEL_GRID_SIZE,
  TOKEN,
  TOKENS,
  VOCAB_SIZE,
  advance,
  allowed,
  moveOf,
  pointId,
  pointOf,
  startPen,
  tokensToStrokes
} from "../grammar";
import shared from "./fixtures/sampling.json";

const A = pointId([3, 4]);
const B = pointId([5, 6]);

// Returns the pen after the tokens that follow START
function penAfter(tokens, maxTokens = MAX_TOKENS) {
  return tokens.reduce((pen, token) => advance(pen, token, maxTokens), startPen());
}

// Returns the tokens a mask allows, special tokens by name and points counted
function allowedTokens(mask) {
  const named = Object.entries(TOKEN).filter(([, token]) => mask[token]).map(([name]) => name);
  const points = mask.slice(4).reduce((total, bit) => total + bit, 0);

  return { named, points };
}

describe("TOKENS", () => {
  it.each([
    ["start", "point", "point"],
    ["point", "point", "point"],
    ["point", "lift", "lift"],
    ["point", "end", "end"],
    ["lift", "point", "point"]
  ])("moves from %s on %s to %s", (state, move, expected) => {
    expect(TOKENS.next(state, move)).toBe(expected);
  });

  it("only ends or lifts after a point", () => {
    expect(TOKENS.sources("end")).toEqual(["point"]);
    expect(TOKENS.sources("lift")).toEqual(["point"]);
  });
});

describe("pointId", () => {
  it("numbers the points row by row, after the special tokens", () => {
    expect([pointId([0, 0]), pointId([1, 0]), pointId([0, 1]), pointId([31, 31])]).toEqual([4, 5, 36, VOCAB_SIZE - 1]);
  });
});

describe("pointOf", () => {
  it("undoes pointId on every point", () => {
    const points = Array.from({ length: MODEL_GRID_SIZE ** 2 }, (_, i) => [i % MODEL_GRID_SIZE, Math.floor(i / MODEL_GRID_SIZE)]);

    expect(points.map((point) => pointOf(pointId(point)))).toEqual(points);
  });
});

describe("moveOf", () => {
  it.each([
    [TOKEN.LIFT, "lift"],
    [TOKEN.END, "end"],
    [A, "point"],
    [TOKEN.PAD, null],
    [TOKEN.START, null],
    [VOCAB_SIZE, null]
  ])("gives token %i the move %s", (token, move) => {
    expect(moveOf(token)).toBe(move);
  });
});

describe("startPen", () => {
  it("starts after START, with no strokes", () => {
    expect(startPen()).toEqual({ state: "start", last: TOKEN.START, length: 1, strokes: 0, points: 0 });
  });
});

describe("allowed", () => {
  it("allows only points after START", () => {
    expect(allowedTokens(allowed(startPen()))).toEqual({ named: [], points: 1024 });
  });

  it("allows another point, LIFT or END after a point, but not the same point again", () => {
    const mask = allowed(penAfter([A]));

    expect(allowedTokens(mask)).toEqual({ named: ["LIFT", "END"], points: 1023 });
    expect(mask[A]).toBe(0);
  });

  it("allows only points after LIFT", () => {
    expect(allowedTokens(allowed(penAfter([A, TOKEN.LIFT])))).toEqual({ named: [], points: 1024 });
  });

  it("allows nothing after END", () => {
    expect(allowedTokens(allowed(penAfter([A, TOKEN.END])))).toEqual({ named: [], points: 0 });
  });

  it("allows only END on the last token there is room for", () => {
    expect(allowedTokens(allowed(penAfter([A, B], 4), 4))).toEqual({ named: ["END"], points: 0 });
  });

  it("allows no LIFT where no stroke could follow it", () => {
    expect(allowedTokens(allowed(penAfter([A], 4), 4)).named).toEqual(["END"]);
  });

  it("allows no LIFT once the drawing has every stroke it may", () => {
    const tokens = Array.from({ length: MAX_STROKES }, (_, i) => [i ? TOKEN.LIFT : null, A].filter((token) => token !== null)).flat();

    expect(allowedTokens(allowed(penAfter(tokens, 1000), 1000)).named).toEqual(["END"]);
  });

  it("allows no point once the stroke has every point it may", () => {
    const tokens = Array.from({ length: MAX_POINTS }, (_, i) => (i % 2 ? A : B));

    expect(allowedTokens(allowed(penAfter(tokens, 1000), 1000))).toEqual({ named: ["LIFT", "END"], points: 0 });
  });
});

describe("advance", () => {
  it("counts the strokes and the points of the current one", () => {
    expect(penAfter([A, B, TOKEN.LIFT, A])).toEqual({ state: "point", last: A, length: 5, strokes: 2, points: 1 });
  });

  it("ends the drawing on END", () => {
    expect(penAfter([A, TOKEN.END]).state).toBe("end");
  });

  it.each([
    ["a second START", TOKEN.START],
    ["PAD", TOKEN.PAD],
    ["LIFT before any point", TOKEN.LIFT],
    ["a token past the vocabulary", VOCAB_SIZE]
  ])("refuses %s", (_case, token) => {
    expect(() => advance(startPen(), token)).toThrow(`Token ${token} isn't allowed`);
  });
});

describe("tokensToStrokes", () => {
  it.each(shared.drawings.map((drawing) => [drawing.prompt, drawing]))("gives %j's tokens the strokes Python's decode does", (_prompt, { tokens, strokes }) => {
    expect(tokensToStrokes(tokens)).toEqual(strokes);
  });

  it("gives a drawing's strokes so far, without an empty one after LIFT", () => {
    expect(tokensToStrokes([TOKEN.START, A, B, TOKEN.LIFT])).toEqual([[pointOf(A), pointOf(B)]]);
  });

  it("keeps a one-point stroke as a dot", () => {
    expect(tokensToStrokes([TOKEN.START, A, TOKEN.LIFT, B, TOKEN.END])).toEqual([[pointOf(A)], [pointOf(B)]]);
  });
});
