import { describe, expect, it } from "vitest";
import { clamp, drawingLength, firstDot, layoutGrid, partialDrawing, strokeLength, toScreen } from "../grid";

const STROKES = [[[0, 0], [4, 0]], [[0, 2], [0, 6]]];

describe("clamp", () => {
  it.each([
    [-3, 0],
    [5, 5],
    [12, 10]
  ])("keeps %i between 0 and 10 as %i", (value, expected) => {
    expect(clamp(value, 0, 10)).toBe(expected);
  });
});

describe("layoutGrid", () => {
  it("centers the grid across and keeps it above the prompt box", () => {
    const layout = layoutGrid(1440, 900, 32);

    expect(layout.spacing).toBe(24);
    expect(layout.span).toBe(24 * 31);
    expect(layout.originX * 2 + layout.span).toBe(1440);
    expect(layout.originY + layout.span).toBeLessThanOrEqual(900 - 112);
  });

  it.each([
    [4000, 4000, 28],
    [200, 300, 8]
  ])("keeps the spacing on a %i×%i screen within its bounds", (width, height, spacing) => {
    expect(layoutGrid(width, height, 32).spacing).toBe(spacing);
  });
});

describe("firstDot", () => {
  it.each([
    [100, 4],
    [-10, 14],
    [0, 0]
  ])("finds the first dot in line with origin %i at %i", (origin, expected) => {
    expect(firstDot(origin, 24)).toBe(expected);
  });
});

describe("toScreen", () => {
  it("maps grid points onto the dots", () => {
    expect(toScreen([2, 3], { originX: 10, originY: 20, spacing: 5 })).toEqual([20, 35]);
  });
});

describe("strokeLength", () => {
  it("adds up the segments in grid units", () => {
    expect(strokeLength([[0, 0], [3, 4], [3, 6]])).toBe(7);
  });

  it("measures a single dot as zero", () => {
    expect(strokeLength([[1, 1]])).toBe(0);
  });
});

describe("drawingLength", () => {
  it("adds up every stroke", () => {
    expect(drawingLength(STROKES)).toBe(8);
  });
});

describe("partialDrawing", () => {
  it.each([
    [2, [[[0, 0], [2, 0]]]],
    [6, [[[0, 0], [4, 0]], [[0, 2], [0, 4]]]]
  ])("cuts the strokes %i units in", (length, expected) => {
    expect(partialDrawing(STROKES, length)).toEqual(expected);
  });

  it("returns every stroke at full length", () => {
    expect(partialDrawing(STROKES, 8)).toEqual(STROKES);
  });

  it("returns nothing at zero", () => {
    expect(partialDrawing(STROKES, 0)).toEqual([]);
  });

  it("keeps single dots", () => {
    expect(partialDrawing([[[3, 3]]], 1)).toEqual([[[3, 3]]]);
  });

  it("shows a dot the moment the pen gets to it", () => {
    expect(partialDrawing([[[0, 0], [2, 0]], [[5, 5]], [[1, 1], [1, 3]]], 2)).toEqual([[[0, 0], [2, 0]], [[5, 5]]]);
  });
});
