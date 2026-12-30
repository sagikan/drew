import { describe, expect, it, vi } from "vitest";
import { TOKEN, VOCAB_SIZE } from "../grammar";
import { SETTINGS, adjust, drawTokens, pick, softmax, topP } from "../sampler";
import { numbers, unpackLogits } from "./fixtures/recorded";
import shared from "./fixtures/sampling.json";

/* Written by training/drew_training/export/cases.py from the real 8-bit files: each drawing's logits a step (16-bit),
   the uniform numbers Python drew from, and the tokens it drew */
const DRAWINGS = shared.drawings.map((drawing) => [drawing.prompt, drawing]);
const LOG = (probabilities) => Float64Array.from(probabilities, Math.log);

// Returns a step function that answers with a drawing's recorded logits, and the tokens it was given
function replay(drawing) {
  const logits = unpackLogits(drawing);
  const given = [];
  const step = vi.fn(async (token) => {
    given.push(token);

    return logits[given.length - 1];
  });

  return { step, given };
}

// Returns the settings a recorded drawing was drawn with
function settingsOf({ settings }) {
  return { guidance: settings.guidance, temperature: settings.temperature, topP: settings.top_p };
}

describe("softmax", () => {
  it("gives probabilities that sum to 1, and none to minus infinity", () => {
    const probabilities = softmax(Float64Array.of(1, 2, -Infinity, 3));

    expect(probabilities.reduce((total, p) => total + p, 0)).toBeCloseTo(1, 15);
    expect(probabilities[2]).toBe(0);
    expect(probabilities[3]).toBeGreaterThan(probabilities[1]);
  });
});

describe("topP", () => {
  it("keeps the smallest set of tokens whose probabilities reach p", () => {
    expect([...topP(LOG([0.1, 0.5, 0.3, 0.1]), 0.7)]).toEqual([-Infinity, Math.log(0.5), Math.log(0.3), -Infinity]);
  });

  it("keeps the likeliest token even when it alone passes p", () => {
    expect([...topP(LOG([0.05, 0.9, 0.05]), 0.1)]).toEqual([-Infinity, Math.log(0.9), -Infinity]);
  });

  it("keeps every token tied with the last one kept", () => {
    expect([...topP(LOG([0.25, 0.25, 0.25, 0.25]), 0.3)].filter(Number.isFinite)).toHaveLength(4);
  });
});

describe("adjust", () => {
  it("guides from the empty prompt's logits toward the prompt's, then divides by the temperature", () => {
    const logits = adjust(Float32Array.of(1, 3), Float32Array.of(2, 1), Uint8Array.of(1, 1), { guidance: 2, temperature: 0.5, topP: 1 });

    expect([...logits]).toEqual([0, 10]);
  });

  it("refuses the tokens the mask leaves out", () => {
    const logits = adjust(Float32Array.of(5, 1, 1), Float32Array.of(5, 1, 1), Uint8Array.of(0, 1, 1), SETTINGS);

    expect(logits[0]).toBe(-Infinity);
  });
});

describe("pick", () => {
  it.each([
    [0, 1],
    [0.049, 1],
    [0.051, 2],
    [0.549, 2],
    [0.551, 3],
    [0.99, 3]
  ])("lands %f on token %i, the first whose cumulative probability passes it", (uniform, token) => {
    expect(pick(LOG([0, 0.05, 0.5, 0.45]), uniform)).toBe(token);
  });

  it("never picks a token without probability", () => {
    expect([0, 0.5, 1 - 1e-17].map((uniform) => pick(Float64Array.of(0, 0, -Infinity, -Infinity), uniform))).toEqual([0, 1, 1]);
  });
});

describe("drawTokens", () => {
  it.each(DRAWINGS)("draws %j the tokens Python drew from the same logits and numbers", async (_prompt, drawing) => {
    const { step } = replay(drawing);
    const tokens = await drawTokens({ step, settings: settingsOf(drawing), random: numbers(drawing.uniforms), maxTokens: drawing.max_tokens });

    expect(tokens).toEqual(drawing.tokens);
  });

  it("runs the model on START, then on each token but END", async () => {
    const [, drawing] = DRAWINGS[0];
    const { step, given } = replay(drawing);
    await drawTokens({ step, settings: settingsOf(drawing), random: numbers(drawing.uniforms) });

    expect(given).toEqual(drawing.tokens.slice(0, -1));
  });

  it("tells the listener each token with the tokens so far", async () => {
    const [, drawing] = DRAWINGS[0];
    const onToken = vi.fn();
    await drawTokens({ step: replay(drawing).step, settings: settingsOf(drawing), random: numbers(drawing.uniforms), onToken });

    expect(onToken).toHaveBeenCalledTimes(drawing.tokens.length - 1);
    expect(onToken).toHaveBeenLastCalledWith(TOKEN.END, drawing.tokens);
  });

  it("stops between tokens once the signal aborts", async () => {
    const controller = new AbortController();
    const logits = { conditional: new Float32Array(VOCAB_SIZE), unconditional: new Float32Array(VOCAB_SIZE) };
    const step = vi.fn(async () => {
      controller.abort();

      return logits;
    });
    const drawing = drawTokens({ step, signal: controller.signal });

    await expect(drawing).rejects.toMatchObject({ name: "AbortError" });
    expect(step).toHaveBeenCalledTimes(1);
  });

  it("draws a valid drawing from any logits", async () => {
    const logits = { conditional: Float32Array.from({ length: VOCAB_SIZE }, (_, i) => (i === TOKEN.END ? -5 : i % 7)), unconditional: new Float32Array(VOCAB_SIZE) };
    const tokens = await drawTokens({ step: async () => logits, random: numbers(Array(200).fill(0.5)) });

    expect(tokens[0]).toBe(TOKEN.START);
    expect(tokens.at(-1)).toBe(TOKEN.END);
    expect(tokens.length).toBeLessThanOrEqual(128);
    expect(tokens).not.toContain(TOKEN.PAD);
  });
});
