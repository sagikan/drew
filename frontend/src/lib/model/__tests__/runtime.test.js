import { describe, expect, it, vi } from "vitest";
import { openModel } from "../runtime";
import { MAX_WORDS } from "../tokenizer";

const HEADS = 2;
const HEAD_WIDTH = 3;
const WIDTH = 6;
const VOCAB = 5;
const PAST = ["past_keys_0", "past_values_0", "past_keys_1", "past_values_1"];
const FILES = { encoder: Uint8Array.of(1), decoder: Uint8Array.of(2), vocab: "the\ncat\n" };

// A tensor as ONNX Runtime holds one: its type, flat data and shape
class Tensor {
  // Keeps the tensor's parts
  constructor(type, data, dims) {
    Object.assign(this, { type, data, dims });
  }
}

/* A fake ONNX Runtime: the encoder answers with a fixed prefix; the decoder answers each run with logits that count
   its runs and tokens, and present keys and values tagged with the run */
function fakeOrt() {
  const runs = { encoder: [], decoder: [] };
  const prefix = new Tensor("float32", new Float32Array(2 * MAX_WORDS * WIDTH), [2, MAX_WORDS, WIDTH]);
  const real = new Tensor("bool", new Uint8Array(2 * MAX_WORDS), [2, MAX_WORDS]);
  const encoder = { run: vi.fn(async (feeds) => runs.encoder.push(feeds) && { prefix, real }) };
  const decoder = {
    inputNames: ["prefix", "real", "tokens", ...PAST],
    inputMetadata: [
      { name: "prefix", shape: ["batch", "prefix_slots", WIDTH] },
      ...PAST.map((name) => ({ name, shape: ["batch", HEADS, "past", HEAD_WIDTH] }))
    ],
    run: vi.fn(async (feeds) => {
      const run = runs.decoder.push(feeds);
      const length = feeds.tokens.dims[1];
      const logits = Float32Array.from({ length: 2 * length * VOCAB }, (_, i) => run * 1000 + i);
      const present = Object.fromEntries(PAST.map((name) => [name.replace("past_", "present_"), { run, name }]));

      return { logits: new Tensor("float32", logits, [2, length, VOCAB]), ...present };
    })
  };
  const create = vi.fn(async (bytes) => (bytes === FILES.encoder ? encoder : decoder));

  return { ort: { Tensor, InferenceSession: { create } }, runs, prefix, real, create };
}

describe("openModel", () => {
  it("opens both files with WebAssembly, and reads the vocabulary", async () => {
    const { ort, create } = fakeOrt();
    const model = await openModel(FILES, ort);

    expect(create.mock.calls.map(([bytes, options]) => [bytes, options.executionProviders])).toEqual([[FILES.encoder, ["wasm"]], [FILES.decoder, ["wasm"]]]);
    expect(model.vocab).toEqual(new Map([["the", 1], ["cat", 2]]));
  });

  it("encodes the prompt's ids and the empty prompt's, padded", async () => {
    const { ort, runs, prefix, real } = fakeOrt();
    const model = await openModel(FILES, ort);
    const encoded = await model.encode([4, 9]);
    const { ids } = runs.encoder[0];

    expect(encoded).toEqual({ prefix, real });
    expect(ids.dims).toEqual([2, MAX_WORDS]);
    expect([...ids.data]).toEqual([4n, 9n, ...Array(2 * MAX_WORDS - 2).fill(0n)]);
  });

  it("reads the prompt on the first step, with an empty cache of the file's shape", async () => {
    const { ort, runs, prefix, real } = fakeOrt();
    const model = await openModel(FILES, ort);
    await model.createStep({ prefix, real })(1);
    const feeds = runs.decoder[0];

    expect(feeds.prefix).toBe(prefix);
    expect(feeds.real).toBe(real);
    expect(feeds.tokens).toMatchObject({ type: "int64", data: BigInt64Array.of(1n, 1n), dims: [2, 1] });
    expect(PAST.map((name) => feeds[name].dims)).toEqual(PAST.map(() => [2, HEADS, 0, HEAD_WIDTH]));
  });

  it("gives later steps only the new token, with the cache the last step left", async () => {
    const { ort, runs, prefix, real } = fakeOrt();
    const model = await openModel(FILES, ort);
    const step = model.createStep({ prefix, real });
    await step(1);
    await step(7);
    const feeds = runs.decoder[1];

    expect(feeds.prefix.dims).toEqual([2, 0, WIDTH]);
    expect(feeds.real).toBe(real);
    expect([...feeds.tokens.data]).toEqual([7n, 7n]);
    expect(PAST.map((name) => feeds[name])).toEqual(PAST.map((name) => ({ run: 1, name })));
  });

  it("answers with the logits after the last token, for the prompt and for the empty prompt", async () => {
    const { ort, prefix, real } = fakeOrt();
    const model = await openModel(FILES, ort);
    const logits = await model.createStep({ prefix, real })(1);

    expect([...logits.conditional]).toEqual([1000, 1001, 1002, 1003, 1004]);
    expect([...logits.unconditional]).toEqual([1005, 1006, 1007, 1008, 1009]);
  });
});
