import { describe, expect, it } from "vitest";
import { MAX_WORDS, PAD_ID, encode, padIds, parseVocab, tokenize } from "../tokenizer";
import shared from "./fixtures/tokenizer.json";

// Written by training/drew_training/export/cases.py from the real vocabulary: what Python's tokenizer made of each prompt
const CASES = shared.cases.map((item) => [item.prompt, item]);
const VOCAB = new Map(Object.entries(shared.vocab));

describe("tokenize", () => {
  it.each(CASES)("splits %j into the words Python does", (prompt, { words }) => {
    expect(tokenize(prompt)).toEqual(words);
  });

  it("keeps the first MAX_WORDS words", () => {
    const words = tokenize(Array.from({ length: MAX_WORDS + 5 }, (_, i) => `w${i}`).join(" "));

    expect(words).toHaveLength(MAX_WORDS);
    expect(words.at(-1)).toBe(`w${MAX_WORDS - 1}`);
  });
});

describe("parseVocab", () => {
  it("numbers each line's word from 1", () => {
    expect(parseVocab("the\ncat\n")).toEqual(new Map([["the", 1], ["cat", 2]]));
  });

  it("reads a file without a final newline", () => {
    expect(parseVocab("the\ncat")).toEqual(new Map([["the", 1], ["cat", 2]]));
  });
});

describe("encode", () => {
  it.each(CASES)("gives %j the ids Python does", (prompt, { ids }) => {
    expect(encode(prompt, VOCAB)).toEqual(ids);
  });

  it("skips words outside the vocabulary", () => {
    expect(encode("the zebra cat", new Map([["the", 1], ["cat", 2]]))).toEqual([1, 2]);
  });
});

describe("padIds", () => {
  it("pads the ids to MAX_WORDS, as 64-bit integers", () => {
    const padded = padIds([5, 7]);

    expect(padded).toBeInstanceOf(BigInt64Array);
    expect([...padded]).toEqual([5n, 7n, ...Array(MAX_WORDS - 2).fill(BigInt(PAD_ID))]);
  });

  it("keeps at most MAX_WORDS ids", () => {
    expect(padIds(Array.from({ length: MAX_WORDS + 3 }, (_, i) => i + 1))).toHaveLength(MAX_WORDS);
  });
});
