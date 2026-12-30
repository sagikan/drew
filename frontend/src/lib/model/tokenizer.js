// A prompt keeps its first MAX_WORDS words; the encoder reads them padded with PAD_ID
export const MAX_WORDS = 24;
export const PAD_ID = 0;
// Anything but a letter or a number: Python's str.isalnum, which the model's training read prompts with
const NOT_A_WORD = /[^\p{L}\p{N}]/gu;

// Returns a prompt's first MAX_WORDS words, lowercase and without punctuation
export function tokenize(prompt) {
  return prompt.toLowerCase().replace(NOT_A_WORD, " ").split(" ").filter(Boolean).slice(0, MAX_WORDS);
}

// Reads vocab.txt, one word a line: each word's id is its line number, counted from 1 (0 is the padding)
export function parseVocab(text) {
  const words = text.split("\n");
  if (words.at(-1) === "") {
    words.pop();
  }

  return new Map(words.map((word, i) => [word, i + 1]));
}

// Returns the ids of a prompt's words, skipping those outside the vocabulary
export function encode(prompt, vocab) {
  return tokenize(prompt).filter((word) => vocab.has(word)).map((word) => vocab.get(word));
}

// Returns the ids padded to MAX_WORDS, as the encoder's 64-bit input
export function padIds(ids) {
  const padded = new BigInt64Array(MAX_WORDS).fill(BigInt(PAD_ID));
  ids.slice(0, MAX_WORDS).forEach((id, i) => {
    padded[i] = BigInt(id);
  });

  return padded;
}
