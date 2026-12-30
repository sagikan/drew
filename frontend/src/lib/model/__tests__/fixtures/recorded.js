import { VOCAB_SIZE } from "../../grammar";

// Returns a 16-bit float's value from its bits
function half(bits) {
  const sign = bits >> 15 ? -1 : 1;
  const exponent = (bits >> 10) & 31;
  const fraction = bits & 1023;

  if (exponent === 0) {
    return sign * fraction * 2 ** -24;
  }

  if (exponent === 31) {
    return fraction ? NaN : sign * Infinity;
  }

  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

// Returns a drawing's recorded logits (base64, 16-bit, a prompt's then the empty prompt's a step) as one pair a step
export function unpackLogits({ logits, steps }) {
  const view = new DataView(Uint8Array.from(atob(logits), (char) => char.charCodeAt(0)).buffer);
  const values = Float32Array.from({ length: steps * 2 * VOCAB_SIZE }, (_, i) => half(view.getUint16(i * 2, true)));

  return Array.from({ length: steps }, (_, step) => ({
    conditional: values.subarray(2 * step * VOCAB_SIZE, (2 * step + 1) * VOCAB_SIZE),
    unconditional: values.subarray((2 * step + 1) * VOCAB_SIZE, (2 * step + 2) * VOCAB_SIZE)
  }));
}

// Returns a random function that gives the numbers in order
export function numbers(values) {
  const queue = [...values];

  return () => queue.shift();
}
