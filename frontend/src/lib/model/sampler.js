import { MAX_TOKENS, TOKEN, advance, allowed, startPen } from "./grammar";

// How the loop adjusts the model's logits before it draws each token: the settings Drew was evaluated with
export const SETTINGS = { guidance: 2, temperature: 0.6, topP: 0.8 };

// Returns the probabilities of logits, worked out as PyTorch does: exponents from the largest, times one over their sum
export function softmax(logits) {
  const probabilities = new Float64Array(logits.length);
  let largest = -Infinity;
  let total = 0;
  for (const logit of logits) {
    largest = Math.max(largest, logit);
  }

  for (let i = 0; i < logits.length; i++) {
    probabilities[i] = Math.exp(logits[i] - largest);
    total += probabilities[i];
  }

  const scale = 1 / total;
  for (let i = 0; i < logits.length; i++) {
    probabilities[i] *= scale;
  }

  return probabilities;
}

// Sets every token outside the smallest set whose probabilities reach p to minus infinity, in place
export function topP(logits, p) {
  const sorted = Float64Array.from(logits).sort().reverse();
  const probabilities = softmax(sorted);
  let cumulative = 0;
  let kept = 0;
  for (const probability of probabilities) {
    cumulative += probability;
    kept += cumulative - probability < p ? 1 : 0;
  }

  const cutoff = sorted[Math.max(kept, 1) - 1];
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] < cutoff) {
      logits[i] = -Infinity;
    }
  }

  return logits;
}

// Returns the next token's logits after guidance, the grammar's mask, temperature and top-p, in that order
export function adjust(conditional, unconditional, mask, { guidance, temperature, topP: p }) {
  const logits = new Float64Array(conditional.length);
  for (let i = 0; i < logits.length; i++) {
    // From the empty prompt's logits toward the prompt's, past them above a guidance of 1
    const guided = unconditional[i] + guidance * (conditional[i] - unconditional[i]);

    logits[i] = mask[i] ? guided / temperature : -Infinity;
  }

  return topP(logits, p);
}

// Returns the token a uniform number in [0, 1) lands on: the first whose cumulative probability passes it
export function pick(logits, uniform) {
  const probabilities = softmax(logits);
  let last = 0;
  let cumulative = 0;
  for (let i = 0; i < probabilities.length; i++) {
    if (probabilities[i] > 0) {
      last = i;
    }
  }

  for (let i = 0; i < last; i++) {
    cumulative += probabilities[i];

    if (cumulative > uniform) {
      return i;
    }
  }

  // Should rounding leave the total a hair under the number, the last token with any probability
  return last;
}

/* Draws one drawing's tokens. `step(token)` runs the model on the next token and resolves to the logits after it,
   for the prompt and for the empty prompt; `random` gives a uniform number a token; `onToken` hears each one */
export async function drawTokens({ step, settings = SETTINGS, random = Math.random, maxTokens = MAX_TOKENS, onToken, signal }) {
  const tokens = [TOKEN.START];
  let pen = startPen();
  let logits = await step(TOKEN.START);
  while (pen.state !== "end") {
    signal?.throwIfAborted();

    const token = pick(adjust(logits.conditional, logits.unconditional, allowed(pen, maxTokens), settings), random());

    pen = advance(pen, token, maxTokens);
    tokens.push(token);
    onToken?.(token, tokens);

    if (pen.state !== "end") {
      logits = await step(token);
    }
  }

  return tokens;
}
