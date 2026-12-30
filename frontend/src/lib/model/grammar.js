import { createMachine } from "../stateMachine";

// The tokens that aren't grid points, numbered before the first point (Python's SpecialToken)
export const TOKEN = { PAD: 0, START: 1, LIFT: 2, END: 3 };
const SPECIAL_TOKENS = 4;
// The model draws on a 32 × 32 grid; its limits match the API's Drawing
export const MODEL_GRID_SIZE = 32;
export const VOCAB_SIZE = SPECIAL_TOKENS + MODEL_GRID_SIZE * MODEL_GRID_SIZE;
export const MAX_TOKENS = 128;
export const MAX_STROKES = 64;
export const MAX_POINTS = 256;

/* What one drawing's tokens may do next: START and LIFT lead to a point, and a point to another point, LIFT or END.
   The limits on tokens, strokes and points narrow these moves further (allowed) */
export const TOKENS = createMachine("tokens", {
  initial: "start",
  states: {
    start: { point: "point" },
    point: { point: "point", lift: "lift", end: "end" },
    lift: { point: "point" },
    end: {}
  }
});

// Returns the token for a grid point: its position read row by row, after the special tokens
export function pointId([x, y]) {
  return SPECIAL_TOKENS + MODEL_GRID_SIZE * y + x;
}

// Returns the grid point a point token stands for
export function pointOf(token) {
  const index = token - SPECIAL_TOKENS;

  return [index % MODEL_GRID_SIZE, Math.floor(index / MODEL_GRID_SIZE)];
}

// Returns the TOKENS move a token makes, or null for one that never follows another (PAD, START)
export function moveOf(token) {
  if (token === TOKEN.LIFT) {
    return "lift";
  }

  if (token === TOKEN.END) {
    return "end";
  }

  return token >= SPECIAL_TOKENS && token < VOCAB_SIZE ? "point" : null;
}

// Returns the pen of a new drawing: its tokens so far are START
export function startPen() {
  return { state: TOKENS.initial, last: TOKEN.START, length: 1, strokes: 0, points: 0 };
}

// Returns a mask over the vocabulary, 1 for each token the grammar and Drew's limits allow next
export function allowed(pen, maxTokens = MAX_TOKENS) {
  const mask = new Uint8Array(VOCAB_SIZE);
  if (pen.state === "end" || pen.length >= maxTokens) {
    return mask;
  }

  if (pen.length === maxTokens - 1) {
    mask[TOKEN.END] = 1;

    return mask;
  }

  if (TOKENS.can(pen.state, "point") && !(pen.state === "point" && pen.points === MAX_POINTS)) {
    mask.fill(1, SPECIAL_TOKENS);

    if (pen.state === "point") {
      mask[pen.last] = 0;
    }
  }

  if (TOKENS.can(pen.state, "lift") && pen.length < maxTokens - 2 && pen.strokes < MAX_STROKES) {
    mask[TOKEN.LIFT] = 1;
  }

  if (TOKENS.can(pen.state, "end")) {
    mask[TOKEN.END] = 1;
  }

  return mask;
}

// Returns the pen after one more token, or throws for a token allowed would refuse
export function advance(pen, token, maxTokens = MAX_TOKENS) {
  if (!allowed(pen, maxTokens)[token]) {
    throw new Error(`Token ${token} isn't allowed after token ${pen.last}.`);
  }

  const move = moveOf(token);
  const starts = move === "point" && pen.state !== "point";
  const points = move === "point" ? (starts ? 0 : pen.points) + 1 : pen.points;

  return {
    state: TOKENS.next(pen.state, move),
    last: token,
    length: pen.length + 1,
    strokes: starts ? pen.strokes + 1 : pen.strokes,
    points
  };
}

// Returns the strokes a drawing's tokens so far stand for: points join the current stroke, and LIFT ends it
export function tokensToStrokes(tokens) {
  const strokes = [];
  let lifted = true;
  for (const token of tokens) {
    if (token === TOKEN.LIFT) {
      lifted = true;
    } else if (moveOf(token) === "point") {
      if (lifted) {
        strokes.push([]);
        lifted = false;
      }

      strokes.at(-1).push(pointOf(token));
    }
  }

  return strokes;
}
