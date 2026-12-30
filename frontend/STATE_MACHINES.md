# Frontend state machines

Anything on the page that moves through steps is declared as a table, and the code changes it only through the table.
This page lists each table, what moves it and what the page shows in each state. The backend's tables are in
[backend/STATE_MACHINES.md](../backend/STATE_MACHINES.md).

## The helper and the hook

[`lib/stateMachine.js`](src/lib/stateMachine.js) builds a table the same way the backend's helper does:

```js
export const LIGHT = createMachine("light", {
  initial: "off",
  states: {
    off: { switchOn: ["dim", "bright"] },     // a list: the caller picks one
    dim: { switchOff: "off" },
    bright: { switchOff: "off" }
  }
});
```

| Function | Returns |
|---|---|
| `next(state, move, pick)` | The state the move leads to, or `null` if the move isn't allowed |
| `follow(state, move, pick)` | The same, but the unchanged state when the move isn't allowed, with a warning in development |
| `can(state, move, pick)` | Whether the move is allowed |
| `sources(move)` | The states the move can start from |
| `name`, `initial`, `states` | The table's name, starting state and state names |

It throws when it's built if a move leads to an unknown state or the starting state is unknown.

[`hooks/useMachine.js`](src/hooks/useMachine.js) keeps a table's state in a component:

```jsx
const [light, sendLight] = useMachine(LIGHT); // or useMachine(LIGHT, "dim") to start elsewhere

sendLight("switchOn", "bright");              // pick for a list move
sendLight("switchOff");
```

Code outside React (the canvas renderer) keeps the state in a variable and moves it with `follow`:
`pen = PEN.follow(pen, "finish")`.

- **Disallowed moves.** A move the table doesn't allow is ignored: the state stays the same. In development it also
  logs `light: "switchOff" isn't allowed from "off"`. A warning like that in the console means the code and the table
  disagree.
- **Stable `send`.** `send` is the same function on every render, so it can go in hook dependency lists without
  re-running anything.
- **Data lives outside.** A table holds only the state name. Data that goes with a state (the drawing, the error
  message) is kept in ordinary state next to it, and the state decides whether it shows.

## Index

| Table | File | Used in |
|---|---|---|
| [`DRAWING`](#a-prompts-trip-to-drew-drawing) | [`lib/drawingMachines.js`](src/lib/drawingMachines.js) | `App.jsx` |
| [`PEN`](#the-pen-on-the-canvas-pen) | [`lib/drawingMachines.js`](src/lib/drawingMachines.js) | `lib/renderer.js` |
| [`TOKENS`](#a-drawings-tokens-tokens) | [`lib/model/grammar.js`](src/lib/model/grammar.js) | `allowed` and `advance`, in the model's worker |

## A prompt's trip to Drew (`DRAWING`)

```mermaid
stateDiagram-v2
  [*] --> empty
  empty --> thinking: ask
  thinking --> drawing: draw
  thinking --> failed: fail
  thinking --> empty: stop
  drawing --> drawn: finish
  drawing --> failed: fail
  drawing --> empty: stop
  drawn --> thinking: ask
  failed --> thinking: ask
```

> Not drawn, since it keeps the state: `draw` while drawing

| Move | Made by |
|---|---|
| `ask` | `handleSubmit` in `App.jsx`, when the prompt box sends a prompt |
| `draw` | `show` in `handleSubmit`, each time the model's worker sends the strokes so far (kept in `drawing`, with its prompt in `label`): the first ends the thinking, and later ones keep the state |
| `finish` | `handleSubmit`, once the worker sends the finished drawing; the page then hands it to the API to keep (`keepDrawing`) |
| `fail` | `handleSubmit`, when the model's files can't load, the browser can't run them, or the drawing breaks (the message is kept in `error`) |
| `stop` | `handleSubmit`, when the drawing is cancelled: the stop button or Escape (`handleStop`) aborts it, and the worker stops between tokens |

| State | The grid | The prompt box |
|---|---|---|
| `empty` | Dots only | Sends; the button draws |
| `thinking` | Dots only, with the ripple (the first drawing also downloads and opens the model) | Sends nothing: the button (and Escape) stops |
| `drawing` | The strokes so far, drawn by the pen as they come | Sends nothing: the button (and Escape) stops |
| `drawn` | The drawing, drawn by the pen | Sends; the button draws |
| `failed` | Dots only | Shows the error above the box; sends |

- **No second drawing.** `ask` isn't allowed from `thinking` or `drawing`, and the prompt box doesn't send while Drew
  is busy, so one drawing is under way at most.
- **Doesn't track:** the prompt as typed (`PromptBox`); the `AbortController` of the drawing under way
  (`requestRef`), which only lives as long as `thinking` and `drawing` do; the drawing's `id` (`drawingsRef`), which
  only tells the renderer that new strokes belong to the drawing it's already inking.

## The pen on the canvas (`PEN`)

```mermaid
stateDiagram-v2
  [*] --> empty
  empty --> inking: draw
  inking --> inked: finish
  inking --> empty: clear
  inked --> empty: clear
```

> Not drawn, since it keeps the state: `clear` while empty

| Move | Made by |
|---|---|
| `draw` | `setDrawing` in `renderer.js`, given a new drawing with strokes (another `id`) |
| `clear` | `setDrawing`, given no drawing (`DotGrid` passes none unless `DRAWING` is `drawing` or `drawn`) |
| `finish` | `movePen`, once the drawing is done (`done` isn't `false`) and the pen has reached its last point; straight away when the visitor asks for less motion |

- **`inking`.** Each frame moves the pen on (`movePen`: 30 grid units a second, held to 0.6 to 3.2 seconds over the
  strokes so far, never past the last point), draws the strokes that far (`partialDrawing`), and asks for another
  frame. The same drawing again with more strokes keeps the pen where it is.
- **`inked`.** Every stroke shows in full, and frames stop unless the ripple still runs.
- **Only from empty.** A new drawing starts only on a cleared grid, which `DRAWING` guarantees: asking again clears the
  grid before the next drawing arrives.
- **Doesn't track:** the thinking ripple, which follows `DRAWING`'s `thinking` (the `busy` prop) and only holds its
  start time; how far the pen has got (`inked`) and when it last moved, a distance and a time worked out each frame;
  the animation frame handle; the layout and theme colors, which are view state.

## A drawing's tokens (`TOKENS`)

The grammar the model's tokens follow, the same as `allowed` and `advance` in
`training/drew_training/model/sampler.py`. It lives with the model's code in the worker, not in a component.

```mermaid
stateDiagram-v2
  [*] --> start
  start --> point: point
  point --> point: point
  point --> lift: lift
  point --> end: end
  lift --> point: point
```

| Move | Made by |
|---|---|
| `point`, `lift`, `end` | `advance` in `grammar.js`, for each token the sampling loop (`drawTokens`) picks: a grid point, LIFT or END (`moveOf`) |

- **The limits.** `allowed` asks the table which moves the state allows, then narrows them by counts the pen keeps
  anyway: no token past `MAX_TOKENS` (only END on the last), no LIFT where no stroke could follow it or once there
  are `MAX_STROKES`, no point once the stroke has `MAX_POINTS`, and never the same point twice in a row.
- **Refused tokens.** `advance` throws on a token `allowed` refuses; the loop only picks allowed ones, so it never
  does.
- **Doesn't track:** the token, stroke and point counts (`length`, `strokes`, `points`), which only narrow the
  table's moves; the last token, which only rules out repeating a point.

## Not tables

These look like they move through steps, but don't:

- **The prompt's count** shows in the last 50 characters and turns red at the limit: worked out from the text's
  length on every render.
- **The send button** draws or stops depending on `DRAWING` (`busy`): derived, not stored.
- **The theme** follows the system's `prefers-color-scheme`; the renderer repaints when it flips.
- **The model's files** load once: `createDrawer` keeps the load's promise, and drops it when the load fails so the
  next drawing tries again. Loading, loaded and failed are the promise's own, not a status kept beside it.
- **The worker's drawings** (`createBrowserDrawer`, `serveDrawer`) are kept by id only while they're under way: an
  entry is added when the page asks and removed when the drawing ends, fails or stops. `DRAWING` is the lifecycle.
