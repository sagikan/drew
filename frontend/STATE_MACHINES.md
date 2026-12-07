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

## A prompt's trip to Drew (`DRAWING`)

```mermaid
stateDiagram-v2
  [*] --> empty
  empty --> thinking: ask
  thinking --> drawn: draw
  thinking --> failed: fail
  thinking --> empty: stop
  drawn --> thinking: ask
  failed --> thinking: ask
```

| Move | Made by |
|---|---|
| `ask` | `handleSubmit` in `App.jsx`, when the prompt box sends a prompt |
| `draw` | `handleSubmit`, once the API answers with a drawing (kept in `drawing`, with its prompt in `label`) |
| `fail` | `handleSubmit`, when the API answers with an error or can't be reached (the message is kept in `error`) |
| `stop` | `handleSubmit`, when the request is cancelled: the stop button or Escape (`handleStop`) aborts it |

| State | The grid | The prompt box |
|---|---|---|
| `empty` | Dots only | Sends; the button draws |
| `thinking` | Dots only, with the ripple | Sends nothing: the button (and Escape) stops the request |
| `drawn` | The drawing, drawn by the pen | Sends; the button draws |
| `failed` | Dots only | Shows the error above the box; sends |

- **No second request.** `ask` isn't allowed from `thinking`, and the prompt box doesn't send while Drew is thinking,
  so one request is under way at most.
- **Doesn't track:** the prompt as typed (`PromptBox`), and the `AbortController` of the request under way
  (`requestRef`), which only lives as long as `thinking` does.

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
| `draw` | `setDrawing` in `renderer.js`, given a drawing with strokes |
| `clear` | `setDrawing`, given no drawing (`DotGrid` passes none unless `DRAWING` is `drawn`) |
| `finish` | `paint`, once the pen's time is up (`inkDuration`, from the drawing's length), or straight away when the visitor asks for less motion |

- **`inking`.** Each frame draws the strokes as far as the pen has got (`partialDrawing`), and asks for another frame.
- **`inked`.** Every stroke shows in full, and frames stop unless the ripple still runs.
- **Only from empty.** A new drawing starts only on a cleared grid, which `DRAWING` guarantees: asking again clears the
  grid before the next drawing arrives.
- **Doesn't track:** the thinking ripple, which follows `DRAWING`'s `thinking` (the `busy` prop) and only holds its
  start time; the animation frame handle; the layout and theme colors, which are view state.

## Not tables

These look like they move through steps, but don't:

- **The prompt's count** shows in the last 50 characters and turns red at the limit: worked out from the text's
  length on every render.
- **The send button** draws or stops depending on `DRAWING` (`busy`): derived, not stored.
- **The theme** follows the system's `prefers-color-scheme`; the renderer repaints when it flips.
