# Backend state machines

Anything in the backend that moves through steps or statuses is declared as a table, and every change goes through it.
This page lists each table, what moves it and the rules around it. The frontend's tables are in
[frontend/STATE_MACHINES.md](../frontend/STATE_MACHINES.md).

## The helper

[`drew/shared/state_machine.py`](drew/shared/state_machine.py)

```python
DOOR = create_machine(
    "door",
    initial="closed",
    states={
        "closed": {"open": "open", "lock": "locked"},
        "open": {"close": "closed"},
        "locked": {"unlock": ["closed", "locked"]},  # a list: the caller picks one
    },
)
```

| Method | Returns |
|---|---|
| `next(state, move, pick)` | The state the move leads to, or `None` if the move isn't allowed |
| `move(state, move, pick)` | The same, but raises a `TransitionError` instead of returning `None` |
| `can(state, move, pick)` | Whether the move is allowed |
| `sources(move)` | The states the move can start from |
| `targets(move)` | The states the move can lead to |
| `name`, `initial`, `states` | The table's name, starting state and state names |

- **List moves.** When the next state depends on data the table doesn't hold (a count, a score), the move lists the
  allowed states and the caller passes the one it chose as `pick`. A pick that isn't listed is refused.
- **Checked when built.** `create_machine` raises if a move leads to a state that isn't in the table, if the starting
  state is unknown, or if a state name isn't plain letters and underscores (so a name can go into SQL as it is).
- **Derived states.** When the state follows from data the code keeps anyway (hits in a window, a time), a function
  next to the table works it out (`quota_state`), and the code asks the table whether a move is allowed from it.

## Index

| Table | File | Stored in |
|---|---|---|
| [`QUOTA`](#rate-limit-quota) | [`drew/ratelimit.py`](drew/ratelimit.py) | Memory: each caller's hits in `RateLimiter.hits`, per process |
| [`SLOTS`](#model-slots-slots) | [`drew/drawer/slots.py`](drew/drawer/slots.py) | Memory: the drawings running in `ModelSlots.running`, per process |

## Rate limit (`QUOTA`)

How many drawings a caller has left in the sliding window (`DRAW_LIMIT_PER_MINUTE`, per minute).

```mermaid
stateDiagram-v2
  [*] --> open
  open --> full: hit
  full --> open: expire
```

> Not drawn, since it keeps the state: `hit` while open with hits left

| Move | Made by |
|---|---|
| `hit` | `RateLimiter.hit`, for every `/api/draw` and `/api/drawings` request; it picks `full` when the hit uses up the window |
| `expire` | Time: the caller's oldest hit leaves the window, which `hit` sees when it drops old hits before counting |

- **The state is derived.** `quota_state(hits, limit)` works it out from the hits left in the window; nothing stores it.
- **Refused hits.** `hit` isn't allowed from `full`, so the request gets a 429 with `Retry-After`: the seconds until
  the oldest hit leaves the window. A refused hit doesn't count.
- **Doesn't track:** forgetting idle callers (`forget_idle`, past `MAX_KEYS` callers), which only frees memory.

## Model slots (`SLOTS`)

How many drawings are running the model at once, against `DRAW_CONCURRENCY` (2 by default). It keeps a burst of
visitors from loading the model's memory several times over on the API's 512 MB.

```mermaid
stateDiagram-v2
  [*] --> idle
  idle --> busy: start
  idle --> full: start
  busy --> full: start
  busy --> idle: finish
  full --> busy: finish
  full --> idle: finish
```

> Not drawn, since they keep the state: `start` and `finish` while busy with slots on both sides

| Move | Made by |
|---|---|
| `start` | `ModelSlots.take`, before `/api/draw` runs the model; it picks `full` when the drawing takes the last slot |
| `finish` | `ModelSlots.release`, in `draw`'s `finally`, once the model's thread is done (even if the request was cancelled) |

- **The state is derived.** `slots_state(running, limit)` works it out from the drawings running; nothing stores it.
- **Refused starts.** `start` isn't allowed from `full`, so the request gets a 503 with the wait message and
  `Retry-After: 1`. There's no queue: the visitor sends the prompt again, as with a full `QUOTA`.
- **Refused finishes.** `finish` isn't allowed from `idle`: releasing a slot nobody took raises.
- **Doesn't track:** which request holds a slot, or how long it has run.

## Not tables

These look like they move through steps, but don't:

- **The request body limit** (`BodyLimit`) counts bytes as they arrive and refuses past `MAX_BODY_BYTES`: a count
  within one request, not a status.
- **A drawing request** runs top to bottom in one call (`draw` in `routes.py`): check the limit, take a slot, draw,
  give the slot back, answer, then save in the background. Nothing keeps where it got to beyond its slot (`SLOTS`).
- **Stored drawings** have no status column: a row is written once and never changes.
- **The model** loads once at startup (`lifespan`), after its weights are checked, and stays loaded.
- **A weights download** (`fetch` in `drew/drawer/weights.py`) runs top to bottom in one call during the build:
  download to a `.part` file, check the hash, rename. A failed one leaves nothing behind.
