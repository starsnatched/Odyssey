# Odyssey

A realtime video game playing agent. It streams your screen to Gemini over a
persistent WebSocket and drives a **virtual Xbox 360 controller** — video in and
controller out, both flowing continuously and neither waiting on the other.

Built on the [Gemini Robotics](https://ai.google.dev/gemini-api/docs/robotics-overview)
models, which exist for exactly this shape of problem: a model that looks at a
live camera feed and calls functions on a machine that is already moving.

---

## The problem, and the shape of the answer

A model round trip takes a few hundred milliseconds. A game samples its
controller 60 to 120 times a second. You cannot close that gap by asking the
model what buttons to press each frame — by the time the answer arrives, the
frame it described is long gone.

So Odyssey splits the agent in half, the same way Gemini Robotics splits an
orchestrator from an action model:

```
   capture thread            60 Hz   ── grabs frames, never blocks
        │
        │ latest-frame-wins slot (a slow reader skips frames; it never queues them)
        ▼
   ┌─────────────────────── Gemini Live session (one WebSocket) ────────────────┐
   │  uplink task     ~2 Hz   ships a JPEG. Never waits for a reply.            │
   │  pacer task      ~2 Hz   asks for a decision, one turn at a time.          │
   │  downlink task   async   applies tool calls the instant they land.         │
   └───────────────────────────────────┬───────────────────────────────────────┘
                                       │ intents (durative, expiring)
                                       ▼
   control loop             125 Hz  ── renders intents into stick positions
        │
        ▼
   virtual Xbox pad (ViGEmBus)  ──►  the game
```

The model never says "press A". It says *"move north-east at 80% for 600 ms"* or
*"aim at the point (y=310, x=740)"*, and a deterministic local loop holds the
sticks and hits the timings. That local loop is what actually plays the game;
the model decides what playing it should mean.

**Every intent expires.** If the model stalls, disconnects, or falls behind, the
controller decays to neutral within about a second instead of leaving your
character sprinting into a wall. This is the single most important property in
the system, and it is [tested](tests/test_control.py).

### What makes it full duplex

The *streams* are independent — that's the part that matters. Frames keep
uploading while the model is mid-thought, and the controller keeps executing
the last intent regardless of what the session is doing. Neither is gated on the
other.

What it is **not**: the model does pause for each tool result. Robotics-over-Live
supports blocking function calls only — *"Only blocking function calls are
supported when using the Live API for robotics."* That costs nothing here,
because every handler is bookkeeping against the intent bus and returns in
microseconds; there's no game round trip to wait on. It's arguably better than
the alternative: within a single turn the model keeps issuing calls as each ack
lands, so actions stream out continuously instead of arriving in one burst.

One setting does real work: `TurnCoverage.TURN_INCLUDES_ALL_INPUT`. Without it,
streamed video outside an "activity" window can be ignored — and for a
video-only agent, that's everything.

### Latency

Reaction time is the binding constraint on everything this agent can do, so
every stage was measured rather than guessed. Screen-to-controller, end to end:

| Stage | Before | After | How |
|---|---|---|---|
| Capture staleness | 106 ms | **21 ms** | faster keepalive republish |
| JPEG encode | 3.9 ms | **~2 ms** | smaller long edge |
| Frame age when the model decides | up to **1000 ms** | ~0 | pull a fresh frame *immediately before* opening each turn |
| Turn trigger → first tool call | 2990 ms | **620 ms** | `thinking=minimal` |
| Smoothing settle | 90 ms | **50 ms** | shorter filter time constant |
| Tool call → controller | <1 ms | <1 ms | dispatch is bookkeeping; the 125 Hz loop picks it up next tick |

Measured end-to-end reaction in a live session — from the moment pixels existed
on screen to the controller acting on them — bottomed out at **583 ms**.

The single biggest win was config, not code. These two settings differ by
**4.8×** on time-to-first-tool-call, measured over three trials each on an
identical frame:

```
thinking=minimal  media_resolution=low     620 ms
thinking=low      media_resolution=low    1450 ms
thinking=low      media_resolution=medium 2990 ms
```

`thinking` is the dominant term. `media_resolution` is not, once thinking is
minimal — medium costs ~1.5 s at `thinking=low` but only ~30 ms at `minimal`,
so the extra detail is worth taking. Frames are sent at 1024 px for the same
reason: 640→1280 measured ~30 ms.

Raise `--thinking` for slower, deliberate games where a better decision beats a
faster one. That is the one knob that genuinely costs you a second.

The second biggest was timing, not size. Video is capped at 1 fps, so *which*
second a frame occupies is the only lever: on a fixed cadence a turn could open
against an image a full second old. The pacer now requests a frame and waits
for it to go out before triggering the turn.

| | |
|---|---|
| Connect | ~0.4–0.5 s |
| Between calls within a turn | ~0.5–0.9 s |
| Video input | **capped at 1 fps** by the API |

Those numbers set `--intent-ttl` (2.0 s, capped at 3.0 s). An intent has to
outlive the gap to the next command, or the pad falls to neutral between
decisions. They're also why the skill API is durative: at a ~0.5 s floor
between commands, a 200 ms action would leave the character idle most of the
time — unless it is explicitly `precise`.

### The pause between actions

Two things made the agent act roughly once every 3 seconds, and neither was the
network.

**Frames streamed into a live turn.** With blocking function calls a single
turn can chain ~25 calls over ~17 s. The uplink was pushing a frame every
second throughout, so a turn accumulated ~17 frames of context that every later
call in the chain had to attend over — and that the model could not act on
until the turn ended anyway. Frames are now suppressed while a turn is
generating; the pacer still pulls a fresh one before each turn opens, so every
decision still starts from current video.

**Verbose tool acknowledgements.** Each reply echoed the arguments back, and
everything in it stayed in context for the rest of the turn. They are now
`{"ok": 1}`.

Measured over 60 s live sessions, median gap between actions:

| | |
|---|---|
| Before | ~3168 ms |
| Suppressing mid-turn frames | ~1160 ms |
| Plus terse acknowledgements | **~789 ms** |

Actions per session went from 46 to 71. This is a real trade against full
duplex — the model no longer sees the world change mid-turn — and it is the
right trade only because it cannot act on those frames until the turn closes.

### Keeping output continuous

Two mechanisms stop the agent from stuttering, and both are measured rather
than assumed.

**Sustain.** The model asks for ~1000 ms of movement, but its next command may
be 2.5 s away. Honouring the request literally leaves the pad neutral in
between — the character visibly stops dead several times a second. So the
intent bus tracks the model's *actual* command cadence and holds continuous
inputs (movement, aim, triggers, held buttons) until the next command is
genuinely due, sized from the worst recent gap rather than the mean. Discrete
inputs are never stretched: a 60 ms tap stays 60 ms.

This is bounded by `--max-intent-ttl` (3.0 s), which caps how long any stale
input can outlive a quiet brain and must stay below the deadman timeout.

**Smoothing.** Every analog axis runs through a critically-damped filter that
carries velocity between ticks, so motion between two commanded states is a
continuous curve — it eases in, eases out, and never overshoots. A linear ramp
would get there too, but with velocity jumping from zero to full at each end,
which on a thumbstick reads as a twitch. Triggers are smoothed on a shorter
time constant. Buttons are not smoothed; they're genuinely binary.

`stick_slew_rate` caps the per-tick change, so no commanded jump can ever
appear as a single-tick burst. The control loop tracks the worst step actually
taken and the HUD reports time spent starved:

```
[AGENT]  cap 60.0fps  tx 1.0fps  react  619ms  skills 54  L▄▆ R▄▄ T▁▁  starved 14.2%
```

Measured over 60 s live sessions: starvation fell from **60% to 14–39%**
(it varies with how much the model chooses to idle), longest gap from
**4.3 s to ~1.5 s**, and the largest single-tick axis step stayed within its
ceiling on every run.

### Fine control

Two things quietly defeat small adjustments, and neither is fixable by
prompting.

**The controller deadzone.** XInput's standard left-stick deadzone is
7849/32767 ≈ 0.24, and most games apply something similar — so a "gentle 0.15
nudge" is discarded before the game ever sees it. Any nonzero deflection is
therefore scaled up to clear the deadzone, direction preserved. Precision comes
from a *short burst at a perceptible magnitude*, which is how a person taps a
stick, not from a tiny deflection.

**Sustain overriding the model.** The mechanism that stops movement stuttering
was applied to *everything*, so a 200 ms camera correction became a ~2.3 s turn
and no fine adjustment was possible at all — the agent could only swing wildly
past its target. An opt-in `precise` flag didn't fix it, because the model never
used it. The defaults had to be right instead.

So there is now one rule, identical for both sticks:

```
duration under 300 ms  ->  executed exactly, then stops   (a measured nudge)
duration 600 ms plus   ->  held until your next command   (continuous, no pause)
```

Short means "adjust", long means "keep going". Discrete inputs — taps, combos —
are never stretched regardless.

The same applies to the aim controller: a proportional loop near its target
emits a deflection too small to register and stalls just short forever, so aim
output clears the deadzone too.

### Two sticks, two vocabularies

They are deliberately not symmetric, because the jobs are not symmetric.

**Left stick — named directions.** `move` takes `forward`, `backward`, `left`,
`right` (plus diagonals) rather than an angle. Locomotion is genuinely discrete
in how a player thinks about it, and naming a direction is far more reliable
for a language model than emitting a heading in degrees.

**Right stick — analog `dx`/`dy`.** Aiming is not discrete: a camera correction
is a matter of degree, so `look` takes explicit rates. `aim_at(y, x)` closes the
loop when there's a visible target, using the pointing format the robotics
models natively emit.

**Neither takes a duration.** Both persist until replaced, so there is no pause
between one action ending and the next beginning — you send a command when you
want something to *change*. Raw headings and named camera directions are still
accepted rather than erroring; refusing a stray habit would cost a full round
trip of game time over something cosmetic.

### Pointing, not trigonometry

Gemini Robotics-ER's native output modality is **pointing**: `[y, x]` normalized
0-1000. So `move_to(y, x)` lets the model point at where it wants to go and the
controller derives the stick heading, rather than asking a VLM to do
trigonometry on coordinates it just estimated — error on top of error. `aim_at`
already worked this way.

The screen-point-to-heading mapping assumes a conventional third- or
first-person camera (up the screen is further ahead). That's wrong for fixed
isometric cameras and 2D side-scrollers, where `move` with an explicit heading
is the escape hatch.

Trajectories (`follow_path`) would be the other native ER modality, but they
need arrival detection this agent doesn't have, so they're deliberately absent.

### Awareness

A fast, shallow model's two failure modes are pushing into a wall forever and
looping the same input. Neither is visible to it, so both are measured locally
and stated in the prompt as instructions rather than statistics:

- **Stuck detection** — consecutive frames are fingerprinted (a 32×18 greyscale
  thumbnail, ~0.1 ms); if the scene stops changing for 2.5 s the model is told
  it is probably stuck and must do something different.
- **Repetition detection** — screen-change detection misses looping entirely,
  because the screen may well be changing. So identical consecutive actions are
  counted separately, and after three the model is told what it is repeating.
  Two details matter: the warning rides on the **tool response**, not the
  per-turn status line, because blocking calls chain within a turn and a
  looping model never reaches the next turn to be told; and the key ignores
  free text, because the model varies its labels ("path ahead", "continue
  forward") while issuing the identical command.

In testing, the model went from spamming one button ~2×/second to cycling
movement, camera and button presses. It is not a cure for a shallow model, but
it breaks the pathological loops.

**Idling is a first-class action.** `idle` lets the agent hold still on purpose
— cutscenes, cooldowns, holding position — which is deliberately distinct from
being starved of commands. Telemetry counts the two separately, so "the agent
chose to wait" never masquerades as "the agent stalled".

---

## Install

Windows 11, Python 3.11+.

```bash
git clone <this repo> && cd Odyssey
uv venv && uv pip install -e .
```

### The one manual step: ViGEmBus

The base install deliberately contains no controller driver, so the command
above never touches your system configuration. To actually drive a gamepad you
opt in explicitly — this installs `vgamepad`, which launches the ViGEmBus
kernel-driver setup and will ask for administrator rights:

```bash
uv pip install -e ".[pad]"
```

If the installer doesn't appear, grab it directly from
[ViGEmBus releases](https://github.com/nefarius/ViGEmBus/releases) and run the
setup. Verify it took:

```bash
odyssey --selftest
```

That runs the real capture and control loops and plays a scripted sequence
through the controller — no API key needed. Open
[gamepad-tester.com](https://gamepad-tester.com) and watch the sticks move.
If `pad backend` says `null`, the driver isn't installed and nothing will reach
your game.

### API key

Put it in `.env` next to `pyproject.toml`:

```bash
GEMINI_API_KEY=your-key-here
```

Copy [`.env.example`](.env.example) if you need a starting point. `.env` is
gitignored; `.env.example` is not, so never put a real key in it.

Odyssey searches for a `.env` from the working directory upward, and also in the
repo root, so it works from a subdirectory. Point it somewhere else with
`--env-file PATH`.

A shell variable works too, and **takes precedence** over the file — an exported
key is never silently overridden by a stale `.env`:

```bash
$env:GEMINI_API_KEY = "your-key-here"
```

`GOOGLE_API_KEY` is accepted as a fallback, since the SDK honours it too.
Get a key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

---

## Use

```bash
odyssey --window "Hades" --game "Hades" --goal "Clear the room. Dash away from red attack telegraphs."
```

Find the exact window title first:

```bash
odyssey --list-windows
```

Stop it by **pressing END**, or just **pick up your real controller** — touching
it hands control straight back to you, and the agent resumes a second and a half
after you let go.

### Options worth knowing

| Flag | Why you'd touch it |
|---|---|
| `--fps 1.0` | Frames per second sent to the model. **1.0 is the API's cap** — higher is throttled, not faster. |
| `--thinking minimal` | The main latency dial. `low` costs ~0.8 s, `medium`/`high` far more. |
| `--media-resolution medium` | Costs ~30 ms at `minimal` thinking, ~1.5 s at `low`. |
| `--max-edge 1024` | Pixels sent. Going 640→1280 costs ~30 ms, so detail is cheap. |
| `--nudge-interval 1.0` | Seconds between decisions. Keep it below `--intent-ttl`, or the agent idles between turns. Main cost dial. |
| `--aim-rate 1.4` | Per-game aim tuning. Raise if aiming crawls, lower if it overshoots. |
| `--intent-ttl 3.0` | How long an un-refreshed command stays live. Must exceed the ~2.5 s gap to the model's next command. |
| `--max-intent-ttl 4.0` | Ceiling on any input's lifetime. Keep below the deadman timeout. |
| `--no-sustain` | Honour the model's durations literally. Makes movement choppy; for debugging. |
| `--dry-run` | Run everything, touch no controller. Good for watching what it *would* do. |
| `--media-resolution low` | Cheaper frames, at the cost of small on-screen text. |

---

## The skill API

What the model is allowed to do, from [`skills.py`](odyssey/skills.py):

| Skill | Effect |
|---|---|
| `move(direction, speed)` | Left stick: forward/backward/left/right + diagonals. Persists until replaced. |
| `aim_at(y, x, duration_ms)` | Turn until a screen point reaches the crosshair. |
| `look(dx, dy)` | Right stick, analog rate. Persists until replaced. |
| `press(button, style, duration_ms)` | `tap` (~60 ms), `long` (~500 ms), or `hold` (sustained). |
| `release(button)` | End a hold early. |
| `set_trigger(side, value, duration_ms)` | Analog trigger level. |
| `combo(steps, label)` | A millisecond-accurate scripted sequence. |
| `idle(duration_ms, reason)` | Hold still on purpose. |
| `stop()` | Release everything. |
| `note(observation, plan)` | Think out loud. Free, touches nothing. |

`aim_at` takes its point as `[y, x]` normalized to 0-1000 — deliberately the
same format the robotics models already emit for pointing, so the model's
spatial grounding transfers with no translation layer. Between updates, a local
estimator dead-reckons where that point has moved, and each fresh `aim_at`
snaps the estimate back to truth.

Adding a skill is a declaration in `SKILL_DECLARATIONS` plus a `_do_<name>`
method on `SkillDispatcher`. A test asserts those two stay in sync.

---

## Safety

Four independent layers, because a process holding a game controller needs more
than Ctrl-C:

1. **Intent expiry** (~1.5 s) — the default state of everything is "released".
2. **Human takeover** — touch the physical pad and the agent yields mid-motion.
   Odyssey identifies which XInput slot its *own* virtual pad occupies at
   startup and ignores it, so it can't mistake its own output for you.
3. **Deadman** (6 s) — brain silent for too long, everything releases.
4. **Panic key** (END) — releases all inputs and tears the agent down.

---

## Caveats, stated plainly

- **Don't use this in online multiplayer.** Automating input almost certainly
  violates the game's terms of service, and anti-cheat systems treat a virtual
  controller plus synthetic input as exactly what it looks like. Single-player,
  local, and your own projects are the intended use.
- **It is still not good at twitch games.** Tuned hard for latency, reaction
  bottoms out around 0.6 s screen-to-controller, against an API-imposed 1 fps
  video cap. That is a different league from the ~2.5 s it started at, but it
  is still an order of magnitude off human reflexes. Odyssey is at its best in
  games where a good decision stays good for a second — roguelikes, strategy,
  driving, exploration, menus and puzzles — and remains hopeless in fighting
  games and competitive shooters.
- **Latency and smoothness trade against each other.** `--stick-smooth-time`
  (0.05 s) is literally added input lag; the intent sustain that stops the
  character stuttering is literally acting on older information. The defaults
  are a compromise, not an optimum for your game.
- **Aim tuning is per-game.** `--aim-rate` models how fast your camera turns.
  There is no way to learn it automatically without feedback the agent doesn't have.
- **Fullscreen-exclusive games may not capture.** Switch to borderless windowed.
- **Frames are the budget.** At 2 fps a session is thousands of images. Start
  with `--dry-run` and short sessions.

---

## Layout

| File | Role |
|---|---|
| [`capture.py`](odyssey/capture.py) | Screen capture, latest-wins frame slot, window tracking |
| [`encode.py`](odyssey/encode.py) | Downscale + JPEG, coordinate conversions |
| [`brain.py`](odyssey/brain.py) | Live session: uplink, pacer, downlink |
| [`skills.py`](odyssey/skills.py) | Tool declarations and dispatch |
| [`intents.py`](odyssey/intents.py) | Expiring intent slots, aim estimator |
| [`control.py`](odyssey/control.py) | The 125 Hz loop |
| [`gamepad.py`](odyssey/gamepad.py) | Virtual pad output, `GamepadState` |
| [`xinput.py`](odyssey/xinput.py) | Physical controller reading, via ctypes |
| [`safety.py`](odyssey/safety.py) | Takeover, deadman, panic |
| [`app.py`](odyssey/app.py) | Wiring and lifecycle |
| [`env.py`](odyssey/env.py) | `.env` loading |

```bash
python -m pytest tests/ -q
```
