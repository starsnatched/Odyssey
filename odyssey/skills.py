"""The skill API — what the model is actually allowed to do.

These are the function declarations handed to Gemini as tools. Designing them
is the crux of the whole system: the model gets to issue an instruction roughly
once or twice a second, so each call has to buy a useful amount of time.

Hence every skill is *durative and parameterized* ("move north-east at 80% for
600 ms") rather than instantaneous ("press up"). A skill that only advanced the
game by one frame would be worthless at this latency.

`aim_at` deliberately takes `[y, x]` normalized to 0-1000 — the exact format
Gemini's robotics models already emit for pointing — so the model can use its
native spatial grounding without a translation step.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .encode import point_1000_to_unit
from .gamepad import BUTTON_NAMES, normalize_button
from .intents import ComboStep, IntentBus

log = logging.getLogger(__name__)

_BUTTON_DESC = (
    "Controller button. One of: " + ", ".join(BUTTON_NAMES) + "."
)

# Default duration in milliseconds for each press style. "hold" is a sustained
# press through the intent bus; the other two are exact scheduled windows.
PRESS_STYLES: dict[str, float] = {
    "tap": 60.0,
    "long": 500.0,
    "hold": 1200.0,
}

# Plain JSON-schema dicts. The google-genai SDK accepts these directly inside a
# tool declaration, which keeps this module free of SDK type imports.
SKILL_DECLARATIONS: list[dict] = [
    {
        "name": "move",
        "description": (
            "Move the character/vehicle with the left stick, in a direction "
            "relative to the current view. Use this for all locomotion. The "
            "movement continues for duration_ms and then stops on its own, so "
            "issue it repeatedly to keep moving."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "heading_deg": {
                    "type": "number",
                    "description": (
                        "Direction in degrees. 0 = forward/up, 90 = right, "
                        "180 = backward/down, 270 = left."
                    ),
                },
                "magnitude": {
                    "type": "number",
                    "description": "Stick deflection, 0.0 to 1.0. Use ~0.4 to walk, 1.0 to sprint.",
                },
                "duration_ms": {
                    "type": "number",
                    "description": (
                        "How long to hold this heading. Use 400-1000 normally; "
                        "your next command is ~0.5s away, so anything shorter "
                        "leaves the character idle in between. For a fine "
                        "adjustment use 100-250 together with precise=true."
                    ),
                },
                "precise": {
                    "type": "boolean",
                    "description": (
                        "Set true for an exact, short adjustment — lining up "
                        "with a doorway, edging toward a ledge, small "
                        "positional corrections. The duration is then honoured "
                        "exactly instead of being held until your next "
                        "command. Use with a short duration_ms."
                    ),
                },
            },
            "required": ["heading_deg", "magnitude"],
        },
    },
    {
        "name": "aim_at",
        "description": (
            "Turn the camera so that a point on screen moves to the centre "
            "crosshair. Give the point in the same [y, x] 0-1000 normalized "
            "format you use for pointing. A local controller tracks the target "
            "between your updates, so call this again whenever the target has "
            "visibly moved."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "y": {"type": "number", "description": "Vertical position, 0-1000, top to bottom."},
                "x": {"type": "number", "description": "Horizontal position, 0-1000, left to right."},
                "label": {"type": "string", "description": "What you are aiming at, e.g. 'red enemy'."},
                "duration_ms": {"type": "number", "description": "How long to keep tracking. Default 800."},
            },
            "required": ["y", "x"],
        },
    },
    {
        "name": "look",
        "description": (
            "Move the camera by an open-loop amount with the right stick. Use "
            "when there is no specific on-screen target — scanning a room, "
            "turning around, adjusting pitch."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "dx": {"type": "number", "description": "Horizontal rate, -1.0 (left) to 1.0 (right)."},
                "dy": {"type": "number", "description": "Vertical rate, -1.0 (down) to 1.0 (up)."},
                "duration_ms": {"type": "number", "description": "How long to keep turning."},
                "precise": {
                    "type": "boolean",
                    "description": (
                        "Set true for a small exact camera correction — nudging "
                        "a crosshair a few degrees onto a target. Pair with a "
                        "short duration_ms (80-200) and the turn stops exactly "
                        "when told rather than continuing until your next "
                        "command."
                    ),
                },
            },
            "required": ["dx", "dy"],
        },
    },
    {
        "name": "press",
        "description": (
            "Press a button, choosing how long it stays down. The timing is "
            "executed precisely by the local controller, far more accurately "
            "than you could manage by issuing separate calls."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "button": {"type": "string", "enum": list(BUTTON_NAMES), "description": _BUTTON_DESC},
                "style": {
                    "type": "string",
                    "enum": ["tap", "long", "hold"],
                    "description": (
                        "tap = a quick press (~60ms) for jump, confirm, shoot. "
                        "long = a deliberate press (~500ms) for charged attacks, "
                        "hold-to-interact prompts, or menus that distinguish a "
                        "long press. "
                        "hold = keep it held down continuously for sprint, "
                        "block, crouch, or accelerate; it stays down until "
                        "duration_ms elapses or you call release. "
                        "Defaults to tap."
                    ),
                },
                "duration_ms": {
                    "type": "number",
                    "description": (
                        "Override the style's duration. Only needed when you "
                        "want a specific length: a 900ms charge, a 3s hold."
                    ),
                },
            },
            "required": ["button"],
        },
    },
    {
        "name": "release",
        "description": (
            "Release a button being held with style='hold', before its "
            "duration elapses. Stop sprinting, drop a block, let go of a charge."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "button": {"type": "string", "enum": list(BUTTON_NAMES), "description": _BUTTON_DESC},
            },
            "required": ["button"],
        },
    },
    {
        "name": "set_trigger",
        "description": (
            "Hold an analog trigger at a level. Left trigger is usually "
            "brake/aim-down-sights, right trigger accelerate/fire."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "side": {"type": "string", "enum": ["LT", "RT"], "description": "Which trigger."},
                "value": {"type": "number", "description": "0.0 (released) to 1.0 (fully pulled)."},
                "duration_ms": {"type": "number", "description": "How long to hold it. Default 800."},
            },
            "required": ["side", "value"],
        },
    },
    {
        "name": "combo",
        "description": (
            "Run a precisely timed sequence of presses — a dodge-cancel, a "
            "fighting-game input, a menu path. Steps execute back to back with "
            "millisecond accuracy, which you could not achieve by issuing "
            "separate calls."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "description": "Ordered steps.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "button": {"type": "string", "enum": list(BUTTON_NAMES)},
                            "trigger": {"type": "string", "enum": ["LT", "RT"]},
                            "value": {"type": "number", "description": "Trigger level if trigger is set."},
                            "hold_ms": {"type": "number", "description": "How long this step is held. Default 60."},
                            "delay_ms": {"type": "number", "description": "Pause before this step. Default 0."},
                        },
                    },
                },
                "label": {"type": "string", "description": "Name of the combo, for the log."},
            },
            "required": ["steps"],
        },
    },
    {
        "name": "idle",
        "description": (
            "Deliberately hold still for a while — waiting out a cutscene or a "
            "cooldown, holding position, letting an enemy come to you. Inputs "
            "ease smoothly to neutral rather than cutting out. Prefer this over "
            "simply not calling anything: staying silent looks identical to "
            "having crashed, and the controller will hold your last command "
            "until it lapses."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "duration_ms": {
                    "type": "number",
                    "description": "How long to stay still. Default 1000.",
                },
                "reason": {"type": "string", "description": "Why you are waiting."},
            },
        },
    },
    {
        "name": "stop",
        "description": (
            "Drop every input immediately and return the controller to neutral. "
            "Use when you are lost or need a clean slate. To wait on purpose, "
            "prefer `idle`."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "note",
        "description": (
            "Record a plan you need to remember across turns. USE SPARINGLY: "
            "this costs the same ~0.7s of real game time as any other call, "
            "and your character does nothing while it runs. Never call it "
            "twice in a row, and never merely to describe the screen."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "observation": {"type": "string", "description": "What is on screen right now."},
                "plan": {"type": "string", "description": "What you intend to do over the next few seconds."},
            },
            "required": ["observation"],
        },
    },
]


@dataclass(slots=True)
class SkillLog:
    """Small ring of recent skill calls, for the HUD and for debugging."""

    entries: list[tuple[float, str, str]] = field(default_factory=list)
    limit: int = 40

    def add(self, name: str, detail: str) -> None:
        self.entries.append((time.time(), name, detail))
        if len(self.entries) > self.limit:
            del self.entries[: len(self.entries) - self.limit]

    def recent(self, count: int = 6) -> list[tuple[float, str, str]]:
        return self.entries[-count:]

    def repetition_run(self) -> tuple[int, str]:
        """How many times in a row the most recent action has been repeated.

        The dominant failure mode of a fast, shallow model is looping: pressing
        the same button twenty times because each decision is made afresh with
        no memory of the last. Screen-change detection misses it entirely — the
        screen may well be changing — so it needs its own signal.
        """
        if not self.entries:
            return 0, ""
        _, name, detail = self.entries[-1]
        key = (name, detail)
        run = 0
        for _, n, d in reversed(self.entries):
            if (n, d) != key:
                break
            run += 1
        return run, f"{name}({detail})" if detail else name


def _num(args: dict, key: str, default: float) -> float:
    value = args.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class SkillDispatcher:
    """Executes a model tool call against the intent bus.

    Every handler is non-blocking and returns immediately. That is what makes
    the duplex work: the model is never waiting on the game, and the game is
    never waiting on the model.
    """

    def __init__(self, bus: IntentBus, supervisor=None) -> None:
        self.bus = bus
        self.supervisor = supervisor
        self.log = SkillLog()
        self.plan: str = ""
        self.observation: str = ""
        self.calls = 0
        self.rejected = 0

    def dispatch(self, name: str, args: dict) -> dict:
        """Run one tool call. Returns the payload to send back to the model."""
        self.calls += 1
        args = args or {}
        try:
            handler = getattr(self, f"_do_{name}", None)
            if handler is None:
                self.rejected += 1
                return {"status": "error", "error": f"unknown skill {name!r}"}
            result = handler(args)
        except Exception as exc:  # noqa: BLE001 - never let a bad call kill the session
            self.rejected += 1
            log.exception("skill %s failed", name)
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

        # Tell the model whether it is actually in control. If a human has taken
        # over, its inputs are being ignored and it needs to know that.
        if self.supervisor is not None:
            mode = self.supervisor.mode
            result.setdefault("control", mode)
            if mode != "agent":
                result["warning"] = (
                    "A human is currently driving; your inputs are queued but "
                    "not reaching the game."
                )
        return result

    # -- handlers ----------------------------------------------------------

    def _do_move(self, args: dict) -> dict:
        heading = _num(args, "heading_deg", 0.0)
        magnitude = max(0.0, min(1.0, _num(args, "magnitude", 0.6)))
        precise = bool(args.get("precise", False))
        duration = _num(args, "duration_ms", 200.0 if precise else 600.0)
        self.bus.set_move_polar(heading, magnitude, duration, sustain=not precise)
        self.log.add("move", f"{heading:.0f}deg @{magnitude:.2f} {duration:.0f}ms"
                             + (" precise" if precise else ""))
        return {"status": "ok", "heading_deg": heading, "magnitude": magnitude,
                "duration_ms": duration, "precise": precise}

    def _do_aim_at(self, args: dict) -> dict:
        y = _num(args, "y", 500.0)
        x = _num(args, "x", 500.0)
        duration = _num(args, "duration_ms", 800.0)
        ux, uy = point_1000_to_unit(y, x)
        label = str(args.get("label", ""))
        self.bus.set_aim_target(ux, uy, duration, note=label)
        self.log.add("aim_at", f"({x:.0f},{y:.0f}) {label}")
        return {"status": "ok", "target_unit": [round(ux, 3), round(uy, 3)],
                "tracking_ms": duration}

    def _do_look(self, args: dict) -> dict:
        dx = max(-1.0, min(1.0, _num(args, "dx", 0.0)))
        dy = max(-1.0, min(1.0, _num(args, "dy", 0.0)))
        precise = bool(args.get("precise", False))
        duration = _num(args, "duration_ms", 150.0 if precise else 400.0)
        self.bus.set_look(dx, dy, duration, sustain=not precise)
        self.log.add("look", f"dx={dx:.2f} dy={dy:.2f} {duration:.0f}ms"
                             + (" precise" if precise else ""))
        return {"status": "ok", "dx": dx, "dy": dy, "duration_ms": duration,
                "precise": precise}

    def _do_press(self, args: dict) -> dict:
        button = normalize_button(str(args.get("button", "")))
        if button is None:
            self.rejected += 1
            return {"status": "error", "error": f"unknown button {args.get('button')!r}",
                    "valid_buttons": list(BUTTON_NAMES)}

        style = str(args.get("style", "tap")).strip().lower()
        if style not in PRESS_STYLES:
            style = "tap"

        if style == "hold":
            # A sustained press: goes through the intent bus so it inherits
            # expiry and can never get stuck down.
            duration = _num(args, "duration_ms", PRESS_STYLES["hold"])
            self.bus.hold_button(button, duration)
            self.log.add("press", f"{button} hold {duration:.0f}ms")
            return {"status": "ok", "button": button, "style": "hold",
                    "duration_ms": duration}

        # Tap and long press are scheduled in absolute time, so their duration
        # is exact and is never stretched by the sustain logic — a 60 ms tap
        # has to stay 60 ms.
        hold_ms = _num(args, "duration_ms", PRESS_STYLES[style])
        self.bus.tap(button=button, hold_ms=hold_ms)
        self.log.add("press", f"{button} {style} {hold_ms:.0f}ms")
        return {"status": "ok", "button": button, "style": style,
                "duration_ms": hold_ms}

    def _do_hold(self, args: dict) -> dict:
        """Accepts `hold` as a synonym for press(style='hold').

        Not declared as a tool — `press` covers it — but models reach for the
        obvious verb, and answering an error there would waste a whole round
        trip of game time.
        """
        return self._do_press({**args, "style": "hold"})

    def _do_release(self, args: dict) -> dict:
        button = normalize_button(str(args.get("button", "")))
        if button is None:
            self.rejected += 1
            return {"status": "error", "error": f"unknown button {args.get('button')!r}"}
        self.bus.release_button(button)
        self.log.add("release", button)
        return {"status": "ok", "button": button}

    def _do_set_trigger(self, args: dict) -> dict:
        side = str(args.get("side", "RT")).upper()
        if side not in ("LT", "RT"):
            side = "RT"
        value = max(0.0, min(1.0, _num(args, "value", 1.0)))
        duration = _num(args, "duration_ms", 800.0)
        self.bus.set_trigger(side, value, duration)
        self.log.add("trigger", f"{side}={value:.2f} {duration:.0f}ms")
        return {"status": "ok", "side": side, "value": value, "duration_ms": duration}

    def _do_combo(self, args: dict) -> dict:
        raw_steps = args.get("steps") or []
        steps: list[ComboStep] = []
        for raw in raw_steps:
            if not isinstance(raw, dict):
                continue
            button = normalize_button(str(raw.get("button", ""))) if raw.get("button") else None
            trigger = str(raw["trigger"]).upper() if raw.get("trigger") else None
            if trigger not in (None, "LT", "RT"):
                trigger = None
            if button is None and trigger is None:
                continue
            steps.append(
                ComboStep(
                    button=button,
                    trigger=trigger,
                    value=max(0.0, min(1.0, _num(raw, "value", 1.0))),
                    hold_ms=_num(raw, "hold_ms", 60.0),
                    delay_ms=_num(raw, "delay_ms", 0.0),
                )
            )
        if not steps:
            self.rejected += 1
            return {"status": "error", "error": "no valid steps in combo"}
        label = str(args.get("label", "combo"))
        total = self.bus.combo(steps, label=label)
        self.log.add("combo", f"{label} x{len(steps)} {total * 1000:.0f}ms")
        return {"status": "ok", "label": label, "steps": len(steps),
                "total_ms": round(total * 1000, 1)}

    def _do_idle(self, args: dict) -> dict:
        duration = _num(args, "duration_ms", 1000.0)
        reason = str(args.get("reason", ""))
        self.bus.idle(duration)
        self.log.add("idle", f"{duration:.0f}ms {reason}"[:48])
        return {"status": "ok", "duration_ms": duration, "holding_still": True}

    def _do_stop(self, args: dict) -> dict:
        self.bus.stop_all()
        self.log.add("stop", "all inputs released")
        return {"status": "ok", "released": True}

    def _do_note(self, args: dict) -> dict:
        self.observation = str(args.get("observation", ""))[:400]
        self.plan = str(args.get("plan", ""))[:400]
        self.log.add("note", self.plan or self.observation)
        return {"status": "ok"}
