"""Intents: the contract between a slow brain and a fast body.

Gemini thinks at roughly 1-3 Hz. A game samples input at 60-120 Hz. Closing
that gap by asking the model for per-frame button states is hopeless, so the
model instead emits *intents* — short-lived, parameterized goals like "move
north-east at 80%" or "aim at this point" — and the control loop renders them
into concrete stick positions every tick.

Two properties make this safe:

* Every intent carries an expiry. A brain that stalls, disconnects, or falls
  behind causes inputs to decay to neutral instead of sticking on.
* Intents are held in named slots, not a queue. A newer movement instruction
  replaces the older one instantly rather than waiting behind it, so the agent
  reacts to what is on screen now.
"""

from __future__ import annotations

import itertools
import math
import threading
import time
from dataclasses import dataclass, field

_ids = itertools.count(1)


@dataclass(slots=True)
class Move:
    """Left stick: where to go. `x` is right-positive, `y` is forward-positive."""

    x: float = 0.0
    y: float = 0.0
    expires_at: float = 0.0
    note: str = ""


@dataclass(slots=True)
class Aim:
    """Right stick: where to look.

    Two modes. With `target` set, the control loop runs a closed loop that
    drives the given screen point toward the crosshair, dead-reckoning the
    camera between model updates. With `target` None it is an open-loop nudge
    of `dx`/`dy` — useful for "keep turning left".
    """

    target: tuple[float, float] | None = None  # normalized 0..1, (x, y), y down
    dx: float = 0.0
    dy: float = 0.0
    expires_at: float = 0.0
    note: str = ""


@dataclass(slots=True)
class Analog:
    """A trigger held at a level (throttle, brake, aim-down-sights)."""

    value: float = 0.0
    expires_at: float = 0.0


@dataclass(slots=True)
class Hold:
    """A button held down until it expires or is explicitly released."""

    button: str
    expires_at: float


@dataclass(slots=True)
class Scheduled:
    """A timed press, scheduled in absolute time.

    Taps and combos become these. Because they carry absolute start/end times,
    the control loop can execute frame-accurate sequences (a 40 ms tap, a
    dodge-cancel) that the model could never time itself.
    """

    start_at: float
    end_at: float
    button: str | None = None
    trigger: str | None = None  # "LT" | "RT"
    value: float = 1.0
    seq_id: int = 0
    label: str = ""

    def active_at(self, now: float) -> bool:
        return self.start_at <= now < self.end_at


@dataclass(slots=True)
class ComboStep:
    """One step of a scripted sequence, in relative time."""

    button: str | None = None
    trigger: str | None = None
    value: float = 1.0
    hold_ms: float = 60.0
    delay_ms: float = 0.0  # gap before this step starts


@dataclass(slots=True)
class BusSnapshot:
    """An immutable read of the bus, taken once per control tick."""

    now: float
    move: Move | None
    aim: Aim | None
    left_trigger: Analog | None
    right_trigger: Analog | None
    holds: tuple[Hold, ...]
    scheduled: tuple[Scheduled, ...]
    last_command_at: float
    command_count: int


class IntentBus:
    """Thread-safe slots shared between the brain task and the control loop.

    Written from the asyncio brain thread, read at 125 Hz from the control
    thread. Every mutation is a short critical section; nothing here blocks.
    """

    def __init__(self, default_ttl: float = 1.5) -> None:
        self._lock = threading.Lock()
        self.default_ttl = default_ttl
        self._move: Move | None = None
        self._aim: Aim | None = None
        self._lt: Analog | None = None
        self._rt: Analog | None = None
        self._holds: dict[str, Hold] = {}
        self._scheduled: list[Scheduled] = []
        self._last_command_at: float = 0.0
        self._command_count: int = 0

    # -- writes (called from the brain) -----------------------------------

    def _touch(self) -> None:
        self._last_command_at = time.perf_counter()
        self._command_count += 1

    def _ttl(self, duration_ms: float | None) -> float:
        seconds = (duration_ms / 1000.0) if duration_ms else self.default_ttl
        return time.perf_counter() + max(0.02, seconds)

    def set_move(self, x: float, y: float, duration_ms: float | None = None,
                 note: str = "") -> None:
        with self._lock:
            self._move = Move(x=x, y=y, expires_at=self._ttl(duration_ms), note=note)
            self._touch()

    def set_move_polar(self, heading_deg: float, magnitude: float,
                       duration_ms: float | None = None, note: str = "") -> None:
        """Heading in degrees, 0 = forward/up, increasing clockwise."""
        radians = math.radians(heading_deg)
        self.set_move(
            x=math.sin(radians) * magnitude,
            y=math.cos(radians) * magnitude,
            duration_ms=duration_ms,
            note=note,
        )

    def set_aim_target(self, x: float, y: float, duration_ms: float | None = None,
                       note: str = "") -> None:
        with self._lock:
            self._aim = Aim(target=(x, y), expires_at=self._ttl(duration_ms), note=note)
            self._touch()

    def set_look(self, dx: float, dy: float, duration_ms: float | None = None,
                 note: str = "") -> None:
        with self._lock:
            self._aim = Aim(target=None, dx=dx, dy=dy,
                            expires_at=self._ttl(duration_ms), note=note)
            self._touch()

    def set_trigger(self, side: str, value: float,
                    duration_ms: float | None = None) -> None:
        analog = Analog(value=value, expires_at=self._ttl(duration_ms))
        with self._lock:
            if side.upper() in ("LT", "LEFT", "LEFT_TRIGGER"):
                self._lt = analog
            else:
                self._rt = analog
            self._touch()

    def hold_button(self, button: str, duration_ms: float | None = None) -> None:
        with self._lock:
            self._holds[button] = Hold(button=button, expires_at=self._ttl(duration_ms))
            self._touch()

    def release_button(self, button: str) -> None:
        with self._lock:
            self._holds.pop(button, None)
            self._touch()

    def tap(self, button: str | None = None, trigger: str | None = None,
            hold_ms: float = 60.0, value: float = 1.0, label: str = "") -> None:
        """Schedule a single press starting now."""
        now = time.perf_counter()
        with self._lock:
            self._scheduled.append(
                Scheduled(
                    start_at=now,
                    end_at=now + max(0.016, hold_ms / 1000.0),
                    button=button, trigger=trigger, value=value,
                    seq_id=next(_ids), label=label or (button or trigger or ""),
                )
            )
            self._touch()

    def combo(self, steps: list[ComboStep], label: str = "") -> float:
        """Schedule a timed sequence. Returns its total duration in seconds."""
        now = time.perf_counter()
        cursor = now
        with self._lock:
            seq = next(_ids)
            for step in steps:
                cursor += step.delay_ms / 1000.0
                end = cursor + max(0.016, step.hold_ms / 1000.0)
                self._scheduled.append(
                    Scheduled(
                        start_at=cursor, end_at=end,
                        button=step.button, trigger=step.trigger, value=step.value,
                        seq_id=seq, label=label,
                    )
                )
                cursor = end
            self._touch()
        return cursor - now

    def stop_all(self) -> None:
        """Drop every intent. The next tick renders a neutral pad."""
        with self._lock:
            self._move = None
            self._aim = None
            self._lt = None
            self._rt = None
            self._holds.clear()
            self._scheduled.clear()
            self._touch()

    # -- reads (called from the control loop) ------------------------------

    def snapshot(self) -> BusSnapshot:
        """Take a consistent read and garbage-collect anything expired."""
        now = time.perf_counter()
        with self._lock:
            if self._move and self._move.expires_at <= now:
                self._move = None
            if self._aim and self._aim.expires_at <= now:
                self._aim = None
            if self._lt and self._lt.expires_at <= now:
                self._lt = None
            if self._rt and self._rt.expires_at <= now:
                self._rt = None
            for name in [b for b, h in self._holds.items() if h.expires_at <= now]:
                del self._holds[name]
            if self._scheduled:
                self._scheduled = [s for s in self._scheduled if s.end_at > now]

            return BusSnapshot(
                now=now,
                move=self._move,
                aim=self._aim,
                left_trigger=self._lt,
                right_trigger=self._rt,
                holds=tuple(self._holds.values()),
                scheduled=tuple(self._scheduled),
                last_command_at=self._last_command_at,
                command_count=self._command_count,
            )

    @property
    def command_count(self) -> int:
        with self._lock:
            return self._command_count

    def seconds_since_command(self) -> float:
        with self._lock:
            if not self._last_command_at:
                return float("inf")
            return time.perf_counter() - self._last_command_at


@dataclass(slots=True)
class AimEstimator:
    """Dead-reckons a tracked screen point between model updates.

    The model tells us where a target is only a couple of times a second, but
    the camera keeps moving in between. Rather than let the target go stale, we
    model the plant: deflecting the right stick by `r` for `dt` seconds shifts
    the view by roughly `r * rate * dt` in normalized screen units, so the
    target moves the opposite way. Each fresh point from the model snaps the
    estimate back to the truth, which is what stops the error from integrating.
    """

    rate: float = 1.4  # screens per second at full stick deflection
    target: tuple[float, float] | None = None
    updated_at: float = 0.0

    def set_target(self, x: float, y: float, now: float) -> None:
        self.target = (x, y)
        self.updated_at = now

    def clear(self) -> None:
        self.target = None

    def advance(self, rx: float, ry: float, dt: float) -> None:
        if self.target is None:
            return
        x, y = self.target
        # Stick +y is up, screen +y is down, hence the sign flip on the vertical.
        x -= rx * self.rate * dt
        y += ry * self.rate * dt
        self.target = (x, y)
