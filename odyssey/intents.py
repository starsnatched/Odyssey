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
from collections import deque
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
    # True when the agent has deliberately chosen to hold still, as opposed to
    # simply having nothing to do. Lets telemetry separate "waiting on purpose"
    # from "starved of commands".
    idling: bool = False


class IntentBus:
    """Thread-safe slots shared between the brain task and the control loop.

    Written from the asyncio brain thread, read at 125 Hz from the control
    thread. Every mutation is a short critical section; nothing here blocks.
    """

    def __init__(self, default_ttl: float = 3.0, max_ttl: float = 4.0,
                 sustain_margin: float = 1.3, sustain: bool = True,
                 precision_threshold: float = 0.35) -> None:
        self._lock = threading.Lock()
        self.default_ttl = default_ttl
        self.max_ttl = max_ttl
        self.sustain_margin = sustain_margin
        self.sustain = sustain
        self.precision_threshold = precision_threshold
        # Recent gaps between model commands, used to size the sustain floor.
        self._gaps: deque[float] = deque(maxlen=12)
        self._move: Move | None = None
        self._aim: Aim | None = None
        self._lt: Analog | None = None
        self._rt: Analog | None = None
        self._holds: dict[str, Hold] = {}
        self._scheduled: list[Scheduled] = []
        self._last_command_at: float = 0.0
        self._command_count: int = 0
        self._idle_until: float = 0.0

    # -- writes (called from the brain) -----------------------------------

    def _touch(self, *, keep_idle: bool = False) -> None:
        # Any real command cancels a deliberate idle.
        if not keep_idle:
            self._idle_until = 0.0
        now = time.perf_counter()
        if self._last_command_at:
            gap = now - self._last_command_at
            # Ignore absurd gaps: a reconnect or a stalled turn is not the
            # cadence we want to size continuous inputs against.
            if 0.0 < gap < 15.0:
                self._gaps.append(gap)
        self._last_command_at = now
        self._command_count += 1

    def _sustain_floor(self) -> float:
        """How long a continuous input must live to reach the next command.

        The model asks for ~1000 ms of movement but its next command may be
        2.5 s away, so honouring the request literally leaves the pad neutral
        in between — which is felt as the character stuttering to a halt
        several times a second.

        We therefore hold continuous inputs until the next command is actually
        due, sized from the worst gap recently observed rather than the mean:
        the mean is dominated by the fast within-turn calls, and it is the slow
        turn boundaries that cause the stutter.
        """
        if not self._gaps:
            return self.default_ttl
        return min(max(self._gaps) * self.sustain_margin, self.max_ttl)

    def _ttl(self, duration_ms: float | None, *, sustain: bool = True) -> float:
        """Expiry for an intent.

        Sustain bridges the gap to the model's next command, but it must not
        overrule the model. Two rules keep it honest:

        One rule, stated from the model's side:

            duration <  precision_threshold  -> executed exactly, then stops
            duration >= precision_threshold  -> held until the next command

        Short means "a measured nudge", long means "keep going". Previously
        sustain applied to everything, so a 200 ms camera correction became a
        ~2.3 s turn and fine adjustment was impossible.

        Scheduled taps and combos never come through here — a 60 ms tap must
        stay 60 ms, or timing-sensitive inputs break.
        """
        sustaining = sustain and self.sustain

        if duration_ms:
            requested = duration_ms / 1000.0
            if not sustaining or requested < self.precision_threshold:
                seconds = requested
            else:
                # Deliberately not capped relative to the request. A command
                # of this length means "keep going", and clipping it back
                # would reintroduce exactly the pause between actions that
                # sustain exists to remove.
                seconds = max(requested, self._sustain_floor())
        else:
            seconds = self._sustain_floor() if sustaining else self.default_ttl

        # The cap is a safety bound: it is the longest any input can survive a
        # brain that has gone quiet without the deadman having fired yet.
        seconds = min(max(0.02, seconds), self.max_ttl)
        return time.perf_counter() + seconds

    def set_move(self, x: float, y: float, duration_ms: float | None = None,
                 note: str = "", sustain: bool = True) -> None:
        """`sustain=False` honours the duration exactly.

        Needed for fine adjustments: a deliberate 120 ms correction that got
        stretched to two seconds by the sustain logic would be a drift, not an
        adjustment.
        """
        with self._lock:
            self._move = Move(x=x, y=y, note=note,
                              expires_at=self._ttl(duration_ms, sustain=sustain))
            self._touch()

    def set_move_polar(self, heading_deg: float, magnitude: float,
                       duration_ms: float | None = None, note: str = "",
                       sustain: bool = True) -> None:
        """Heading in degrees, 0 = forward/up, increasing clockwise."""
        radians = math.radians(heading_deg)
        self.set_move(
            x=math.sin(radians) * magnitude,
            y=math.cos(radians) * magnitude,
            duration_ms=duration_ms,
            note=note,
            sustain=sustain,
        )

    def set_aim_target(self, x: float, y: float, duration_ms: float | None = None,
                       note: str = "", sustain: bool = True) -> None:
        with self._lock:
            self._aim = Aim(target=(x, y), note=note,
                            expires_at=self._ttl(duration_ms, sustain=sustain))
            self._touch()

    def set_look(self, dx: float, dy: float, duration_ms: float | None = None,
                 note: str = "", sustain: bool = True) -> None:
        with self._lock:
            self._aim = Aim(target=None, dx=dx, dy=dy, note=note,
                            expires_at=self._ttl(duration_ms, sustain=sustain))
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

    def idle(self, duration_ms: float | None = None) -> None:
        """Deliberately hold neutral for a while.

        Distinct from starvation. Sustain exists to stop inputs lapsing between
        commands, but a game agent genuinely needs to stand still sometimes —
        waiting out a cutscene, letting a cooldown finish, holding position.
        Without an explicit way to say so, the only way to stop moving would be
        to stop talking, which is exactly what the sustain logic is there to
        paper over.
        """
        with self._lock:
            self._clear_locked()
            # Sustained like any other continuous channel. It renders neutral
            # either way, but it keeps the agent's state intentional: "starved"
            # then means precisely that the brain sent us nothing.
            self._idle_until = self._ttl(duration_ms)
            self._touch(keep_idle=True)

    def stop_all(self) -> None:
        """Drop every intent. The next tick renders a neutral pad."""
        with self._lock:
            self._clear_locked()
            self._idle_until = 0.0
            self._touch()

    def _clear_locked(self) -> None:
        self._move = None
        self._aim = None
        self._lt = None
        self._rt = None
        self._holds.clear()
        self._scheduled.clear()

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
                idling=self._idle_until > now,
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
