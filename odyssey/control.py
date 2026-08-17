"""The fast control loop — the agent's spinal cord.

Runs at ~125 Hz, entirely deterministically, with no network in the path. Every
tick it re-derives the complete pad state from the intent bus, so there is no
hidden state to leak and no way for a button to stay stuck after the intent
that pressed it is gone.

This loop is deliberately dumb. All the intelligence lives in the brain, which
is far too slow to be trusted with a 60 Hz game.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import sys
import threading
import time
from dataclasses import dataclass

from .gamepad import GamepadState, PadBackend
from .intents import AimEstimator, BusSnapshot, IntentBus

log = logging.getLogger(__name__)


@contextlib.contextmanager
def high_resolution_timers():
    """Ask Windows for 1 ms scheduling granularity for the duration.

    CPython 3.11+ already uses high-resolution waitable timers for
    `time.sleep`, but raising the global timer period keeps the rest of the
    system's scheduling tight too, which shows up as less tick jitter.
    """
    raised = False
    if sys.platform == "win32":
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            raised = True
        except Exception:  # noqa: BLE001
            log.debug("could not raise timer resolution")
    try:
        yield
    finally:
        if raised:
            with contextlib.suppress(Exception):
                ctypes.windll.winmm.timeEndPeriod(1)


@dataclass(slots=True)
class ControlStats:
    ticks: int = 0
    late_ticks: int = 0
    max_jitter_ms: float = 0.0
    mode: str = "agent"
    state: GamepadState | None = None
    # Ticks spent holding nothing while the agent was supposedly driving.
    # This is the choppiness metric: if the model's commands don't cover the
    # gaps between them, the pad falls neutral and the character stutters.
    agent_ticks: int = 0
    idle_ticks: int = 0
    idle_by_choice_ticks: int = 0
    longest_idle_ms: float = 0.0
    # Largest single-tick change on any analog axis, over the whole session.
    # The smoothing filter bounds this by stick_slew_rate * tick period; if it
    # ever exceeds that, something is bypassing the filter and the output will
    # be visibly jumpy.
    max_axis_step: float = 0.0

    @property
    def idle_fraction(self) -> float:
        """Share of driving time spent neutral *without* having chosen to be."""
        return self.idle_ticks / self.agent_ticks if self.agent_ticks else 0.0


def _smooth_damp(
    current: float, target: float, velocity: float,
    smooth_time: float, max_speed: float, dt: float,
) -> tuple[float, float]:
    """Critically-damped approach to `target`. Returns (position, velocity).

    A linear ramp gets from A to B but starts and stops abruptly — velocity
    jumps from 0 to full and back, which on a thumbstick reads as a twitch at
    each end of every movement. This is the standard second-order critically
    damped filter: it carries velocity across ticks, so the stick eases in and
    out, and being critically damped it never overshoots the target.

    `max_speed` still caps how fast the axis can travel, so a large commanded
    change can't produce a single-tick jump.
    """
    smooth_time = max(1e-4, smooth_time)
    omega = 2.0 / smooth_time
    x = omega * dt
    # Padé-style approximation of exp(-x); cheap and stable at any dt.
    exp_factor = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x)

    change = current - target
    max_change = max_speed * smooth_time
    change = max(-max_change, min(change, max_change))
    adjusted_target = current - change

    temp = (velocity + omega * change) * dt
    velocity = (velocity - omega * temp) * exp_factor
    result = adjusted_target + (change + temp) * exp_factor

    # Clamp the tail so we settle exactly rather than creeping past.
    if (target - current > 0.0) == (result > target):
        result = target
        velocity = (result - target) / dt if dt > 0 else 0.0

    # Hard per-tick bound. `max_speed` above only limits the distance the
    # filter considers, not the step it actually takes, so with a short time
    # constant the filter can still move further in one tick than intended.
    # This is the guarantee that no commanded change ever lands as a burst.
    step_limit = max_speed * dt
    if result - current > step_limit:
        result = current + step_limit
    elif current - result > step_limit:
        result = current - step_limit
    return result, velocity


def _clamp(value: float, limit: float) -> float:
    return -limit if value < -limit else limit if value > limit else value


def _clear_deadzone(x: float, y: float, minimum: float) -> tuple[float, float]:
    """Scale a small nonzero deflection up until the game can actually see it.

    Direction is preserved; only the magnitude is raised. Exactly zero stays
    zero, so this never invents movement — it only rescues movement that was
    already commanded but would have been swallowed by the deadzone.
    """
    if minimum <= 0.0:
        return x, y
    magnitude = (x * x + y * y) ** 0.5
    if magnitude <= 1e-6 or magnitude >= minimum:
        return x, y
    scale = minimum / magnitude
    return x * scale, y * scale


class ControlLoop(threading.Thread):
    """Renders intents into gamepad state at a fixed rate."""

    def __init__(self, cfg, bus: IntentBus, pad: PadBackend, supervisor) -> None:
        super().__init__(name="odyssey-control", daemon=True)
        self.cfg = cfg  # ControlConfig
        self.bus = bus
        self.pad = pad
        self.supervisor = supervisor
        self.stats = ControlStats()
        self._stop = threading.Event()
        self._current = GamepadState()
        self._aim = AimEstimator(rate=cfg.aim_rate)
        self._last_aim_obj: object | None = None
        self._idle_since: float = 0.0
        # Per-axis velocity, carried across ticks so motion stays continuous.
        self._velocity: dict[str, float] = {
            "lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "lt": 0.0, "rt": 0.0,
        }

    def stop(self) -> None:
        self._stop.set()

    def _reset_velocity(self) -> None:
        for axis in self._velocity:
            self._velocity[axis] = 0.0

    # -- rendering ---------------------------------------------------------

    def render(self, snap: BusSnapshot, dt: float) -> GamepadState:
        """Turn a bus snapshot into the pad state we want this instant."""
        lx = ly = rx = ry = 0.0
        lt = rt = 0.0
        buttons: set[str] = set()

        if snap.move is not None:
            lx, ly = _clear_deadzone(snap.move.x, snap.move.y,
                                     self.cfg.stick_min_output)

        if snap.aim is not None:
            if snap.aim.target is not None:
                # A new Aim object means the model just told us where the target
                # really is; snap the estimate back to ground truth.
                if snap.aim is not self._last_aim_obj:
                    self._aim.set_target(*snap.aim.target, now=snap.now)
                if self._aim.target is not None:
                    tx, ty = self._aim.target
                    err_x, err_y = tx - 0.5, ty - 0.5
                    if (err_x * err_x + err_y * err_y) ** 0.5 > self.cfg.aim_deadzone:
                        rx = _clamp(self.cfg.aim_gain * err_x, self.cfg.aim_max_speed)
                        # Screen y grows downward, stick y grows upward.
                        ry = _clamp(-self.cfg.aim_gain * err_y, self.cfg.aim_max_speed)
                        # Without this the controller converges to a deflection
                        # too small for the game to register and stalls just
                        # short of the target.
                        rx, ry = _clear_deadzone(rx, ry, self.cfg.aim_min_output)
            else:
                rx, ry = _clear_deadzone(snap.aim.dx, snap.aim.dy,
                                         self.cfg.stick_min_output)
            self._last_aim_obj = snap.aim
        else:
            self._aim.clear()
            self._last_aim_obj = None

        if snap.left_trigger is not None:
            lt = snap.left_trigger.value
        if snap.right_trigger is not None:
            rt = snap.right_trigger.value

        for hold in snap.holds:
            buttons.add(hold.button)

        # Scheduled presses win over held levels — a scripted tap should be
        # able to spike a trigger that an intent is holding part-way.
        for action in snap.scheduled:
            if not action.active_at(snap.now):
                continue
            if action.button:
                buttons.add(action.button)
            elif action.trigger == "LT":
                lt = max(lt, action.value)
            elif action.trigger == "RT":
                rt = max(rt, action.value)

        # Feed back the deflection we're about to apply so the target estimate
        # keeps tracking while the model is busy thinking.
        self._aim.advance(rx, ry, dt)

        return GamepadState(lx=lx, ly=ly, rx=rx, ry=ry, lt=lt, rt=rt,
                            buttons=frozenset(buttons)).clamped()

    def _slew(self, target: GamepadState, dt: float) -> GamepadState:
        """Ease every analog axis toward the target instead of snapping.

        Analog axes carry velocity between ticks (see `_smooth_damp`), so the
        transition between two commanded states is a continuous curve rather
        than a step or a one-tick burst. Triggers are smoothed too, on a
        shorter time constant — an instant 0-to-1 throttle is just as
        artificial as an instant stick deflection.

        Buttons are deliberately excluded: they are genuinely binary, and
        "half pressed" is not a thing a gamepad can express.
        """
        cur = self._current
        vel = self._velocity
        stick_t = self.cfg.stick_smooth_time
        trig_t = self.cfg.trigger_smooth_time
        max_speed = self.cfg.stick_slew_rate
        # Bound dt at the nominal tick period. Scheduling jitter occasionally
        # hands us a longer dt, and allowing the step limit to scale with it
        # would let a late tick emit a visibly larger jump — precisely the
        # burst this filter exists to prevent. Erring short just means the axis
        # moves fractionally slower after a late tick, which is invisible.
        dt = min(dt, 1.0 / self.cfg.tick_hz)

        lx, vel["lx"] = _smooth_damp(cur.lx, target.lx, vel["lx"], stick_t, max_speed, dt)
        ly, vel["ly"] = _smooth_damp(cur.ly, target.ly, vel["ly"], stick_t, max_speed, dt)
        rx, vel["rx"] = _smooth_damp(cur.rx, target.rx, vel["rx"], stick_t, max_speed, dt)
        ry, vel["ry"] = _smooth_damp(cur.ry, target.ry, vel["ry"], stick_t, max_speed, dt)
        lt, vel["lt"] = _smooth_damp(cur.lt, target.lt, vel["lt"], trig_t, max_speed, dt)
        rt, vel["rt"] = _smooth_damp(cur.rt, target.rt, vel["rt"], trig_t, max_speed, dt)

        return GamepadState(lx=lx, ly=ly, rx=rx, ry=ry,
                            lt=max(0.0, lt), rt=max(0.0, rt),
                            buttons=target.buttons)

    # -- loop --------------------------------------------------------------

    def run(self) -> None:
        period = 1.0 / self.cfg.tick_hz
        with high_resolution_timers():
            next_tick = time.perf_counter()
            last = next_tick
            while not self._stop.is_set():
                now = time.perf_counter()
                dt = min(now - last, 0.1)  # clamp so a stall can't fling the sticks
                last = now

                mode = self.supervisor.mode
                if mode == "stopped":
                    target = GamepadState()
                    self._current = target
                    self._reset_velocity()
                    self.pad.apply(target)
                elif mode == "human":
                    # Pass the human's input straight through, unsmoothed —
                    # filtering a person's own thumbs would feel like lag.
                    target = self.supervisor.human_state()
                    self._current = target
                    # Drop stored velocity so handing control back to the agent
                    # doesn't fling the sticks with momentum from before.
                    self._reset_velocity()
                    self.pad.apply(target)
                else:
                    snap = self.bus.snapshot()
                    desired = self.render(snap, dt)
                    previous = self._current
                    self._current = self._slew(desired, dt)
                    self.pad.apply(self._current)
                    self.stats.max_axis_step = max(
                        self.stats.max_axis_step,
                        abs(self._current.lx - previous.lx),
                        abs(self._current.ly - previous.ly),
                        abs(self._current.rx - previous.rx),
                        abs(self._current.ry - previous.ry),
                        abs(self._current.lt - previous.lt),
                        abs(self._current.rt - previous.rt),
                    )

                    self.stats.agent_ticks += 1
                    # "Starved" means nothing is commanded at all — not merely
                    # that the rendered pad happens to be neutral. A converged
                    # aim legitimately holds the stick at zero, and that is the
                    # controller doing its job, not a gap in the commands.
                    commanded = (
                        snap.move is not None
                        or snap.aim is not None
                        or snap.left_trigger is not None
                        or snap.right_trigger is not None
                        or bool(snap.holds)
                        or bool(snap.scheduled)
                    )
                    if snap.idling:
                        # Holding still on purpose is not starvation.
                        self.stats.idle_by_choice_ticks += 1
                        self._idle_since = 0.0
                    elif not commanded:
                        self.stats.idle_ticks += 1
                        self._idle_since = self._idle_since or now
                    elif self._idle_since:
                        self.stats.longest_idle_ms = max(
                            self.stats.longest_idle_ms,
                            (now - self._idle_since) * 1000,
                        )
                        self._idle_since = 0.0

                self.stats.ticks += 1
                self.stats.mode = mode
                self.stats.state = self._current

                next_tick += period
                slack = next_tick - time.perf_counter()
                if slack > 0:
                    time.sleep(slack)
                else:
                    self.stats.late_ticks += 1
                    self.stats.max_jitter_ms = max(self.stats.max_jitter_ms, -slack * 1000)
                    # Fell behind — resync rather than sprint to catch up.
                    next_tick = time.perf_counter()

        with contextlib.suppress(Exception):
            self.pad.reset()
