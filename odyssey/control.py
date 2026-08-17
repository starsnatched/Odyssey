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


def _approach(current: float, target: float, max_delta: float) -> float:
    """Move `current` toward `target` by at most `max_delta`."""
    delta = target - current
    if delta > max_delta:
        return current + max_delta
    if delta < -max_delta:
        return current - max_delta
    return target


def _clamp(value: float, limit: float) -> float:
    return -limit if value < -limit else limit if value > limit else value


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

    def stop(self) -> None:
        self._stop.set()

    # -- rendering ---------------------------------------------------------

    def render(self, snap: BusSnapshot, dt: float) -> GamepadState:
        """Turn a bus snapshot into the pad state we want this instant."""
        lx = ly = rx = ry = 0.0
        lt = rt = 0.0
        buttons: set[str] = set()

        if snap.move is not None:
            lx, ly = snap.move.x, snap.move.y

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
            else:
                rx, ry = snap.aim.dx, snap.aim.dy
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
        """Ramp sticks toward the target instead of snapping.

        Snapped sticks read as obviously synthetic and can defeat games' input
        smoothing. Buttons and triggers are left alone — those genuinely are
        instantaneous.
        """
        step = self.cfg.stick_slew_rate * dt
        cur = self._current
        return GamepadState(
            lx=_approach(cur.lx, target.lx, step),
            ly=_approach(cur.ly, target.ly, step),
            rx=_approach(cur.rx, target.rx, step),
            ry=_approach(cur.ry, target.ry, step),
            lt=target.lt, rt=target.rt, buttons=target.buttons,
        )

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
                    self.pad.apply(target)
                elif mode == "human":
                    # Pass the human's input straight through, unsmoothed.
                    target = self.supervisor.human_state()
                    self._current = target
                    self.pad.apply(target)
                else:
                    snap = self.bus.snapshot()
                    desired = self.render(snap, dt)
                    self._current = self._slew(desired, dt)
                    self.pad.apply(self._current)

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
