"""Ways to take control back from the agent.

An autonomous process holding a game controller needs more than a Ctrl-C. This
module provides three independent stops, in increasing severity:

1. **Human takeover.** Touch the real controller and the agent yields mid-motion.
   Let go, and it resumes a moment later. No keyboard, no alt-tab.
2. **Deadman.** If the brain goes silent — crashed session, network stall, model
   refusing to answer — every input is dropped rather than left held down.
3. **Panic key.** One key releases everything and tears the whole agent down.

These are layered on top of the per-intent TTLs in `intents.py`, which already
make "brain stops talking" degrade to "pad goes neutral" within ~1.5 s.
"""

from __future__ import annotations

import logging
import threading
import time

from . import xinput
from .gamepad import GamepadState
from .intents import IntentBus

log = logging.getLogger(__name__)

MODE_AGENT = "agent"
MODE_HUMAN = "human"
MODE_STOPPED = "stopped"


class Supervisor(threading.Thread):
    """Watches the human and the brain, and owns the control mode."""

    def __init__(self, cfg, bus: IntentBus) -> None:  # cfg: SafetyConfig
        super().__init__(name="odyssey-supervisor", daemon=True)
        self.cfg = cfg
        self.bus = bus
        self._stop = threading.Event()
        self._lock = threading.Lock()

        self._mode = MODE_AGENT
        self._human = GamepadState()
        self._human_until = 0.0
        self._brain_seen_at = 0.0
        self._deadman_tripped = False

        # XInput slots to ignore because they are our own virtual pad.
        self.exclude_slots: set[int] = set()
        self.panic_requested = threading.Event()
        self.takeover_count = 0

    # -- state -------------------------------------------------------------

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    def human_state(self) -> GamepadState:
        with self._lock:
            return self._human

    @property
    def deadman_tripped(self) -> bool:
        with self._lock:
            return self._deadman_tripped

    def note_brain_activity(self) -> None:
        """Called by the brain whenever the model says anything at all."""
        with self._lock:
            self._brain_seen_at = time.perf_counter()
            if self._deadman_tripped:
                log.info("brain is responding again; deadman cleared")
                self._deadman_tripped = False

    def request_stop(self, reason: str = "requested") -> None:
        log.warning("stopping agent: %s", reason)
        with self._lock:
            self._mode = MODE_STOPPED
        self.bus.stop_all()

    def stop(self) -> None:
        self._stop.set()

    # -- loop --------------------------------------------------------------

    def _physical_slots(self) -> list[int]:
        return [s for s in xinput.connected_slots() if s not in self.exclude_slots]

    def run(self) -> None:
        period = 1.0 / max(self.cfg.input_poll_hz, 1.0)
        if not xinput.xinput_available():
            log.warning("XInput unavailable; human takeover is disabled")

        while not self._stop.is_set():
            now = time.perf_counter()

            if xinput.is_key_down(self.cfg.panic_vk):
                self.panic_requested.set()
                self.request_stop("panic key pressed")
                return

            # -- human takeover
            reading = None
            for slot in self._physical_slots():
                candidate = xinput.read_slot(slot)
                if candidate.connected and candidate.activity >= self.cfg.takeover_stick_threshold:
                    reading = candidate
                    break

            with self._lock:
                if self._mode != MODE_STOPPED:
                    if reading is not None:
                        if self._mode != MODE_HUMAN:
                            self.takeover_count += 1
                            log.info("human took over")
                        self._mode = MODE_HUMAN
                        self._human = GamepadState.from_reading(reading)
                        self._human_until = now + self.cfg.takeover_release_s
                    elif self._mode == MODE_HUMAN:
                        # Keep mirroring the pad through the grace period so a
                        # brief release doesn't hand control back mid-manoeuvre.
                        for slot in self._physical_slots():
                            live = xinput.read_slot(slot)
                            if live.connected:
                                self._human = GamepadState.from_reading(live)
                                break
                        if now >= self._human_until:
                            self._mode = MODE_AGENT
                            self._human = GamepadState()
                            log.info("control returned to agent")

                # -- deadman
                if (
                    self._brain_seen_at
                    and not self._deadman_tripped
                    and now - self._brain_seen_at > self.cfg.deadman_timeout_s
                ):
                    self._deadman_tripped = True
                    log.error(
                        "brain silent for %.1fs — releasing all inputs",
                        now - self._brain_seen_at,
                    )
                    tripped = True
                else:
                    tripped = False

            # bus.stop_all takes its own lock; don't call it while holding ours.
            if tripped:
                self.bus.stop_all()

            time.sleep(period)
