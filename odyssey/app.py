"""Wiring — starts the loops, keeps them apart, and shuts them down cleanly.

The threading model is the design. Capture, control, and supervision each own a
thread so that none of them can be delayed by the network; the brain owns an
asyncio loop because it is entirely I/O. The only shared state between the fast
and slow halves is the intent bus, and every field on it expires.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time

from .brain import Brain
from .capture import CaptureThread, LatestFrame, enable_dpi_awareness
from .config import Config
from .control import ControlLoop
from .gamepad import create_pad
from .hud import Hud
from .intents import IntentBus
from .safety import Supervisor

log = logging.getLogger(__name__)


class Odyssey:
    """One running agent."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.started_at = time.perf_counter()

        self.latest = LatestFrame()
        self.bus = IntentBus(
            default_ttl=cfg.control.default_intent_ttl_s,
            max_ttl=cfg.control.max_intent_ttl_s,
            sustain_margin=cfg.control.sustain_margin,
            sustain=cfg.control.sustain_intents,
            precision_threshold=cfg.control.precision_threshold_s,
        )
        self.pad = create_pad(dry_run=cfg.dry_run)
        self.supervisor = Supervisor(cfg.safety, self.bus)
        self.control = ControlLoop(cfg.control, self.bus, self.pad, self.supervisor)
        self.capture = CaptureThread(cfg.capture, self.latest)
        self.brain = Brain(cfg, self.latest, self.bus, self.supervisor, app=self)
        self.hud: Hud | None = Hud(self) if cfg.hud else None

    @property
    def capture_fps(self) -> float:
        return self.capture.fps

    # -- lifecycle ---------------------------------------------------------

    def start_threads(self) -> None:
        enable_dpi_awareness()
        self.capture.start()
        self.control.start()
        self.supervisor.start()

        # Windows needs a moment to enumerate the virtual pad. Once it appears,
        # tell the supervisor to ignore that slot, or it will mistake the
        # agent's own output for a human grabbing the controller and
        # immediately hand control to "the human" — who is us.
        detect = getattr(self.pad, "detect_virtual_slot", None)
        if detect is not None:
            def _claim_slot() -> None:
                for _ in range(20):
                    time.sleep(0.1)
                    slot = detect()
                    if slot is not None:
                        self.supervisor.exclude_slots.add(slot)
                        return
                log.warning(
                    "could not identify our own XInput slot; human takeover "
                    "may misfire. Pass --no-takeover to disable it."
                )

            threading.Thread(target=_claim_slot, name="odyssey-slot-detect",
                             daemon=True).start()

        if self.hud is not None:
            self.hud.start()

    async def run(self) -> None:
        self.start_threads()
        log.info(
            "odyssey up: capture=%s pad=%s control=%.0fHz vision=%.1ffps model=%s",
            self.capture.backend_name or self.cfg.capture.backend,
            self.pad.name, self.cfg.control.tick_hz,
            self.cfg.vision.send_fps, self.cfg.model.model,
        )

        brain_task = asyncio.create_task(self.brain.run(), name="brain")
        panic_task = asyncio.create_task(self._watch_panic(), name="panic")
        try:
            done, _ = await asyncio.wait(
                {brain_task, panic_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                # Surface a brain crash rather than exiting silently.
                exc = task.exception()
                if exc is not None:
                    raise exc
        finally:
            for task in (brain_task, panic_task):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def _watch_panic(self) -> None:
        while not self.supervisor.panic_requested.is_set():
            await asyncio.sleep(0.05)
        log.warning("panic key pressed — shutting down")

    def shutdown(self) -> None:
        log.info("shutting down")
        self.brain.stop()
        self.bus.stop_all()
        if self.hud is not None:
            self.hud.stop()
        self.supervisor.stop()
        self.control.stop()
        self.capture.stop()

        # Let the control loop run one more tick so the neutral state actually
        # reaches the driver before we tear the pad down.
        self.control.join(timeout=1.0)
        self.capture.join(timeout=1.0)
        with contextlib.suppress(Exception):
            self.pad.close()

        log.info(
            "session over: %.0fs, %d frames captured, %d sent, %d turns, %d skills",
            time.perf_counter() - self.started_at,
            self.capture.frames_captured, self.brain.frames_sent,
            self.brain.turns, self.brain.dispatcher.calls,
        )
