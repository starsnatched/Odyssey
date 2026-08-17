"""A one-line live telemetry readout.

Deliberately a single line rewritten in place, so ordinary log records can
scroll above it without the two fighting over the terminal. When something is
wrong with this agent it is almost always visible here: frames stalling, the
brain going quiet, or the pad pinned in a corner.
"""

from __future__ import annotations

import shutil
import sys
import threading
import time

_BAR = "▁▂▃▄▅▆▇█"


def _stick(x: float, y: float) -> str:
    """Compact 2-char rendering of a stick position."""
    def axis(v: float) -> str:
        idx = int((max(-1.0, min(1.0, v)) + 1.0) / 2.0 * (len(_BAR) - 1))
        return _BAR[idx]
    return axis(x) + axis(y)


def _level(v: float) -> str:
    idx = int(max(0.0, min(1.0, v)) * (len(_BAR) - 1))
    return _BAR[idx]


class Hud(threading.Thread):
    def __init__(self, app, interval: float = 0.25) -> None:
        super().__init__(name="odyssey-hud", daemon=True)
        self.app = app
        self.interval = interval
        self._stop = threading.Event()
        self._last_plan = ""
        self._last_len = 0

    def stop(self) -> None:
        self._stop.set()
        self._clear()

    def _clear(self) -> None:
        if self._last_len:
            sys.stdout.write("\r" + " " * self._last_len + "\r")
            sys.stdout.flush()
            self._last_len = 0

    def _compose(self) -> str:
        app = self.app
        stats = app.control.stats
        state = stats.state
        brain = app.brain

        mode = stats.mode
        badge = {"agent": "AGENT", "human": "HUMAN", "stopped": "STOP "}.get(mode, mode)

        pad = "--/--"
        if state is not None:
            pad = (
                f"L{_stick(state.lx, state.ly)} R{_stick(state.rx, state.ry)} "
                f"T{_level(state.lt)}{_level(state.rt)}"
            )
            if state.buttons:
                pad += " " + "+".join(sorted(state.buttons))[:24]

        parts = [
            f"[{badge}]",
            f"cap {app.capture_fps:5.1f}fps",
            f"tx {brain.send_fps:4.1f}fps",
            # Screen-to-action, not just network round trip.
            f"react {brain.last_reaction_ms:6.0f}ms" if brain.last_reaction_ms
            else "react   ---",
            f"skills {brain.dispatcher.calls:4d}",
            pad,
        ]
        # Starved time: pad neutral while the agent was meant to be driving.
        # Rising numbers here are what "choppy" looks like as a measurement.
        if stats.agent_ticks:
            parts.append(f"starved {stats.idle_fraction * 100:4.1f}%")
        if app.control.stats.late_ticks:
            parts.append(f"late {stats.late_ticks}")
        if brain.state != "live":
            parts.append(f"link:{brain.state}")
        if app.supervisor.deadman_tripped:
            parts.append("DEADMAN")
        return "  ".join(parts)

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                plan = self.app.brain.dispatcher.plan
                if plan and plan != self._last_plan:
                    self._clear()
                    print(f"  plan: {plan}")
                    self._last_plan = plan

                line = self._compose()
                width = shutil.get_terminal_size((120, 24)).columns - 1
                line = line[:width]
                padding = max(0, self._last_len - len(line))
                sys.stdout.write("\r" + line + " " * padding)
                sys.stdout.flush()
                self._last_len = len(line)
            except Exception:  # noqa: BLE001 - the HUD must never kill a run
                pass
            time.sleep(self.interval)
