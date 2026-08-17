"""Virtual Xbox 360 controller output.

The agent's entire motor system is here. `GamepadState` is a plain value type
describing what the pad should look like right now; a backend is responsible
for making that true. Keeping state declarative (rather than a stream of
press/release events) means the control loop can recompute the whole pad from
scratch every tick and never leak a stuck button.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field, replace

from . import xinput

log = logging.getLogger(__name__)

# Canonical button names, shared by the model-facing tool schema, the physical
# pad reader, and the virtual output. One vocabulary everywhere.
BUTTON_NAMES: tuple[str, ...] = (
    "A", "B", "X", "Y",
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_THUMB", "RIGHT_THUMB",
    "START", "BACK", "GUIDE",
    "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT",
)

# Human-friendly aliases the model is likely to reach for anyway. Accepting
# them is cheaper than fighting the model's vocabulary.
BUTTON_ALIASES: dict[str, str] = {
    "LB": "LEFT_SHOULDER", "RB": "RIGHT_SHOULDER",
    "L1": "LEFT_SHOULDER", "R1": "RIGHT_SHOULDER",
    "LS": "LEFT_THUMB", "RS": "RIGHT_THUMB",
    "L3": "LEFT_THUMB", "R3": "RIGHT_THUMB",
    "UP": "DPAD_UP", "DOWN": "DPAD_DOWN",
    "LEFT": "DPAD_LEFT", "RIGHT": "DPAD_RIGHT",
    "MENU": "START", "VIEW": "BACK", "SELECT": "BACK",
    "HOME": "GUIDE", "XBOX": "GUIDE",
}


def normalize_button(name: str) -> str | None:
    """Map whatever the model said onto a canonical button name."""
    key = name.strip().upper().replace(" ", "_").replace("-", "_")
    key = BUTTON_ALIASES.get(key, key)
    if key.startswith("XUSB_GAMEPAD_"):
        key = key[len("XUSB_GAMEPAD_"):]
    return key if key in BUTTON_NAMES else None


def _clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return low if value < low else high if value > high else value


@dataclass(slots=True)
class GamepadState:
    """Complete desired pad state. All sticks -1..1, triggers 0..1.

    Stick convention matches XInput: +y is up/forward, +x is right.
    """

    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: frozenset[str] = field(default_factory=frozenset)

    def clamped(self) -> GamepadState:
        return replace(
            self,
            lx=_clamp(self.lx), ly=_clamp(self.ly),
            rx=_clamp(self.rx), ry=_clamp(self.ry),
            lt=_clamp(self.lt, 0.0, 1.0), rt=_clamp(self.rt, 0.0, 1.0),
            buttons=frozenset(b for b in self.buttons if b in BUTTON_NAMES),
        )

    def is_neutral(self) -> bool:
        return (
            not self.buttons
            and max(abs(self.lx), abs(self.ly), abs(self.rx), abs(self.ry),
                    self.lt, self.rt) < 1e-3
        )

    @classmethod
    def from_reading(cls, r: "xinput.PadReading") -> GamepadState:
        """Mirror a physical pad reading, for human-takeover pass-through."""
        return cls(lx=r.lx, ly=r.ly, rx=r.rx, ry=r.ry, lt=r.lt, rt=r.rt,
                   buttons=frozenset(b for b in r.buttons if b in BUTTON_NAMES))


class PadBackend:
    """Interface for something that can be made to look like a gamepad."""

    name = "abstract"

    def apply(self, state: GamepadState) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def reset(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        self.reset()


class NullPad(PadBackend):
    """Dry-run backend: records state, drives nothing.

    Lets the whole agent be exercised on a machine without the ViGEmBus driver,
    which is also how the test suite runs.
    """

    name = "null"

    def __init__(self) -> None:
        self.state = GamepadState()
        self.applies = 0
        self.history: list[GamepadState] = []

    def apply(self, state: GamepadState) -> None:
        self.state = state
        self.applies += 1
        # Keep a short tail for the HUD / debugging, not the whole session.
        self.history.append(state)
        if len(self.history) > 256:
            del self.history[:128]

    def reset(self) -> None:
        self.apply(GamepadState())


class VirtualXbox360Pad(PadBackend):
    """Real virtual controller, via vgamepad + the ViGEmBus kernel driver."""

    name = "vgamepad"

    def __init__(self) -> None:
        # vgamepad allocates and connects to the ViGEmBus driver at *import*
        # time via a module-level `VBUS = VBus()` singleton, not on
        # construction. So a missing driver surfaces here as a driver-level
        # error rather than ImportError, and catching only ImportError would
        # let it escape and kill the process instead of degrading to dry-run.
        try:
            import vgamepad as vg
        except ImportError as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "vgamepad is not installed. Install it with "
                '`uv pip install -e ".[pad]"` (Windows only).'
            ) from exc
        except Exception as exc:  # noqa: BLE001 - pragma: no cover
            raise RuntimeError(
                "vgamepad imported but could not reach the ViGEmBus driver "
                f"({type(exc).__name__}: {exc}). Install ViGEmBus 1.22.0 — "
                "see README.md."
            ) from exc

        # Snapshot which XInput slots are busy *before* we add ours, so the
        # takeover reader can tell the human's pad from the agent's own output.
        self._slots_before = xinput.connected_slots()

        try:
            self._vg = vg
            self._pad = vg.VX360Gamepad()
        except Exception as exc:  # noqa: BLE001 - driver-level failure
            raise RuntimeError(
                "Could not create a virtual Xbox 360 pad. The ViGEmBus driver "
                "is most likely missing — see README.md for the install step."
            ) from exc

        self._button_enum = {
            name: getattr(vg.XUSB_BUTTON, f"XUSB_GAMEPAD_{name}")
            for name in BUTTON_NAMES
            if hasattr(vg.XUSB_BUTTON, f"XUSB_GAMEPAD_{name}")
        }
        missing = set(BUTTON_NAMES) - set(self._button_enum)
        if missing:
            log.warning("vgamepad has no enum for: %s", ", ".join(sorted(missing)))

        self._last = GamepadState()
        self._virtual_slot: int | None = None
        self.reset()

    def detect_virtual_slot(self) -> int | None:
        """Which XInput slot our own virtual pad landed in.

        Called after the pad has been active long enough for Windows to enumerate
        it. Everything else is presumed to be a human's controller.
        """
        if self._virtual_slot is None:
            new_slots = xinput.connected_slots() - self._slots_before
            if len(new_slots) == 1:
                self._virtual_slot = next(iter(new_slots))
                log.info("virtual pad occupies XInput slot %d", self._virtual_slot)
        return self._virtual_slot

    def apply(self, state: GamepadState) -> None:
        state = state.clamped()
        pad = self._pad

        if (state.lx, state.ly) != (self._last.lx, self._last.ly):
            pad.left_joystick_float(x_value_float=state.lx, y_value_float=state.ly)
        if (state.rx, state.ry) != (self._last.rx, self._last.ry):
            pad.right_joystick_float(x_value_float=state.rx, y_value_float=state.ry)
        if state.lt != self._last.lt:
            pad.left_trigger_float(value_float=state.lt)
        if state.rt != self._last.rt:
            pad.right_trigger_float(value_float=state.rt)

        for name in state.buttons - self._last.buttons:
            enum = self._button_enum.get(name)
            if enum is not None:
                pad.press_button(button=enum)
        for name in self._last.buttons - state.buttons:
            enum = self._button_enum.get(name)
            if enum is not None:
                pad.release_button(button=enum)

        # One USB report per tick, regardless of how much changed.
        pad.update()
        self._last = state

    def reset(self) -> None:
        self._pad.reset()
        self._pad.update()
        self._last = GamepadState()


def create_pad(dry_run: bool = False) -> PadBackend:
    """Pick a backend, degrading to dry-run rather than refusing to start."""
    if dry_run or sys.platform != "win32":
        if sys.platform != "win32":
            log.warning("not on Windows; using dry-run pad")
        return NullPad()
    try:
        return VirtualXbox360Pad()
    except RuntimeError as exc:
        log.error("%s", exc)
        log.warning("continuing in dry-run mode — no input will reach the game")
        return NullPad()
