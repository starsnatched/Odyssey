"""Reading the *physical* Xbox controller, via XInput through ctypes.

This exists for human takeover: the moment a person touches the real pad, the
agent must get out of the way. No third-party dependency is used here because
XInput is a two-struct C API and going direct keeps the poll cost near zero.

Note the awkward interaction this module has to survive: the virtual pad the
agent creates is *itself* an XInput device and will occupy a slot. See
`connected_slots` and its use in `gamepad.py`.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field

# Bitmasks from XInput.h.
BUTTON_MASKS: dict[str, int] = {
    "DPAD_UP": 0x0001,
    "DPAD_DOWN": 0x0002,
    "DPAD_LEFT": 0x0004,
    "DPAD_RIGHT": 0x0008,
    "START": 0x0010,
    "BACK": 0x0020,
    "LEFT_THUMB": 0x0040,
    "RIGHT_THUMB": 0x0080,
    "LEFT_SHOULDER": 0x0100,
    "RIGHT_SHOULDER": 0x0200,
    "A": 0x1000,
    "B": 0x2000,
    "X": 0x4000,
    "Y": 0x8000,
}

XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE = 7849
XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE = 8689
XINPUT_GAMEPAD_TRIGGER_THRESHOLD = 30

ERROR_SUCCESS = 0
ERROR_DEVICE_NOT_CONNECTED = 1167


class _XInputGamepad(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_ushort),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]


class _XInputState(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.c_ulong),
        ("Gamepad", _XInputGamepad),
    ]


def _load_xinput() -> ctypes.WinDLL | None:
    if sys.platform != "win32":
        return None
    # 1_4 ships with Windows 8+; the others are legacy redistributables.
    for name in ("xinput1_4", "xinput1_3", "xinput9_1_0"):
        try:
            return ctypes.WinDLL(name)
        except OSError:
            continue
    return None


_XINPUT = _load_xinput()


@dataclass(slots=True)
class PadReading:
    """A normalized snapshot of a physical controller."""

    connected: bool = False
    packet: int = 0
    buttons: frozenset[str] = field(default_factory=frozenset)
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0

    @property
    def activity(self) -> float:
        """Rough magnitude of human input, used to trigger takeover."""
        sticks = max(
            (self.lx**2 + self.ly**2) ** 0.5,
            (self.rx**2 + self.ry**2) ** 0.5,
        )
        return max(sticks, self.lt, self.rt, 1.0 if self.buttons else 0.0)


def _apply_radial_deadzone(x: int, y: int, deadzone: int) -> tuple[float, float]:
    """Scale a stick past its deadzone so it still reaches full deflection.

    A naive per-axis deadzone makes diagonals feel wrong and clips magnitude;
    the radial form is what XInput's own documentation recommends.
    """
    magnitude = (x * x + y * y) ** 0.5
    if magnitude <= deadzone:
        return 0.0, 0.0
    # Normalize the *direction*, then remap [deadzone, 32767] onto [0, 1].
    max_magnitude = 32767.0
    magnitude = min(magnitude, max_magnitude)
    scaled = (magnitude - deadzone) / (max_magnitude - deadzone)
    norm_x = x / magnitude if magnitude else 0.0
    norm_y = y / magnitude if magnitude else 0.0
    return norm_x * scaled, norm_y * scaled


def read_slot(index: int, *, deadzones: bool = True) -> PadReading:
    """Read one XInput slot (0-3). Returns a disconnected reading on failure."""
    if _XINPUT is None:
        return PadReading()
    state = _XInputState()
    result = _XINPUT.XInputGetState(ctypes.c_uint(index), ctypes.byref(state))
    if result != ERROR_SUCCESS:
        return PadReading()

    pad = state.Gamepad
    buttons = frozenset(
        name for name, mask in BUTTON_MASKS.items() if pad.wButtons & mask
    )
    if deadzones:
        lx, ly = _apply_radial_deadzone(
            pad.sThumbLX, pad.sThumbLY, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE
        )
        rx, ry = _apply_radial_deadzone(
            pad.sThumbRX, pad.sThumbRY, XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE
        )
        lt = pad.bLeftTrigger / 255.0 if pad.bLeftTrigger > XINPUT_GAMEPAD_TRIGGER_THRESHOLD else 0.0
        rt = pad.bRightTrigger / 255.0 if pad.bRightTrigger > XINPUT_GAMEPAD_TRIGGER_THRESHOLD else 0.0
    else:
        lx, ly = pad.sThumbLX / 32767.0, pad.sThumbLY / 32767.0
        rx, ry = pad.sThumbRX / 32767.0, pad.sThumbRY / 32767.0
        lt, rt = pad.bLeftTrigger / 255.0, pad.bRightTrigger / 255.0

    return PadReading(
        connected=True,
        packet=int(state.dwPacketNumber),
        buttons=buttons,
        lx=lx, ly=ly, rx=rx, ry=ry, lt=lt, rt=rt,
    )


def connected_slots() -> set[int]:
    """Which of the four XInput slots currently have a device."""
    if _XINPUT is None:
        return set()
    found: set[int] = set()
    state = _XInputState()
    for i in range(4):
        if _XINPUT.XInputGetState(ctypes.c_uint(i), ctypes.byref(state)) == ERROR_SUCCESS:
            found.add(i)
    return found


def is_key_down(vk: int) -> bool:
    """True if a virtual-key is currently held, anywhere (not just focused).

    Used for the panic key, which has to work while the *game* has focus.
    """
    if sys.platform != "win32":
        return False
    # High-order bit of the return value means "currently down".
    return bool(ctypes.windll.user32.GetAsyncKeyState(ctypes.c_int(vk)) & 0x8000)


def xinput_available() -> bool:
    return _XINPUT is not None
