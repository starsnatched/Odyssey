"""The fast loop's rendering rules, including the headline safety property:
a brain that stops talking must not leave the sticks held down.
"""

from __future__ import annotations

import time

from odyssey.config import ControlConfig
from odyssey.control import ControlLoop
from odyssey.gamepad import NullPad
from odyssey.intents import ComboStep, IntentBus


class FakeSupervisor:
    def __init__(self, mode: str = "agent") -> None:
        self._mode = mode

    @property
    def mode(self) -> str:
        return self._mode

    def human_state(self):  # pragma: no cover - unused in these tests
        from odyssey.gamepad import GamepadState
        return GamepadState()


def make_loop(**overrides) -> tuple[ControlLoop, IntentBus]:
    cfg = ControlConfig(**overrides)
    bus = IntentBus(default_ttl=cfg.default_intent_ttl_s)
    loop = ControlLoop(cfg, bus, NullPad(), FakeSupervisor())
    return loop, bus


def test_move_intent_becomes_left_stick():
    loop, bus = make_loop()
    bus.set_move(0.5, -0.25, duration_ms=5000)
    state = loop.render(bus.snapshot(), dt=0.008)
    assert state.lx == 0.5
    assert state.ly == -0.25


def test_no_intents_renders_a_neutral_pad():
    loop, bus = make_loop()
    assert loop.render(bus.snapshot(), dt=0.008).is_neutral()


def test_expired_intents_render_neutral():
    """If the brain stalls, every input must fall away on its own."""
    loop, bus = make_loop()
    bus.set_move(1.0, 1.0, duration_ms=30)
    bus.hold_button("A", duration_ms=30)
    bus.set_trigger("RT", 1.0, duration_ms=30)
    assert not loop.render(bus.snapshot(), dt=0.008).is_neutral()

    time.sleep(0.07)
    assert loop.render(bus.snapshot(), dt=0.008).is_neutral()


def test_aim_drives_the_right_stick_toward_the_target():
    loop, bus = make_loop(aim_gain=2.0, aim_max_speed=1.0, aim_deadzone=0.01)
    # Target to the lower-right of centre.
    bus.set_aim_target(0.9, 0.8, duration_ms=5000)
    state = loop.render(bus.snapshot(), dt=0.008)
    assert state.rx > 0, "target right of centre should push the stick right"
    assert state.ry < 0, "target below centre should push the stick down"


def test_aim_within_deadzone_does_not_jitter():
    loop, bus = make_loop(aim_deadzone=0.05)
    bus.set_aim_target(0.51, 0.5, duration_ms=5000)
    state = loop.render(bus.snapshot(), dt=0.008)
    assert state.rx == 0.0 and state.ry == 0.0


def test_aim_deflection_is_capped():
    loop, bus = make_loop(aim_gain=10.0, aim_max_speed=0.5)
    bus.set_aim_target(1.0, 0.5, duration_ms=5000)
    state = loop.render(bus.snapshot(), dt=0.008)
    assert abs(state.rx) <= 0.5


def test_aim_converges_over_repeated_ticks():
    """The dead-reckoning loop should settle, not oscillate or run away."""
    loop, bus = make_loop(aim_gain=2.0, aim_max_speed=1.0, aim_deadzone=0.01,
                          aim_rate=1.4)
    bus.set_aim_target(0.9, 0.5, duration_ms=60)
    snap = bus.snapshot()

    for _ in range(400):  # ~3 seconds at 125 Hz
        loop.render(snap, dt=0.008)

    assert loop._aim.target is not None
    # Started 0.4 from centre; should end up close to it.
    assert abs(loop._aim.target[0] - 0.5) < 0.05


def test_open_loop_look_passes_through():
    loop, bus = make_loop()
    bus.set_look(0.3, -0.4, duration_ms=5000)
    state = loop.render(bus.snapshot(), dt=0.008)
    assert state.rx == 0.3
    assert state.ry == -0.4


def test_scheduled_tap_is_pressed_only_inside_its_window():
    loop, bus = make_loop()
    bus.tap(button="A", hold_ms=60)

    assert "A" in loop.render(bus.snapshot(), dt=0.008).buttons
    time.sleep(0.09)
    assert "A" not in loop.render(bus.snapshot(), dt=0.008).buttons


def test_combo_steps_do_not_overlap():
    loop, bus = make_loop()
    bus.combo([ComboStep(button="A", hold_ms=50),
               ComboStep(button="B", hold_ms=50)], label="t")

    first = loop.render(bus.snapshot(), dt=0.008).buttons
    assert first == frozenset({"A"})
    time.sleep(0.07)
    second = loop.render(bus.snapshot(), dt=0.008).buttons
    assert "A" not in second


def test_scheduled_trigger_overrides_a_lower_held_level():
    loop, bus = make_loop()
    bus.set_trigger("RT", 0.3, duration_ms=5000)
    bus.tap(trigger="RT", hold_ms=100, value=1.0)
    state = loop.render(bus.snapshot(), dt=0.008)
    assert state.rt == 1.0


def test_slew_limits_stick_movement_per_tick():
    loop, bus = make_loop(stick_slew_rate=4.0)
    target = loop.render(bus.snapshot(), dt=0.008)
    bus.set_move(1.0, 0.0, duration_ms=5000)
    target = loop.render(bus.snapshot(), dt=0.008)

    stepped = loop._slew(target, dt=0.008)
    # 4.0 per second * 8 ms = 0.032 max movement.
    assert 0 < stepped.lx <= 0.033


def test_slew_does_not_smooth_buttons_or_triggers():
    loop, bus = make_loop(stick_slew_rate=1.0)
    bus.hold_button("A", duration_ms=5000)
    bus.set_trigger("RT", 1.0, duration_ms=5000)
    target = loop.render(bus.snapshot(), dt=0.008)
    stepped = loop._slew(target, dt=0.008)
    assert stepped.rt == 1.0
    assert "A" in stepped.buttons
