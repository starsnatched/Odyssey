"""The fast loop's rendering rules, including the headline safety property:
a brain that stops talking must not leave the sticks held down.
"""

from __future__ import annotations

import time

import pytest

from odyssey.config import ControlConfig
from odyssey.control import ControlLoop
from odyssey.gamepad import GamepadState, NullPad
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


def make_loop(sustain: bool = False, **overrides) -> tuple[ControlLoop, IntentBus]:
    """Most control tests want literal durations, so sustain is off by default
    here; the tests that care about sustained inputs opt back in."""
    cfg = ControlConfig(**overrides)
    bus = IntentBus(
        default_ttl=cfg.default_intent_ttl_s,
        max_ttl=cfg.max_intent_ttl_s,
        sustain=sustain,
    )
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


def _drive(loop: ControlLoop, bus: IntentBus, ticks: int, dt: float = 0.008
           ) -> list[GamepadState]:
    """Run the loop's render+smooth pipeline and record every tick."""
    states = []
    for _ in range(ticks):
        target = loop.render(bus.snapshot(), dt=dt)
        loop._current = loop._slew(target, dt=dt)
        states.append(loop._current)
    return states


def test_stick_never_jumps_in_a_single_tick():
    """The anti-burst guarantee: a large commanded change must arrive as a
    curve across many ticks, never as one step."""
    loop, bus = make_loop()  # shipping defaults
    ceiling = loop.cfg.stick_slew_rate * 0.008
    bus.set_move(1.0, 0.0, duration_ms=5000)
    states = _drive(loop, bus, 60)

    deltas = [abs(b.lx - a.lx) for a, b in zip(states, states[1:])]
    assert max(deltas) <= ceiling * 1.001, f"single-tick jump of {max(deltas):.4f}"
    assert states[-1].lx == pytest.approx(1.0, abs=0.02), "must still converge"


def test_motion_eases_in_rather_than_starting_at_full_speed():
    """A linear ramp starts at maximum velocity, which reads as a twitch. The
    critically damped filter should start gently and accelerate."""
    loop, bus = make_loop(stick_smooth_time=0.09)
    bus.set_move(1.0, 0.0, duration_ms=5000)
    states = _drive(loop, bus, 12)

    deltas = [abs(b.lx - a.lx) for a, b in zip(states, states[1:])]
    assert deltas[0] < deltas[3], "should ease in, not start at full speed"


def test_motion_does_not_overshoot():
    """Critically damped means it settles without oscillating past the target,
    which would show up in-game as the stick wobbling after every command."""
    loop, bus = make_loop(stick_smooth_time=0.09)
    bus.set_move(1.0, 0.0, duration_ms=5000)
    states = _drive(loop, bus, 80)
    assert max(s.lx for s in states) <= 1.0001


def test_triggers_are_smoothed_too():
    """An instant 0-to-1 throttle is as artificial as an instant stick."""
    loop, bus = make_loop(trigger_smooth_time=0.06)
    bus.set_trigger("RT", 1.0, duration_ms=5000)
    states = _drive(loop, bus, 40)
    assert 0.0 < states[0].rt < 1.0, "trigger must not snap on the first tick"
    assert states[-1].rt == pytest.approx(1.0, abs=0.02)
    assert all(s.rt >= 0.0 for s in states)


def test_buttons_are_not_smoothed():
    """Buttons are genuinely binary; 'half pressed' is not expressible."""
    loop, bus = make_loop()
    bus.hold_button("A", duration_ms=5000)
    target = loop.render(bus.snapshot(), dt=0.008)
    assert "A" in loop._slew(target, dt=0.008).buttons


def test_returning_to_neutral_is_also_smooth():
    """Expiry must fade, not cut out."""
    loop, bus = make_loop()  # shipping defaults
    ceiling = loop.cfg.stick_slew_rate * 0.008
    bus.set_move(1.0, 0.0, duration_ms=5000)
    _drive(loop, bus, 80)
    bus.stop_all()
    states = _drive(loop, bus, 60)

    deltas = [abs(b.lx - a.lx) for a, b in zip(states, states[1:])]
    assert max(deltas) <= ceiling * 1.001, "release must not be a single-tick drop"
    assert states[-1].lx == pytest.approx(0.0, abs=0.02)


def test_handing_control_back_does_not_carry_stale_velocity():
    loop, bus = make_loop()
    bus.set_move(1.0, 0.0, duration_ms=5000)
    _drive(loop, bus, 5)
    assert any(v != 0.0 for v in loop._velocity.values())
    loop._reset_velocity()
    assert all(v == 0.0 for v in loop._velocity.values())


def test_small_movements_are_raised_above_the_controller_deadzone():
    """XInput discards magnitudes under ~0.24, so a 'gentle 0.1 nudge' would
    reach the game as nothing at all."""
    loop, bus = make_loop(stick_min_output=0.26)
    bus.set_move(0.1, 0.0, duration_ms=5000)
    state = loop.render(bus.snapshot(), dt=0.008)
    assert state.lx == pytest.approx(0.26, abs=1e-6)


def test_deadzone_scaling_preserves_direction():
    loop, bus = make_loop(stick_min_output=0.26)
    bus.set_move(0.06, 0.08, duration_ms=5000)  # magnitude 0.1, 3-4-5 triangle
    state = loop.render(bus.snapshot(), dt=0.008)
    assert (state.lx**2 + state.ly**2) ** 0.5 == pytest.approx(0.26, abs=1e-6)
    assert state.ly / state.lx == pytest.approx(0.08 / 0.06, abs=1e-6)


def test_zero_movement_is_never_invented():
    """Scaling rescues commanded movement; it must not create any."""
    loop, bus = make_loop(stick_min_output=0.26)
    bus.set_move(0.0, 0.0, duration_ms=5000)
    assert loop.render(bus.snapshot(), dt=0.008).is_neutral()


def test_large_movements_are_left_alone():
    loop, bus = make_loop(stick_min_output=0.26)
    bus.set_move(0.8, 0.0, duration_ms=5000)
    assert loop.render(bus.snapshot(), dt=0.008).lx == pytest.approx(0.8)


def test_aim_output_clears_the_deadzone_when_closing_in():
    """A proportional controller near its target emits a deflection too small
    to register, and would stall just short of the target forever."""
    loop, bus = make_loop(aim_gain=2.0, aim_deadzone=0.008, aim_min_output=0.26)
    bus.set_aim_target(0.52, 0.5, duration_ms=5000)  # 2% off centre
    state = loop.render(bus.snapshot(), dt=0.008)
    assert abs(state.rx) >= 0.26


def test_precise_move_is_not_stretched_by_sustain():
    """A deliberate 150ms correction must not become a second of drift."""
    bus = IntentBus(default_ttl=3.0, max_ttl=4.0, sustain_margin=1.3)
    bus._gaps.extend([2.0])
    before = time.perf_counter()
    bus.set_move(1.0, 0.0, duration_ms=150, sustain=False)
    assert bus.snapshot().move.expires_at - before == pytest.approx(0.15, abs=0.02)


def test_deliberate_idle_renders_neutral_and_is_flagged():
    """Idling on purpose must be distinguishable from being starved."""
    loop, bus = make_loop()
    bus.set_move(1.0, 1.0, duration_ms=5000)
    bus.idle(duration_ms=5000)
    snap = bus.snapshot()
    assert snap.idling is True
    assert loop.render(snap, dt=0.008).is_neutral()


def test_a_command_cancels_a_deliberate_idle():
    loop, bus = make_loop()
    bus.idle(duration_ms=5000)
    assert bus.snapshot().idling is True
    bus.set_move(1.0, 0.0, duration_ms=5000)
    snap = bus.snapshot()
    assert snap.idling is False
    assert not loop.render(snap, dt=0.008).is_neutral()
