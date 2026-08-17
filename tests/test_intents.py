"""Intent bus semantics — expiry, slot replacement, and scheduling."""

from __future__ import annotations

import math
import time

import pytest

from odyssey.intents import AimEstimator, ComboStep, IntentBus


def test_move_expires_after_its_duration():
    # sustain=False so this tests literal duration handling; the sustained
    # behaviour has its own tests below.
    bus = IntentBus(default_ttl=1.0, sustain=False)
    bus.set_move(0.5, 0.5, duration_ms=40)
    assert bus.snapshot().move is not None
    time.sleep(0.08)
    assert bus.snapshot().move is None


def test_intent_without_duration_uses_default_ttl():
    bus = IntentBus(default_ttl=0.05)
    bus.set_move(1.0, 0.0)
    assert bus.snapshot().move is not None
    time.sleep(0.1)
    assert bus.snapshot().move is None, "un-refreshed intents must decay to neutral"


def test_newer_move_replaces_older_rather_than_queueing():
    bus = IntentBus()
    bus.set_move(1.0, 0.0, duration_ms=5000)
    bus.set_move(-1.0, 0.0, duration_ms=5000)
    move = bus.snapshot().move
    assert move is not None and move.x == -1.0, "slots replace; they do not queue"


def test_polar_headings_map_to_expected_axes():
    bus = IntentBus()
    # 0 degrees is forward: +y, no x.
    bus.set_move_polar(0, 1.0, duration_ms=5000)
    move = bus.snapshot().move
    assert math.isclose(move.x, 0.0, abs_tol=1e-9)
    assert math.isclose(move.y, 1.0, abs_tol=1e-9)

    # 90 degrees is right: +x, no y.
    bus.set_move_polar(90, 1.0, duration_ms=5000)
    move = bus.snapshot().move
    assert math.isclose(move.x, 1.0, abs_tol=1e-9)
    assert math.isclose(move.y, 0.0, abs_tol=1e-9)

    # 270 degrees is left.
    bus.set_move_polar(270, 1.0, duration_ms=5000)
    move = bus.snapshot().move
    assert math.isclose(move.x, -1.0, abs_tol=1e-9)


def test_holds_expire_independently():
    bus = IntentBus(sustain=False)
    bus.hold_button("A", duration_ms=40)
    bus.hold_button("B", duration_ms=5000)
    time.sleep(0.08)
    held = {h.button for h in bus.snapshot().holds}
    assert held == {"B"}


def test_release_clears_a_hold_early():
    bus = IntentBus()
    bus.hold_button("X", duration_ms=5000)
    bus.release_button("X")
    assert bus.snapshot().holds == ()


def test_combo_schedules_steps_back_to_back():
    bus = IntentBus()
    total = bus.combo(
        [
            ComboStep(button="A", hold_ms=100),
            ComboStep(button="B", hold_ms=100, delay_ms=50),
        ],
        label="test",
    )
    # 100ms + 50ms gap + 100ms
    assert math.isclose(total, 0.25, abs_tol=0.02)

    scheduled = sorted(bus.snapshot().scheduled, key=lambda s: s.start_at)
    assert [s.button for s in scheduled] == ["A", "B"]
    # The second step must begin only after the first has finished.
    assert scheduled[1].start_at >= scheduled[0].end_at


def test_stop_all_clears_every_channel():
    bus = IntentBus()
    bus.set_move(1.0, 1.0, duration_ms=5000)
    bus.set_aim_target(0.1, 0.1, duration_ms=5000)
    bus.set_trigger("RT", 1.0, duration_ms=5000)
    bus.hold_button("A", duration_ms=5000)
    bus.tap(button="B", hold_ms=5000)

    bus.stop_all()

    snap = bus.snapshot()
    assert snap.move is None
    assert snap.aim is None
    assert snap.right_trigger is None
    assert snap.holds == ()
    assert snap.scheduled == ()


def test_expired_scheduled_actions_are_collected():
    bus = IntentBus()
    bus.tap(button="A", hold_ms=20)
    assert len(bus.snapshot().scheduled) == 1
    time.sleep(0.06)
    assert bus.snapshot().scheduled == ()


def _feed_gaps(bus: IntentBus, gaps: list[float]) -> None:
    """Pretend the model has been issuing commands at these intervals."""
    bus._gaps.extend(gaps)


def test_sustain_holds_movement_until_the_next_command_is_due():
    """The core anti-stutter rule. The model asks for 1000 ms of movement but
    its next command is ~2.5 s away, so honouring 1000 ms literally leaves the
    pad neutral for 1.5 s — felt as the character stopping dead."""
    bus = IntentBus(default_ttl=3.0, max_ttl=4.0, sustain_margin=1.3)
    _feed_gaps(bus, [0.7, 0.8, 2.5])

    before = time.perf_counter()
    bus.set_move(1.0, 0.0, duration_ms=1000)
    lifetime = bus.snapshot().move.expires_at - before

    # 2.5 s worst gap * 1.3 = 3.25 s, comfortably past the requested 1.0 s.
    assert lifetime == pytest.approx(3.25, abs=0.05)


def test_sustain_never_shortens_a_longer_request():
    bus = IntentBus(default_ttl=3.0, max_ttl=4.0, sustain_margin=1.3)
    _feed_gaps(bus, [0.5])
    before = time.perf_counter()
    bus.set_move(1.0, 0.0, duration_ms=3800)
    assert bus.snapshot().move.expires_at - before == pytest.approx(3.8, abs=0.05)


def test_sustain_is_capped_for_safety():
    """The ceiling bounds how long a stale input outlives a quiet brain."""
    bus = IntentBus(default_ttl=3.0, max_ttl=4.0, sustain_margin=1.3)
    _feed_gaps(bus, [12.0])  # one pathological stall
    before = time.perf_counter()
    bus.set_move(1.0, 0.0, duration_ms=1000)
    assert bus.snapshot().move.expires_at - before == pytest.approx(4.0, abs=0.05)


def test_sustain_does_not_stretch_scheduled_taps():
    """A 60 ms tap must stay 60 ms. Sustaining discrete presses would break
    every timing-sensitive input in the game."""
    bus = IntentBus(default_ttl=3.0, max_ttl=4.0)
    _feed_gaps(bus, [2.5])
    bus.tap(button="A", hold_ms=60)
    scheduled = bus.snapshot().scheduled[0]
    assert scheduled.end_at - scheduled.start_at == pytest.approx(0.06, abs=0.01)


def test_sustain_does_not_stretch_combo_steps():
    bus = IntentBus(default_ttl=3.0, max_ttl=4.0)
    _feed_gaps(bus, [2.5])
    total = bus.combo([ComboStep(button="A", hold_ms=80),
                       ComboStep(button="B", hold_ms=80)], label="t")
    assert total == pytest.approx(0.16, abs=0.02)


def test_sustain_applies_to_triggers_and_holds():
    bus = IntentBus(default_ttl=3.0, max_ttl=4.0, sustain_margin=1.3)
    _feed_gaps(bus, [2.0])
    before = time.perf_counter()
    # Above the precision threshold, so these mean "keep going".
    bus.set_trigger("RT", 1.0, duration_ms=800)
    bus.hold_button("A", duration_ms=800)
    snap = bus.snapshot()
    assert snap.right_trigger.expires_at - before > 2.0
    assert snap.holds[0].expires_at - before > 2.0


def test_sustain_can_be_disabled():
    bus = IntentBus(default_ttl=3.0, max_ttl=4.0, sustain=False)
    _feed_gaps(bus, [2.5])
    before = time.perf_counter()
    bus.set_move(1.0, 0.0, duration_ms=1000)
    assert bus.snapshot().move.expires_at - before == pytest.approx(1.0, abs=0.05)


def test_gap_tracking_ignores_absurd_intervals():
    """A reconnect or wedged turn is not the cadence to size inputs against."""
    bus = IntentBus()
    bus.set_move(0, 0, duration_ms=100)
    bus._last_command_at = time.perf_counter() - 60.0  # simulate a long stall
    bus.set_move(0, 0, duration_ms=100)
    assert all(g < 15.0 for g in bus._gaps)


def test_aim_estimator_tracks_target_against_camera_motion():
    est = AimEstimator(rate=1.0)
    est.set_target(0.9, 0.5, now=0.0)

    # Pushing the stick right moves the camera right, so a target on the right
    # should slide toward the centre.
    est.advance(rx=1.0, ry=0.0, dt=0.2)
    assert est.target[0] < 0.9

    # And pushing up should move a target downward on screen.
    est.set_target(0.5, 0.2, now=0.0)
    est.advance(rx=0.0, ry=1.0, dt=0.2)
    assert est.target[1] > 0.2


def test_aim_estimator_ignores_advance_without_target():
    est = AimEstimator(rate=1.0)
    est.advance(rx=1.0, ry=1.0, dt=0.5)
    assert est.target is None


def test_short_commands_are_exact_so_fine_adjustment_is_possible():
    """The contract, from the model's side: short means "a measured nudge".

    Previously sustain overrode everything — a 200 ms camera correction became
    a ~2.3 s turn, so no precise adjustment was possible at all.
    """
    bus = IntentBus(default_ttl=3.0, max_ttl=3.0, sustain_margin=1.3,
                    precision_threshold=0.35)
    _feed_gaps(bus, [1.8])  # would otherwise sustain to ~2.3s
    before = time.perf_counter()
    bus.set_move(1.0, 0.0, duration_ms=200)
    assert bus.snapshot().move.expires_at - before == pytest.approx(0.2, abs=0.02)


def test_long_commands_are_held_so_there_is_no_pause_between_actions():
    bus = IntentBus(default_ttl=3.0, max_ttl=3.0, sustain_margin=1.3,
                    precision_threshold=0.35)
    _feed_gaps(bus, [1.8])
    before = time.perf_counter()
    bus.set_move(1.0, 0.0, duration_ms=700)
    # 1.8 * 1.3 = 2.34, capped at max_ttl 3.0 -> 2.34s, not the 0.7s asked for.
    assert bus.snapshot().move.expires_at - before == pytest.approx(2.34, abs=0.05)


def test_the_threshold_is_the_only_switch():
    """Either side of the threshold behaves differently; nothing else changes."""
    bus = IntentBus(default_ttl=3.0, max_ttl=3.0, precision_threshold=0.35)
    _feed_gaps(bus, [1.5])
    before = time.perf_counter()
    bus.set_move(1.0, 0.0, duration_ms=349)
    short = bus.snapshot().move.expires_at - before
    before = time.perf_counter()
    bus.set_move(1.0, 0.0, duration_ms=351)
    long = bus.snapshot().move.expires_at - before
    assert short == pytest.approx(0.349, abs=0.02)
    assert long > 1.0
