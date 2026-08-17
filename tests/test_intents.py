"""Intent bus semantics — expiry, slot replacement, and scheduling."""

from __future__ import annotations

import math
import time

from odyssey.intents import AimEstimator, ComboStep, IntentBus


def test_move_expires_after_its_duration():
    bus = IntentBus(default_ttl=1.0)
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
    bus = IntentBus()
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
