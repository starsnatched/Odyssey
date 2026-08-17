"""Takeover, deadman, and the latest-wins frame slot.

The takeover tests drive `Supervisor.run`'s logic through a fake XInput layer,
because the interesting cases — a human grabbing the pad mid-motion, and the
agent mistaking its own virtual pad for a human — are exactly the ones that are
impossible to reproduce by hand.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from odyssey import safety, xinput
from odyssey.capture import LatestFrame
from odyssey.config import SafetyConfig
from odyssey.intents import IntentBus
from odyssey.safety import MODE_AGENT, MODE_HUMAN, MODE_STOPPED, Supervisor


@pytest.fixture()
def fake_pads(monkeypatch):
    """Controllable stand-in for the XInput layer."""
    state = {"slots": {}, "panic": False}

    def connected_slots():
        return set(state["slots"])

    def read_slot(index, *, deadzones=True):
        return state["slots"].get(index, xinput.PadReading())

    monkeypatch.setattr(safety.xinput, "connected_slots", connected_slots)
    monkeypatch.setattr(safety.xinput, "read_slot", read_slot)
    monkeypatch.setattr(safety.xinput, "is_key_down", lambda vk: state["panic"])
    monkeypatch.setattr(safety.xinput, "xinput_available", lambda: True)
    return state


def run_briefly(sup: Supervisor, seconds: float = 0.12) -> None:
    thread = threading.Thread(target=sup.run, daemon=True)
    thread.start()
    time.sleep(seconds)
    sup.stop()
    thread.join(timeout=1.0)


def test_starts_out_under_agent_control(fake_pads):
    sup = Supervisor(SafetyConfig(input_poll_hz=200), IntentBus())
    run_briefly(sup)
    assert sup.mode == MODE_AGENT


def test_human_input_takes_control(fake_pads):
    fake_pads["slots"][0] = xinput.PadReading(connected=True, lx=0.9)
    sup = Supervisor(SafetyConfig(input_poll_hz=200), IntentBus())
    run_briefly(sup)
    assert sup.mode == MODE_HUMAN
    assert sup.human_state().lx == pytest.approx(0.9)
    assert sup.takeover_count == 1


def test_input_below_the_threshold_is_ignored(fake_pads):
    """Stick drift on a worn controller must not steal control."""
    fake_pads["slots"][0] = xinput.PadReading(connected=True, lx=0.05)
    sup = Supervisor(SafetyConfig(input_poll_hz=200, takeover_stick_threshold=0.35),
                     IntentBus())
    run_briefly(sup)
    assert sup.mode == MODE_AGENT


def test_our_own_virtual_pad_never_triggers_takeover(fake_pads):
    """The agent's output is itself an XInput device. If this regresses, the
    agent hands control to 'a human' the moment it moves."""
    fake_pads["slots"][2] = xinput.PadReading(connected=True, lx=1.0, ly=1.0)
    sup = Supervisor(SafetyConfig(input_poll_hz=200), IntentBus())
    sup.exclude_slots.add(2)
    run_briefly(sup)
    assert sup.mode == MODE_AGENT


def test_control_returns_after_the_release_grace_period(fake_pads):
    fake_pads["slots"][0] = xinput.PadReading(connected=True, lx=0.9)
    sup = Supervisor(
        SafetyConfig(input_poll_hz=200, takeover_release_s=0.1), IntentBus()
    )
    thread = threading.Thread(target=sup.run, daemon=True)
    thread.start()
    try:
        time.sleep(0.06)
        assert sup.mode == MODE_HUMAN
        # Human lets go.
        fake_pads["slots"][0] = xinput.PadReading(connected=True)
        time.sleep(0.05)
        assert sup.mode == MODE_HUMAN, "should hold through the grace period"
        time.sleep(0.15)
        assert sup.mode == MODE_AGENT
    finally:
        sup.stop()
        thread.join(timeout=1.0)


def test_panic_key_stops_everything(fake_pads):
    fake_pads["panic"] = True
    bus = IntentBus()
    bus.set_move(1.0, 1.0, duration_ms=10_000)
    sup = Supervisor(SafetyConfig(input_poll_hz=200), bus)
    run_briefly(sup)
    assert sup.mode == MODE_STOPPED
    assert sup.panic_requested.is_set()
    assert bus.snapshot().move is None


def test_deadman_releases_inputs_when_the_brain_goes_silent(fake_pads):
    bus = IntentBus()
    bus.set_move(1.0, 1.0, duration_ms=10_000)
    sup = Supervisor(SafetyConfig(input_poll_hz=200, deadman_timeout_s=0.05), bus)
    sup.note_brain_activity()
    run_briefly(sup, seconds=0.2)
    assert sup.deadman_tripped
    assert bus.snapshot().move is None


def test_deadman_does_not_trip_before_the_brain_has_ever_spoken(fake_pads):
    """Startup is not a stall — the session simply hasn't connected yet."""
    sup = Supervisor(SafetyConfig(input_poll_hz=200, deadman_timeout_s=0.01),
                     IntentBus())
    run_briefly(sup, seconds=0.1)
    assert not sup.deadman_tripped


def test_deadman_clears_when_the_brain_recovers(fake_pads):
    sup = Supervisor(SafetyConfig(input_poll_hz=200, deadman_timeout_s=0.05),
                     IntentBus())
    sup.note_brain_activity()
    run_briefly(sup, seconds=0.15)
    assert sup.deadman_tripped
    sup.note_brain_activity()
    assert not sup.deadman_tripped


# -- frame slot ---------------------------------------------------------------


def _frame(value: int) -> np.ndarray:
    return np.full((4, 4, 3), value, dtype=np.uint8)


def test_latest_frame_starts_empty():
    assert LatestFrame().get() is None


def test_latest_frame_keeps_only_the_newest():
    slot = LatestFrame()
    slot.publish(_frame(1), 1.0)
    slot.publish(_frame(2), 2.0)
    frame = slot.get()
    assert frame.seq == 2, "a slow reader must skip frames, not queue them"
    assert frame.image[0, 0, 0] == 2


def test_wait_newer_returns_once_a_fresh_frame_arrives():
    slot = LatestFrame()
    slot.publish(_frame(1), 1.0)

    def publish_later():
        time.sleep(0.03)
        slot.publish(_frame(9), 2.0)

    threading.Thread(target=publish_later, daemon=True).start()
    frame = slot.wait_newer(last_seq=1, timeout=1.0)
    assert frame is not None and frame.seq == 2


def test_wait_newer_times_out_when_capture_stalls():
    slot = LatestFrame()
    slot.publish(_frame(1), 1.0)
    assert slot.wait_newer(last_seq=1, timeout=0.05) is None
