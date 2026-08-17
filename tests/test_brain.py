"""Live session wiring.

These tests never touch the network. They exist to catch the failure mode that
actually bites: constructing a `LiveConnectConfig` the SDK rejects, or quietly
losing one of the three settings that make the stream full duplex.
"""

from __future__ import annotations

import asyncio

import pytest
from google.genai import types

from odyssey.brain import Brain, _describe, _status_line
from odyssey.capture import LatestFrame
from odyssey.config import Config
from odyssey.gamepad import GamepadState
from odyssey.intents import IntentBus
from odyssey.skills import SKILL_DECLARATIONS


class FakeSupervisor:
    mode = "agent"

    def note_brain_activity(self) -> None:
        pass


@pytest.fixture()
def brain() -> Brain:
    cfg = Config()
    cfg.game = "Test Game"
    cfg.goal = "win"
    bus = IntentBus()
    return Brain(cfg, LatestFrame(), bus, FakeSupervisor())


def test_config_builds_against_the_real_sdk(brain: Brain):
    cfg = brain._build_config()
    assert isinstance(cfg, types.LiveConnectConfig)


def test_all_skills_are_declared_blocking(brain: Brain):
    """Robotics-over-Live supports blocking function calls only. Declaring
    NON_BLOCKING is not merely unsupported — it changes what the model does
    with our acks. Costs nothing here: handlers return in microseconds."""
    cfg = brain._build_config()
    declarations = cfg.tools[0].function_declarations
    assert len(declarations) == len(SKILL_DECLARATIONS)
    assert all(d.behavior == types.Behavior.BLOCKING for d in declarations)


def test_response_is_text_only(brain: Brain):
    # Audio synthesis would add latency we have no use for.
    assert brain._build_config().response_modalities == [types.Modality.TEXT]


def test_streamed_video_is_included_in_every_turn(brain: Brain):
    """Video-only streams are the whole input. If turn coverage regresses to
    activity-only, the model effectively goes blind."""
    realtime = brain._build_config().realtime_input_config
    assert realtime.turn_coverage == types.TurnCoverage.TURN_INCLUDES_ALL_INPUT
    assert realtime.automatic_activity_detection.disabled is True


def test_context_compression_is_enabled(brain: Brain):
    # Without this a long session dies when the context window fills.
    assert brain._build_config().context_window_compression is not None


def test_thinking_level_is_mapped_from_config(brain: Brain):
    brain.cfg.model.thinking_level = "high"
    assert brain._build_config().thinking_config.thinking_level == types.ThinkingLevel.HIGH
    brain.cfg.model.thinking_level = "nonsense"
    assert brain._build_config().thinking_config.thinking_level == types.ThinkingLevel.LOW


def test_media_resolution_is_mapped_from_config(brain: Brain):
    brain.cfg.model.media_resolution = "low"
    got = brain._build_config().media_resolution
    assert got == types.MediaResolution.MEDIA_RESOLUTION_LOW


def test_system_prompt_carries_game_and_goal(brain: Brain):
    text = brain._build_config().system_instruction.parts[0].text
    assert "Test Game" in text
    assert "win" in text


def test_declarations_survive_schema_coercion(brain: Brain):
    """Raw JSON Schema is passed through untouched, enums included."""
    declarations = brain._build_config().tools[0].function_declarations
    by_name = {d.name: d for d in declarations}
    press = by_name["press"].parameters_json_schema
    assert "A" in press["properties"]["button"]["enum"]


def test_status_line_reports_control_handover():
    line = _status_line({
        "elapsed": 12.5,
        "mode": "human",
        "pad": GamepadState(lx=0.5, ly=-0.25, rt=1.0, buttons=frozenset({"A"})),
        "recent": [(0, "move", "0deg")],
    })
    assert "CONTROL=HUMAN" in line
    assert "t=12.5s" in line
    assert "holding A" in line


def test_status_line_warns_when_the_screen_has_stopped_changing():
    """Stuck detection. Phrased as an instruction, not a statistic — a bare
    number gets acknowledged and ignored."""
    line = _status_line({"elapsed": 9.0, "mode": "agent", "pad": None,
                         "recent": [], "static_s": 5.0})
    assert "not changed for 5s" in line
    assert "different" in line


def test_status_line_stays_quiet_while_the_scene_is_moving():
    line = _status_line({"elapsed": 9.0, "mode": "agent", "pad": None,
                         "recent": [], "static_s": 0.4})
    assert "WARNING" not in line


def test_scene_tracking_detects_a_frozen_screen(brain: Brain):
    import numpy as np
    still = np.full((64, 64, 3), 40, dtype=np.uint8)
    brain._track_scene(still, now=100.0)
    brain._track_scene(still, now=101.0)
    # Unchanged frames must not refresh the "last moved" timestamp.
    assert brain._scene_moved_at == 100.0


def test_scene_tracking_notices_real_movement(brain: Brain):
    import numpy as np
    a = np.full((64, 64, 3), 40, dtype=np.uint8)
    b = np.full((64, 64, 3), 200, dtype=np.uint8)
    brain._track_scene(a, now=100.0)
    brain._track_scene(b, now=101.0)
    assert brain._scene_moved_at == 101.0


def test_status_line_omits_control_when_agent_is_driving():
    line = _status_line({"elapsed": 1.0, "mode": "agent", "pad": None, "recent": []})
    assert "CONTROL" not in line


def test_describe_flattens_exception_groups():
    group = ExceptionGroup("boom", [ValueError("a"), KeyError("b")])
    described = _describe(group)
    assert "ValueError: a" in described
    assert "KeyError" in described


def test_run_without_an_api_key_fails_clearly(brain: Brain):
    brain.cfg.model.api_key = None
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        asyncio.run(brain.run())


def test_tool_call_dispatch_applies_intents_and_answers_silently(brain: Brain):
    """The downlink's hot path: a tool call must reach the bus immediately and
    be acknowledged without provoking a new turn."""
    sent: list = []

    class FakeSession:
        async def send_tool_response(self, *, function_responses):
            sent.extend(function_responses)

    call = types.FunctionCall(id="c1", name="move",
                              args={"heading_deg": 90, "magnitude": 1.0})
    tool_call = types.LiveServerToolCall(function_calls=[call])

    asyncio.run(brain._handle_tool_call(FakeSession(), tool_call))

    move = brain.bus.snapshot().move
    assert move is not None and move.x == pytest.approx(1.0)

    assert len(sent) == 1
    assert sent[0].id == "c1"
    # `scheduling` is only meaningful for NON_BLOCKING declarations, which this
    # model does not support, so it must not be set.
    assert sent[0].scheduling is None


def test_pump_tears_down_siblings_when_the_downlink_ends(brain: Brain):
    """The server ends a session with `go_away` and the downlink returns
    normally. If the uplink and pacer aren't torn down with it, the agent hangs
    forever with a live controller and no brain."""
    cancelled: set[str] = set()

    def forever(name):
        async def _task(session):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.add(name)
                raise
        return _task

    async def downlink(session):
        await asyncio.sleep(0.01)  # then return, as go_away does

    brain._uplink = forever("uplink")
    brain._pacer = forever("pacer")
    brain._downlink = downlink

    async def go():
        await asyncio.wait_for(brain._pump(object()), timeout=3.0)

    asyncio.run(go())
    assert cancelled == {"uplink", "pacer"}


def _fake_session(turn_factory):
    class FakeSession:
        def __init__(self):
            self.turns = 0

        def receive(self):
            self.turns += 1
            return turn_factory(self.turns)

        async def send_tool_response(self, *, function_responses):
            pass

    return FakeSession()


def test_downlink_keeps_the_session_open_across_turns(brain: Brain):
    """`session.receive()` ends its iteration at each TURN boundary, not at
    the end of the session. Treating that as a closed downlink tore down a
    healthy WebSocket after every turn and reconnected in a loop."""
    async def one_turn(n):
        # A real receive() awaits the socket. Yield control so this test can
        # never spin the event loop.
        await asyncio.sleep(0)
        if n >= 3:
            brain._stop.set()
        yield types.LiveServerMessage(
            server_content=types.LiveServerContent(turn_complete=True)
        )

    session = _fake_session(one_turn)

    async def go():
        await asyncio.wait_for(brain._downlink(session), timeout=2.0)

    asyncio.run(go())
    assert session.turns == 3, "downlink must re-enter receive() after a turn"


def test_downlink_stops_on_go_away(brain: Brain):
    async def goodbye(_n):
        await asyncio.sleep(0)
        yield types.LiveServerMessage(go_away=types.LiveServerGoAway())

    session = _fake_session(goodbye)

    async def go():
        await asyncio.wait_for(brain._downlink(session), timeout=1.0)

    asyncio.run(go())
    assert session.turns == 1
    assert brain._session_over is True


def test_downlink_gives_up_if_receive_keeps_returning_nothing(brain: Brain):
    """A far end that vanishes without raising would otherwise spin the CPU."""
    async def nothing(_n):
        await asyncio.sleep(0)
        return
        yield  # pragma: no cover - makes this an async generator

    session = _fake_session(nothing)

    async def go():
        await asyncio.wait_for(brain._downlink(session), timeout=1.0)

    asyncio.run(go())
    assert session.turns == 3, "should bail out rather than loop forever"


def test_pump_propagates_a_task_failure(brain: Brain):
    """A network error has to reach `run`, which owns the reconnect backoff."""
    async def boom(session):
        raise ConnectionError("socket died")

    async def forever(session):
        await asyncio.sleep(30)

    brain._uplink = boom
    brain._pacer = forever
    brain._downlink = forever

    async def go():
        await asyncio.wait_for(brain._pump(object()), timeout=3.0)

    with pytest.raises(ConnectionError, match="socket died"):
        asyncio.run(go())


def test_unknown_tool_call_is_answered_rather_than_dropped(brain: Brain):
    """A silent drop would leave the model waiting on a reply forever."""
    sent: list = []

    class FakeSession:
        async def send_tool_response(self, *, function_responses):
            sent.extend(function_responses)

    tool_call = types.LiveServerToolCall(
        function_calls=[types.FunctionCall(id="c2", name="fly", args={})]
    )
    asyncio.run(brain._handle_tool_call(FakeSession(), tool_call))

    assert len(sent) == 1
    assert sent[0].response["status"] == "error"


def test_status_line_calls_out_a_repeating_action():
    """A fast shallow model's main failure is looping. Screen-change detection
    misses it, because the screen may well be changing."""
    line = _status_line({"elapsed": 5.0, "mode": "agent", "pad": None,
                         "recent": [], "repetition": (7, "press(A tap 60ms)")})
    assert "7 times in a row" in line
    assert "something else" in line


def test_status_line_tolerates_a_short_run():
    line = _status_line({"elapsed": 5.0, "mode": "agent", "pad": None,
                         "recent": [], "repetition": (2, "press(A)")})
    assert "in a row" not in line
