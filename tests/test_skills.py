"""The model-facing skill API: coordinate conventions, coercion, and the
guarantee that a bad tool call can never take the session down.
"""

from __future__ import annotations

import math

import pytest

from odyssey.encode import point_1000_to_unit
from odyssey.gamepad import BUTTON_NAMES, GamepadState, normalize_button
from odyssey.intents import IntentBus
from odyssey.skills import SKILL_DECLARATIONS, SkillDispatcher


@pytest.fixture()
def bus() -> IntentBus:
    return IntentBus(default_ttl=5.0)


@pytest.fixture()
def dispatcher(bus: IntentBus) -> SkillDispatcher:
    return SkillDispatcher(bus)


def test_every_declaration_is_well_formed():
    names = set()
    for decl in SKILL_DECLARATIONS:
        assert decl["name"] not in names, "duplicate skill name"
        names.add(decl["name"])
        assert decl["description"].strip()
        assert decl["parameters"]["type"] == "object"


def test_every_declared_skill_has_a_handler(dispatcher: SkillDispatcher):
    for decl in SKILL_DECLARATIONS:
        assert hasattr(dispatcher, f"_do_{decl['name']}"), decl["name"]


def test_point_conversion_is_y_x_to_x_y():
    """The robotics models emit [y, x] on a 0-1000 grid. Getting this backwards
    silently mirrors every aim command, so it is pinned down here."""
    # A point near the top-right: y small, x large.
    x, y = point_1000_to_unit(y=100, x=900)
    assert math.isclose(x, 0.9)
    assert math.isclose(y, 0.1)


def test_aim_at_uses_the_pointing_convention(dispatcher, bus):
    result = dispatcher.dispatch("aim_at", {"y": 250, "x": 750, "label": "enemy"})
    assert result["ok"] == 1
    aim = bus.snapshot().aim
    assert aim is not None and aim.target is not None
    assert math.isclose(aim.target[0], 0.75)
    assert math.isclose(aim.target[1], 0.25)


def test_aim_at_clamps_out_of_range_points(dispatcher, bus):
    dispatcher.dispatch("aim_at", {"y": -500, "x": 5000})
    aim = bus.snapshot().aim
    assert aim.target == (1.0, 0.0)


def test_move_sets_a_polar_heading(dispatcher, bus):
    dispatcher.dispatch("move", {"direction": "right", "speed": 1.0})
    move = bus.snapshot().move
    assert math.isclose(move.x, 1.0, abs_tol=1e-9)
    assert math.isclose(move.y, 0.0, abs_tol=1e-9)


def test_move_magnitude_is_clamped(dispatcher, bus):
    dispatcher.dispatch("move", {"direction": "forward", "speed": 9.0})
    assert bus.snapshot().move.y <= 1.0


def test_button_aliases_are_accepted():
    assert normalize_button("lb") == "LEFT_SHOULDER"
    assert normalize_button("R1") == "RIGHT_SHOULDER"
    assert normalize_button("up") == "DPAD_UP"
    assert normalize_button("XUSB_GAMEPAD_A") == "A"
    assert normalize_button("  a  ") == "A"
    assert normalize_button("dpad left") == "DPAD_LEFT"
    assert normalize_button("nonsense") is None


def test_press_defaults_to_a_short_tap(dispatcher, bus):
    result = dispatcher.dispatch("press", {"button": "A"})
    assert result["ok"] == 1
    scheduled = bus.snapshot().scheduled[0]
    assert scheduled.end_at - scheduled.start_at == pytest.approx(0.06, abs=0.01)


def test_long_press_is_held_longer_but_still_exact(dispatcher, bus):
    result = dispatcher.dispatch("press", {"button": "A", "style": "long"})
    assert result["ok"] == 1
    scheduled = bus.snapshot().scheduled[0]
    assert scheduled.end_at - scheduled.start_at == pytest.approx(0.5, abs=0.02)


def test_hold_style_keeps_the_button_down(dispatcher, bus):
    result = dispatcher.dispatch("press", {"button": "LEFT_SHOULDER",
                                           "style": "hold"})
    assert result["ok"] == 1
    held = {h.button for h in bus.snapshot().holds}
    assert held == {"LEFT_SHOULDER"}
    assert bus.snapshot().scheduled == (), "a hold is not a scheduled tap"


def test_explicit_duration_overrides_the_style(dispatcher, bus):
    dispatcher.dispatch("press", {"button": "A", "style": "long",
                                  "duration_ms": 900})
    scheduled = bus.snapshot().scheduled[0]
    assert scheduled.end_at - scheduled.start_at == pytest.approx(0.9, abs=0.02)


def test_unknown_style_falls_back_to_tap(dispatcher, bus):
    result = dispatcher.dispatch("press", {"button": "A", "style": "SMASH"})
    assert result["ok"] == 1
    scheduled = bus.snapshot().scheduled[0]
    assert scheduled.end_at - scheduled.start_at == pytest.approx(0.06, abs=0.01)


def test_hold_is_accepted_as_a_synonym_for_press_hold(dispatcher, bus):
    """Undeclared, but models reach for the obvious verb and an error would
    cost a whole round trip of game time."""
    result = dispatcher.dispatch("hold", {"button": "B"})
    assert result["ok"] == 1
    assert {h.button for h in bus.snapshot().holds} == {"B"}


def test_release_ends_a_held_button(dispatcher, bus):
    dispatcher.dispatch("press", {"button": "B", "style": "hold"})
    dispatcher.dispatch("release", {"button": "B"})
    assert bus.snapshot().holds == ()


def test_press_rejects_an_unknown_button_without_raising(dispatcher, bus):
    result = dispatcher.dispatch("press", {"button": "TRIANGLE"})
    assert result["status"] == "error"
    # The model is told what it may actually use.
    assert set(result["valid_buttons"]) == set(BUTTON_NAMES)
    assert bus.snapshot().scheduled == ()


def test_unknown_skill_is_reported_not_raised(dispatcher):
    result = dispatcher.dispatch("teleport", {"x": 1})
    assert result["status"] == "error"
    assert "teleport" in result["error"]


def test_malformed_arguments_do_not_raise(dispatcher):
    # The model can and will emit strings where numbers belong.
    result = dispatcher.dispatch("move", {"direction": "forward",
                                          "speed": None})
    assert result["ok"] == 1, "bad numbers fall back to defaults"


def test_combo_with_no_valid_steps_is_rejected(dispatcher):
    result = dispatcher.dispatch("combo", {"steps": [{"button": "NOPE"}, "junk"]})
    assert result["status"] == "error"


def test_combo_builds_a_schedule(dispatcher, bus):
    result = dispatcher.dispatch("combo", {
        "steps": [{"button": "A", "hold_ms": 50},
                  {"trigger": "RT", "value": 1.0, "hold_ms": 50}],
        "label": "shoot",
    })
    assert result["ok"] == 1
    assert len(bus.snapshot().scheduled) == 2


def test_stop_clears_everything(dispatcher, bus):
    dispatcher.dispatch("move", {"direction": "forward", "speed": 1.0})
    dispatcher.dispatch("hold", {"button": "A"})
    dispatcher.dispatch("stop", {})
    snap = bus.snapshot()
    assert snap.move is None and snap.holds == ()


def test_note_records_plan_without_touching_the_pad(dispatcher, bus):
    dispatcher.dispatch("note", {"observation": "low health",
                                 "plan": "retreat and heal"})
    assert dispatcher.plan == "retreat and heal"
    assert bus.snapshot().move is None


def test_trigger_side_is_normalized(dispatcher, bus):
    dispatcher.dispatch("set_trigger", {"side": "lt", "value": 0.5})
    assert bus.snapshot().left_trigger is not None


def test_dispatch_warns_the_model_when_a_human_has_control(bus):
    class HumanSupervisor:
        mode = "human"

    dispatcher = SkillDispatcher(bus, HumanSupervisor())
    result = dispatcher.dispatch("move", {"direction": "forward", "speed": 1.0})
    assert result["control"] == "human"
    assert "warning" in result


def test_gamepad_state_clamps_out_of_range_values():
    state = GamepadState(lx=5.0, ly=-9.0, lt=3.0, rt=-1.0,
                         buttons=frozenset({"A", "BOGUS"})).clamped()
    assert state.lx == 1.0 and state.ly == -1.0
    assert state.lt == 1.0 and state.rt == 0.0
    assert state.buttons == frozenset({"A"})


def test_repetition_run_counts_consecutive_identical_actions(dispatcher):
    for _ in range(4):
        dispatcher.dispatch("press", {"button": "A"})
    run, what = dispatcher.log.repetition_run()
    assert run == 4
    assert "press" in what


def test_repetition_run_resets_when_the_action_changes(dispatcher):
    for _ in range(3):
        dispatcher.dispatch("press", {"button": "A"})
    dispatcher.dispatch("move", {"direction": "forward", "speed": 1.0})
    run, _ = dispatcher.log.repetition_run()
    assert run == 1


def test_repetition_run_is_empty_before_any_action(bus):
    from odyssey.skills import SkillDispatcher
    assert SkillDispatcher(bus).log.repetition_run() == (0, "")
def test_repetition_warning_rides_on_the_tool_response(dispatcher):
    """Blocking calls chain within one turn, so a looping model never reaches
    the next turn's status line. The response is the only channel that gets
    through mid-run."""
    for _ in range(2):
        assert "warning" not in dispatcher.dispatch("press", {"button": "A"})
    result = dispatcher.dispatch("press", {"button": "A"})
    assert "STOP" in result["warning"]
    assert "3 times in a row" in result["warning"]


def test_repetition_warning_clears_once_behaviour_changes(dispatcher):
    for _ in range(4):
        dispatcher.dispatch("press", {"button": "A"})
    result = dispatcher.dispatch("move", {"direction": "right", "speed": 0.8})
    assert "warning" not in result


def test_move_accepts_the_four_cardinal_directions(dispatcher, bus):
    """Naming a direction is far more reliable for a model than an angle."""
    import math as _m
    expected = {"forward": (0.0, 0.8), "backward": (0.0, -0.8),
                "right": (0.8, 0.0), "left": (-0.8, 0.0)}
    for name, (ex, ey) in expected.items():
        dispatcher.dispatch("move", {"direction": name})
        move = bus.snapshot().move
        assert move.x == pytest.approx(ex, abs=0.01), name
        assert move.y == pytest.approx(ey, abs=0.01), name


def test_move_supports_diagonals(dispatcher, bus):
    dispatcher.dispatch("move", {"direction": "forward_left", "speed": 1.0})
    move = bus.snapshot().move
    assert move.x < -0.5 and move.y > 0.5


def test_move_rejects_an_unknown_direction_helpfully(dispatcher):
    result = dispatcher.dispatch("move", {"direction": "widdershins"})
    assert result["status"] == "error"
    assert "forward" in result["valid_directions"]


def test_move_still_accepts_a_raw_heading(dispatcher, bus):
    """Refusing would cost a full round trip of game time over cosmetics."""
    result = dispatcher.dispatch("move", {"heading_deg": 90, "magnitude": 1.0})
    assert result["ok"] == 1
    assert bus.snapshot().move.x == pytest.approx(1.0, abs=0.01)


def test_look_still_accepts_a_named_direction(dispatcher, bus):
    """Kept as a convenience; erroring would cost a round trip of game time."""
    dispatcher.dispatch("look", {"direction": "right", "speed": 1.0})
    assert bus.snapshot().aim.dx == pytest.approx(1.0, abs=0.01)


def test_look_takes_analog_dx_dy(dispatcher, bus):
    """The camera needs analog control; movement does not."""
    dispatcher.dispatch("look", {"dx": -0.35, "dy": 0.2, "duration_ms": 150})
    aim = bus.snapshot().aim
    assert aim.dx == pytest.approx(-0.35, abs=0.01)
    assert aim.dy == pytest.approx(0.2, abs=0.01)


def test_look_without_dx_dy_is_reported_with_an_example(dispatcher):
    result = dispatcher.dispatch("look", {})
    assert result["status"] == "error"
    assert "dx" in result["example"]


def test_move_is_held_until_the_next_command(dispatcher, bus):
    """No duration argument: locomotion is continuous by construction, so
    there is never a gap between one action ending and the next starting."""
    import time as _t
    bus._gaps.extend([1.5])
    before = _t.perf_counter()
    dispatcher.dispatch("move", {"direction": "forward"})
    assert bus.snapshot().move.expires_at - before > 1.0


def test_look_is_held_until_the_next_command(dispatcher, bus):
    import time as _t
    bus._gaps.extend([1.5])
    before = _t.perf_counter()
    dispatcher.dispatch("look", {"dx": 0.4, "dy": 0.0})
    assert bus.snapshot().aim.expires_at - before > 1.0


def test_move_to_is_gone():
    from odyssey.skills import SKILL_DECLARATIONS
    assert "move_to" not in {d["name"] for d in SKILL_DECLARATIONS}


def test_success_responses_are_tiny(dispatcher):
    """With blocking calls the model waits on each ack, and everything in it
    stays in context for the rest of a turn that can run to 25 calls."""
    result = dispatcher.dispatch("move", {"direction": "forward"})
    assert result == {"ok": 1}


def test_a_warning_on_one_call_does_not_leak_into_the_next(dispatcher):
    for _ in range(4):
        dispatcher.dispatch("press", {"button": "A"})
    assert "warning" in dispatcher.dispatch("press", {"button": "A"})
    assert "warning" not in dispatcher.dispatch("move", {"direction": "left"})
