"""Defaults that have to stay consistent with each other."""

from __future__ import annotations

from odyssey.cli import build_parser, config_from_args
from odyssey.config import Config


def test_decisions_arrive_before_intents_expire():
    """The pacing invariant.

    If the model is asked for a decision less often than intents live, the
    controller returns to neutral partway through every cycle and the agent
    visibly stutters.
    """
    cfg = Config()
    assert cfg.model.nudge_interval_s < cfg.control.default_intent_ttl_s


def test_video_uplink_respects_the_documented_rate_limit():
    """The Live API documents video input as "rate-limited to one frame per
    second". Above that, frames are throttled rather than delivered faster."""
    assert Config().vision.send_fps <= 1.0


def test_intents_outlast_the_gap_between_model_commands():
    """Measured ~0.6s to first tool call at minimal thinking. The sustain
    ceiling still has to span a slower turn without the pad going neutral."""
    assert Config().control.max_intent_ttl_s >= 2.0


def test_latency_defaults_favour_reaction_time():
    """The measured 4.8x difference between these settings and the previous
    defaults is the difference between playable and not."""
    cfg = Config()
    # thinking_level is the dominant term (620ms vs 1450ms measured).
    assert cfg.model.thinking_level == "minimal"
    # media_resolution costs ~1.5s at thinking=low but only ~30ms at minimal,
    # so at minimal the extra detail is worth taking.
    assert cfg.model.media_resolution in ("low", "medium")


def test_control_loop_outpaces_a_120hz_game():
    assert Config().control.tick_hz >= 120


def test_deadman_is_slower_than_the_longest_possible_intent():
    """Intents should decay on their own well before the deadman fires;
    otherwise the blunt instrument does the routine work. The bound that
    matters is the sustain ceiling, not the default."""
    cfg = Config()
    assert cfg.safety.deadman_timeout_s > cfg.control.max_intent_ttl_s
    assert cfg.control.max_intent_ttl_s >= cfg.control.default_intent_ttl_s


def test_cli_defaults_match_the_dataclass_defaults():
    """The parser duplicates several defaults; keep the two in step."""
    args = build_parser().parse_args([])
    cfg = config_from_args(args)
    reference = Config()
    assert cfg.model.nudge_interval_s == reference.model.nudge_interval_s
    assert cfg.control.default_intent_ttl_s == reference.control.default_intent_ttl_s
    assert cfg.control.tick_hz == reference.control.tick_hz
    assert cfg.vision.send_fps == reference.vision.send_fps
    assert cfg.control.aim_rate == reference.control.aim_rate
    assert cfg.model.model == reference.model.model


def test_no_takeover_disables_the_threshold():
    args = build_parser().parse_args(["--no-takeover"])
    cfg = config_from_args(args)
    # Above any achievable reading, so takeover can never fire.
    assert cfg.safety.takeover_stick_threshold > 1.0


def test_region_is_parsed_into_four_ints():
    args = build_parser().parse_args(["--region", "0,10,640,490"])
    assert config_from_args(args).capture.region == (0, 10, 640, 490)


def test_window_and_game_flow_through():
    args = build_parser().parse_args(["--window", "Hades", "--game", "Hades"])
    cfg = config_from_args(args)
    assert cfg.capture.window_title == "Hades"
    assert cfg.game == "Hades"
