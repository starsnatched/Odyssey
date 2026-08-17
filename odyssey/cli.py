"""Command line entry point."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .config import Config
from .env import load_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="odyssey",
        description="Realtime video game playing agent: streams gameplay to "
                    "Gemini and drives a virtual Xbox controller.",
    )

    what = parser.add_argument_group("what to play")
    what.add_argument("--game", default="an unknown video game",
                      help="Name of the game, so the model knows what it is looking at.")
    what.add_argument("--goal", default=Config().goal,
                      help="What the agent should try to achieve.")

    source = parser.add_argument_group("video source")
    source.add_argument("--window", metavar="TITLE",
                        help="Capture the window whose title contains TITLE.")
    source.add_argument("--monitor", type=int, default=0,
                        help="Monitor index to capture when no window is given.")
    source.add_argument("--region", metavar="L,T,R,B",
                        help="Explicit capture region in screen pixels.")
    source.add_argument("--capture-backend", choices=["auto", "dxcam", "mss"],
                        default="auto")
    source.add_argument("--capture-fps", type=int, default=60,
                        help="Upper bound on the capture thread.")

    model = parser.add_argument_group("model")
    model.add_argument("--model", default=Config().model.model,
                       help="Live API model id.")
    model.add_argument("--thinking", choices=["minimal", "low", "medium", "high"],
                       default="minimal",
                       help="Reasoning depth. Higher is smarter and much "
                            "slower: minimal reacts in ~0.6s, low in ~1.5s.")
    model.add_argument("--fps", type=float, default=1.0, dest="send_fps",
                       help="Frames per second sent to the model. The Live API "
                            "rate-limits video input to 1 fps; higher values "
                            "are throttled, not faster.")
    model.add_argument("--max-edge", type=int, default=1024,
                       help="Downscale frames so the long edge is this many "
                            "pixels. Smaller is lower latency; raise it if the "
                            "model misses small on-screen text.")
    model.add_argument("--quality", type=int, default=70, help="Uplink JPEG quality.")
    model.add_argument("--media-resolution", choices=["low", "medium", "high"],
                       default="medium",
                       help="How finely the server tokenizes each frame. "
                            "Medium costs ~1s of reaction time; use it only if "
                            "the model misses small on-screen text.")
    model.add_argument("--nudge-interval", type=float, default=0.2,
                       help="Minimum seconds between decisions. Keep it below "
                            "--intent-ttl or the agent idles between turns.")

    control = parser.add_argument_group("control")
    control.add_argument("--tick-hz", type=float, default=125.0,
                         help="Control loop rate.")
    control.add_argument("--intent-ttl", type=float, default=2.0,
                         help="Seconds an un-refreshed intent stays live. Must "
                              "outlast the gap between the model's commands "
                              "(~2.5s) or the pad drops to neutral between them.")
    control.add_argument("--max-intent-ttl", type=float, default=3.0,
                         help="Hard ceiling on how long any input survives. "
                              "Must stay well below the deadman timeout.")
    control.add_argument("--no-sustain", action="store_true",
                         help="Honour the model's durations literally instead "
                              "of holding inputs until its next command. "
                              "Makes movement choppy; use for debugging.")
    control.add_argument("--aim-rate", type=float, default=1.4,
                         help="Screen widths per second at full right stick. "
                              "Tune per game; raise if aiming crawls.")
    control.add_argument("--dry-run", action="store_true",
                         help="Do not touch a real controller; log actions instead.")
    control.add_argument("--no-takeover", action="store_true",
                         help="Disable physical-controller takeover detection.")

    misc = parser.add_argument_group("misc")
    misc.add_argument("--no-hud", action="store_true", help="Disable the telemetry line.")
    misc.add_argument("-v", "--verbose", action="count", default=0,
                      help="-v for debug logging, -vv to include the SDK's.")
    misc.add_argument("--env-file", metavar="PATH",
                      help="Load environment from this file instead of "
                           "searching for a .env.")
    misc.add_argument("--list-windows", action="store_true",
                      help="List capturable windows and exit.")
    misc.add_argument("--selftest", action="store_true",
                      help="Exercise capture and the controller without the "
                           "model. Needs no API key.")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config()
    cfg.game = args.game
    cfg.goal = args.goal
    cfg.dry_run = args.dry_run
    cfg.hud = not args.no_hud

    cfg.capture.backend = args.capture_backend
    cfg.capture.monitor = args.monitor
    cfg.capture.window_title = args.window
    cfg.capture.target_fps = args.capture_fps
    if args.region:
        try:
            left, top, right, bottom = (int(p) for p in args.region.split(","))
            cfg.capture.region = (left, top, right, bottom)
        except ValueError:
            raise SystemExit("--region must be four integers: L,T,R,B")

    cfg.vision.send_fps = args.send_fps
    cfg.vision.max_edge = args.max_edge
    cfg.vision.jpeg_quality = args.quality

    cfg.model.model = args.model
    cfg.model.thinking_level = args.thinking
    cfg.model.media_resolution = args.media_resolution
    cfg.model.nudge_interval_s = args.nudge_interval

    cfg.control.tick_hz = args.tick_hz
    cfg.control.default_intent_ttl_s = args.intent_ttl
    cfg.control.max_intent_ttl_s = args.max_intent_ttl
    cfg.control.sustain_intents = not args.no_sustain
    cfg.control.aim_rate = args.aim_rate

    if args.no_takeover:
        # Above the maximum possible reading, so it can never trigger.
        cfg.safety.takeover_stick_threshold = 99.0

    if cfg.model.nudge_interval_s >= cfg.control.default_intent_ttl_s:
        logging.getLogger(__name__).warning(
            "--nudge-interval (%.1fs) is not below --intent-ttl (%.1fs); the "
            "agent will sit at neutral between decisions. Raise --intent-ttl "
            "or lower --nudge-interval.",
            cfg.model.nudge_interval_s, cfg.control.default_intent_ttl_s,
        )
    return cfg


def setup_logging(verbosity: int) -> None:
    level = logging.DEBUG if verbosity else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)-16s %(message)s",
        datefmt="%H:%M:%S",
    )
    if verbosity < 2:
        # The SDK and websockets are extremely chatty at DEBUG.
        for noisy in ("google_genai", "websockets", "httpx", "httpcore"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_list_windows() -> int:
    from .capture import enable_dpi_awareness, list_windows

    enable_dpi_awareness()
    windows = list_windows()
    if not windows:
        print("No capturable windows found.")
        return 1
    print(f"{'size':>12}  {'position':>12}  title")
    for title, (left, top, right, bottom) in windows:
        size = f"{right - left}x{bottom - top}"
        print(f"{size:>12}  {f'{left},{top}':>12}  {title[:70]}")
    return 0


def cmd_selftest(cfg: Config) -> int:
    """Prove the body works before involving the brain.

    Runs the real capture and control loops, then plays a short scripted
    sequence through the intent bus — the same path the model's tool calls
    take. If this looks right, any remaining problem is upstream in the model.
    """
    from .app import Odyssey
    from .intents import ComboStep

    cfg.hud = True
    app = Odyssey(cfg)
    app.start_threads()
    time.sleep(0.8)  # let the capture backend report which path it took
    print()
    print(f"  capture backend : {app.capture.backend_name or 'starting'}")
    print(f"  pad backend     : {app.pad.name}")
    if app.pad.name == "null":
        print("                    (dry run — no input will reach any game)")
    print()
    print("  Running a scripted sequence. Open a controller tester to watch.")
    print()

    script: list[tuple[str, Callable[[], object]]] = [
        ("move forward", lambda: app.bus.set_move_polar(0, 1.0, 900)),
        ("move right", lambda: app.bus.set_move_polar(90, 1.0, 900)),
        ("move back-left", lambda: app.bus.set_move_polar(225, 0.8, 900)),
        ("aim at top-left", lambda: app.bus.set_aim_target(0.2, 0.2, 900)),
        ("aim at centre", lambda: app.bus.set_aim_target(0.5, 0.5, 900)),
        ("tap A", lambda: app.bus.tap(button="A", hold_ms=120)),
        ("hold RT", lambda: app.bus.set_trigger("RT", 1.0, 900)),
        ("combo A,B,X", lambda: app.bus.combo(
            [ComboStep(button=b, hold_ms=80, delay_ms=40) for b in ("A", "B", "X")],
            label="test")),
        ("stop", app.bus.stop_all),
    ]

    try:
        for label, action in script:
            action()
            print(f"    -> {label}")
            time.sleep(1.0)
        time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()

    stats = app.control.stats
    print()
    print(f"  control ticks   : {stats.ticks} ({stats.late_ticks} late)")
    print(f"  frames captured : {app.capture.frames_captured} "
          f"({app.capture.fps:.1f} fps)")
    if app.capture.last_error:
        print(f"  capture error   : {app.capture.last_error}")
    print()
    ok = stats.ticks > 0 and app.capture.frames_captured > 0
    print("  selftest PASSED" if ok else "  selftest FAILED — see errors above")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)

    # Before anything reads os.environ — Config picks the API key up at
    # construction time.
    env_path = load_env(Path(args.env_file) if args.env_file else None)
    if args.env_file and env_path is None:
        print(f"No such env file: {args.env_file}", file=sys.stderr)
        return 2

    if args.list_windows:
        return cmd_list_windows()

    cfg = config_from_args(args)

    if args.selftest:
        return cmd_selftest(cfg)

    if not cfg.model.api_key:
        where = f"\n  Read {env_path}, but it set no key." if env_path else ""
        print(
            f"No API key found.{where}\n"
            "  Put your key in a .env file next to pyproject.toml:\n"
            "      GEMINI_API_KEY=your-key-here\n"
            "  or set it in the shell:\n"
            "      $env:GEMINI_API_KEY = 'your-key-here'\n"
            "  Get one at https://aistudio.google.com/apikey\n"
            "  Or run `odyssey --selftest` to check capture and the controller "
            "without a key.",
            file=sys.stderr,
        )
        return 2

    from .app import Odyssey

    app = Odyssey(cfg)
    print(f"\n  Playing {cfg.game}. Press END to stop, or just pick up your "
          f"controller to take over.\n")
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        pass
    except RuntimeError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    finally:
        app.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
