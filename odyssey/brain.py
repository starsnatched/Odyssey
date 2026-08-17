"""The Gemini Live session — the agent's slow, deliberate half.

Three asyncio tasks share one WebSocket, which is what makes this genuinely
full duplex rather than a request/response loop wearing a costume:

    uplink    ships a JPEG every ~500 ms, forever, no matter what the model is
              doing. It never waits for a reply.
    pacer     asks the model to act, but only when the previous turn finished,
              so observations don't pile up behind a turn that is still
              generating.
    downlink  consumes tool calls the instant they arrive and applies them to
              the intent bus — typically within a millisecond of the packet
              landing.

Duplex here means the *streams* are independent, not that the model is never
waiting. Robotics-over-Live supports blocking function calls only, so the model
does pause for each tool result — but every handler is bookkeeping against the
intent bus and returns in microseconds, so the pause is unmeasurable. Meanwhile
frames keep uploading throughout, and the controller keeps executing the last
intent, neither of them gated on the model's turn.

Latency is the whole game here. Measured against
`gemini-robotics-er-2-streaming-preview`, time from turn trigger to first tool
call varies almost fivefold with two settings:

    thinking=minimal, media_resolution=low ....  620 ms
    thinking=low,     media_resolution=low .... 1450 ms
    thinking=low,     media_resolution=medium . 2990 ms

Hence the defaults in `config.py`. The other lever is *when* a frame is sent:
video is capped at 1 fps, so on a fixed cadence a turn could open against an
image a full second old. The pacer therefore pulls a fresh frame immediately
before opening each turn, which is worth up to a second of staleness on its own.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

from google import genai
from google.genai import types

from .capture import LatestFrame
from .encode import encode_frame
from .intents import IntentBus
from .skills import SKILL_DECLARATIONS, SkillDispatcher

log = logging.getLogger(__name__)

_THINKING_LEVELS = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
}

_MEDIA_RESOLUTIONS = {
    "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
    "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
    "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
}

SYSTEM_PROMPT = """\
You are playing {game} in real time by operating an Xbox controller.

You are the deliberate half of a two-part control system. A local controller
runs at 125 Hz and holds the sticks for you; you decide *what* should happen
over the next fraction of a second. You see the screen a couple of times per
second, so do not try to react frame-by-frame — you will always be a little
behind. Instead, commit to short, confident actions that stay correct for a few
hundred milliseconds.

YOUR GOAL: {goal}

HOW TO ACT
- Call skills constantly. Silence means the controller drifts back to neutral
  and your character stops dead.
- Every skill has a duration and expires on its own. Nothing gets stuck down,
  so you never need a matching "release" call unless you want to stop early.
- Prefer one decisive skill over several tentative ones. `move` with a clear
  heading beats a flurry of tiny corrections.
- You may call several skills in a row — that is how you move and shoot at the
  same time.
- Buttons come in three lengths, and picking the right one matters: `press`
  with style `tap` for a quick input, `long` for charged attacks and
  hold-to-interact prompts, `hold` to keep it down for sprinting, blocking or
  accelerating. Call `release` to end a hold early.

TIMING — this matters more than anything else here
- Roughly half a second of real game time passes between one skill call and
  your next. The game does not pause while you think.
- So give durations of AT LEAST 600-1200 ms. A 200 ms action leaves your
  character standing still until your next call arrives.
- Every call spends that half second whether or not it does anything. `note`
  costs exactly as much game time as `move`. Use it only when a plan genuinely
  needs recording — never twice in a row, and never just to describe what you
  see.
- Lead your target. By the time an action takes effect the scene has moved on,
  so aim where things are going, not where they were.

SEEING AND AIMING
- `aim_at` takes a point as [y, x] normalized to 0-1000, exactly the pointing
  format you already use. y is vertical from the top, x is horizontal from the
  left. A local controller keeps tracking that point between your updates and
  estimates how the camera has moved, so re-issue `aim_at` whenever you can see
  the target has drifted.
- `move` headings are relative to the camera: 0 is straight ahead, 90 is right,
  180 is back, 270 is left.

STAYING ORIENTED
- To wait on purpose — a cutscene, a cooldown, holding position — call `idle`.
  Do not simply go quiet: silence is indistinguishable from having crashed, and
  your last command keeps running until it lapses.
- If you are confused or stuck against geometry, call `stop` and look before
  acting.
- If a human takes over the controller, your calls are acknowledged but ignored.
  Keep watching; you will get control back.

Be decisive and keep playing. Acting imperfectly beats not acting.
"""


def _status_line(app_state: dict) -> str:
    """Compact proprioception fed back to the model with each nudge."""
    bits = [f"t={app_state['elapsed']:.1f}s"]
    if app_state.get("mode") != "agent":
        bits.append(f"CONTROL={app_state['mode'].upper()}")
    pad = app_state.get("pad")
    if pad is not None:
        bits.append(
            f"stick L=({pad.lx:+.2f},{pad.ly:+.2f}) R=({pad.rx:+.2f},{pad.ry:+.2f})"
        )
        if pad.lt or pad.rt:
            bits.append(f"triggers LT={pad.lt:.2f} RT={pad.rt:.2f}")
        if pad.buttons:
            bits.append("holding " + "+".join(sorted(pad.buttons)))
    recent = app_state.get("recent") or []
    if recent:
        bits.append("recent: " + ", ".join(f"{n}({d})" for _, n, d in recent[-3:]))
    return " | ".join(bits)


class Brain:
    """Owns the Live session and everything that flows over it."""

    def __init__(self, cfg, latest: LatestFrame, bus: IntentBus, supervisor,
                 app=None) -> None:
        self.cfg = cfg  # full Config
        self.latest = latest
        self.bus = bus
        self.supervisor = supervisor
        self.app = app
        self.dispatcher = SkillDispatcher(bus, supervisor)

        self.state = "idle"
        self.frames_sent = 0
        self.bytes_sent = 0
        self.turns = 0
        self.send_fps = 0.0
        self.last_latency_ms = 0.0
        self.last_text = ""
        self.errors = 0

        self._stop = asyncio.Event()
        self._idle = asyncio.Event()
        self._resume_handle: str | None = None
        self._turn_sent_at = 0.0
        self._awaiting_first_call = False
        self._send_times: list[float] = []
        # Distinguishes "this turn ended" from "this session ended".
        self._session_over = False
        # Lets the pacer pull a fresh frame just before opening a turn.
        self._want_frame = asyncio.Event()
        self._frame_sent = asyncio.Event()
        self._last_frame_captured_at: float = 0.0
        # End-to-end: screen pixels existed -> controller acted on them.
        self.last_reaction_ms: float = 0.0
        self.best_reaction_ms: float = 0.0

    # -- setup -------------------------------------------------------------

    def _build_config(self) -> types.LiveConnectConfig:
        mcfg = self.cfg.model
        tool = types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=decl["name"],
                    description=decl["description"],
                    # Raw JSON Schema, so nothing depends on the SDK coercing
                    # lowercase type names into its Schema enum.
                    parameters_json_schema=decl["parameters"],
                    # The robotics docs are explicit: "Only blocking function
                    # calls are supported when using the Live API for robotics."
                    # That costs us nothing, because every handler is pure
                    # bookkeeping against the intent bus and returns in
                    # microseconds — there is no game round trip to wait on.
                    # It also buys something: within a turn the model keeps
                    # issuing calls as each ack lands, so actions stream out
                    # continuously instead of arriving in one burst at the end.
                    behavior=types.Behavior.BLOCKING,
                )
                for decl in SKILL_DECLARATIONS
            ]
        )

        system = SYSTEM_PROMPT.format(game=self.cfg.game, goal=self.cfg.goal)

        return types.LiveConnectConfig(
            response_modalities=[types.Modality.TEXT],
            system_instruction=types.Content(role="user",
                                             parts=[types.Part(text=system)]),
            tools=[tool],
            temperature=mcfg.temperature,
            media_resolution=_MEDIA_RESOLUTIONS.get(
                mcfg.media_resolution.lower(),
                types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
            ),
            thinking_config=types.ThinkingConfig(
                thinking_level=_THINKING_LEVELS.get(
                    mcfg.thinking_level.lower(), types.ThinkingLevel.LOW
                )
            ),
            realtime_input_config=types.RealtimeInputConfig(
                # There is no audio in this stream, so speech detection has
                # nothing to do; we drive turns explicitly instead.
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=True
                ),
                # Without this, streamed video outside an "activity" window can
                # be ignored — which for a video-only agent is everything.
                turn_coverage=types.TurnCoverage.TURN_INCLUDES_ALL_INPUT,
            ),
            # Long sessions otherwise die when the context fills up.
            context_window_compression=types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow()
            ),
            session_resumption=types.SessionResumptionConfig(
                handle=self._resume_handle
            ),
        )

    # -- run loop ----------------------------------------------------------

    def stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        mcfg = self.cfg.model
        if not mcfg.api_key:
            raise RuntimeError(
                "No API key. Set GEMINI_API_KEY in your environment "
                "(https://aistudio.google.com/apikey)."
            )
        client = genai.Client(api_key=mcfg.api_key)
        backoff = mcfg.reconnect_min_s

        while not self._stop.is_set():
            self.state = "connecting"
            try:
                await self._session(client)
                backoff = mcfg.reconnect_min_s  # a clean run resets the backoff
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # noqa: BLE001 - includes ExceptionGroup
                self.errors += 1
                log.warning("live session ended: %s", _describe(exc))
                log.debug("session traceback", exc_info=True)

            if self._stop.is_set():
                break

            # A dead brain must not leave the sticks held down.
            self.bus.stop_all()
            self.state = "reconnecting"
            log.info("reconnecting in %.1fs", backoff)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=backoff)
            backoff = min(backoff * 2, mcfg.reconnect_max_s)

        self.state = "stopped"

    async def _session(self, client: genai.Client) -> None:
        mcfg = self.cfg.model
        log.info("connecting to %s", mcfg.model)
        async with client.aio.live.connect(
            model=mcfg.model, config=self._build_config()
        ) as session:
            self.state = "live"
            log.info("live session open")
            self._session_over = False
            # Kick the first turn off immediately.
            self._idle.set()
            await self._pump(session)

    async def _pump(self, session) -> None:
        """Run the three duplex tasks until any one of them finishes.

        Deliberately not a TaskGroup. The downlink returns normally when the
        server sends `go_away` before expiring a session, but the uplink and
        pacer loop until told to stop — so a group would sit waiting for tasks
        that will never end, leaving the agent alive with no brain. Whichever
        task finishes first ends the session, and `run` reconnects.
        """
        tasks = [
            asyncio.create_task(self._uplink(session), name="uplink"),
            asyncio.create_task(self._pacer(session), name="pacer"),
            asyncio.create_task(self._downlink(session), name="downlink"),
        ]
        try:
            done, pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                # Re-raise a genuine failure so `run` can back off; a clean
                # return (go_away) just falls through to an immediate reconnect.
                if not task.cancelled() and task.exception() is not None:
                    raise task.exception()
        finally:
            for task in tasks:
                task.cancel()

    # -- uplink ------------------------------------------------------------

    async def _uplink(self, session) -> None:
        """Stream frames continuously. Never waits on the model.

        The API caps video at 1 fps, so *which* second a frame occupies is the
        only latency lever available. Left on a fixed cadence, a turn could be
        triggered up to a full second after the last frame went out, and the
        model would reason about a screen that old. So the pacer can ask for a
        frame immediately before it opens a turn, and this loop honours that
        the moment the rate limit allows — otherwise it just keeps the stream
        ticking over on its own schedule.
        """
        vcfg = self.cfg.vision
        min_interval = 1.0 / max(vcfg.send_fps, 0.1)
        last_sent = -1e9
        last_seq = -1

        while not self._stop.is_set():
            now = time.perf_counter()
            if now - last_sent >= min_interval:
                requested = self._want_frame.is_set()
                frame = self.latest.get()
                if frame is not None and (requested or frame.seq != last_seq):
                    last_seq = frame.seq
                    encoded = await asyncio.to_thread(
                        encode_frame, frame, vcfg.max_edge, vcfg.jpeg_quality
                    )
                    if encoded is not None:
                        await session.send_realtime_input(
                            video=types.Blob(
                                data=encoded.data, mime_type=encoded.mime_type
                            )
                        )
                        self.frames_sent += 1
                        self.bytes_sent += len(encoded.data)
                        # Anchor for end-to-end reaction latency: the moment
                        # the pixels the model is about to act on existed.
                        self._last_frame_captured_at = frame.captured_at
                        last_sent = time.perf_counter()
                        self._mark_send()
                    self._want_frame.clear()
                    self._frame_sent.set()

            # Fine-grained poll so an on-demand request is served promptly
            # rather than waiting out a coarse tick.
            await asyncio.sleep(0.005)

    def _mark_send(self) -> None:
        now = time.perf_counter()
        self._send_times.append(now)
        cutoff = now - 3.0
        while self._send_times and self._send_times[0] < cutoff:
            self._send_times.pop(0)
        span = (self._send_times[-1] - self._send_times[0]) if len(self._send_times) > 1 else 0
        self.send_fps = (len(self._send_times) - 1) / span if span > 0 else 0.0

    # -- pacer -------------------------------------------------------------

    async def _pacer(self, session) -> None:
        """Ask the model to act, one turn at a time."""
        mcfg = self.cfg.model
        interval = max(mcfg.nudge_interval_s, 0.2)

        while not self._stop.is_set():
            # Wait for the previous turn to finish. The timeout means a wedged
            # turn costs us one interval, not the whole session.
            try:
                await asyncio.wait_for(self._idle.wait(), timeout=mcfg.turn_timeout_s)
            except asyncio.TimeoutError:
                log.debug("turn did not complete within %.0fs; nudging anyway",
                          mcfg.turn_timeout_s)
            self._idle.clear()

            if self._stop.is_set():
                return

            # Get the freshest possible frame in front of the model before
            # asking it to decide. Without this the turn could open against an
            # image up to a full send-interval old.
            self._frame_sent.clear()
            self._want_frame.set()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    self._frame_sent.wait(), timeout=1.0 / max(
                        self.cfg.vision.send_fps, 0.1) + 0.5
                )

            status = _status_line(self._app_state())
            prompt = (
                "Current screen is in the video stream. "
                f"State: {status}. "
                "Decide what to do now and call the skills you need."
            )
            await session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part(text=prompt)]),
                turn_complete=True,
            )
            self.turns += 1
            self._turn_sent_at = time.perf_counter()
            self._awaiting_first_call = True

            # Floor on turn rate, so a fast model doesn't spin us at 20 Hz.
            await asyncio.sleep(interval)

    def _app_state(self) -> dict:
        pad = None
        elapsed = 0.0
        if self.app is not None:
            pad = self.app.control.stats.state
            elapsed = time.perf_counter() - self.app.started_at
        return {
            "elapsed": elapsed,
            "mode": self.supervisor.mode,
            "pad": pad,
            "recent": self.dispatcher.log.recent(3),
        }

    # -- downlink ----------------------------------------------------------

    async def _downlink(self, session) -> None:
        """Apply whatever the model says, the moment it says it.

        The outer loop is load-bearing. `session.receive()` finishes its
        iteration at the end of each *turn*, not the end of the session — so
        without this, the first completed turn would look like a closed
        downlink, tear down a healthy WebSocket, and reconnect. That churned a
        session every ~3 s and threw away the conversation context each time.
        A genuine disconnect raises out of `receive()` instead.
        """
        empty_turns = 0
        while not self._stop.is_set():
            saw_message = await self._receive_turn(session)
            # Generator exhausted: the turn is over, so the pacer may go again.
            self._idle.set()
            if self._session_over:
                return
            # A healthy `receive()` blocks until the model speaks. If it keeps
            # returning nothing at all, the far end is gone without having
            # raised, and re-entering would spin the CPU. Give up and let `run`
            # reconnect with backoff.
            empty_turns = 0 if saw_message else empty_turns + 1
            if empty_turns >= 3:
                log.warning("downlink returned no messages %d times; "
                            "treating the session as closed", empty_turns)
                return

    async def _receive_turn(self, session) -> bool:
        """Consume one turn. Returns whether anything was received."""
        saw_message = False
        async for message in session.receive():
            saw_message = True
            if self._stop.is_set():
                return saw_message
            self.supervisor.note_brain_activity()

            if message.tool_call and message.tool_call.function_calls:
                await self._handle_tool_call(session, message.tool_call)

            if message.tool_call_cancellation:
                ids = message.tool_call_cancellation.ids or []
                log.debug("model cancelled tool calls: %s", ids)

            content = message.server_content
            if content is not None:
                if content.model_turn and content.model_turn.parts:
                    text = "".join(
                        part.text for part in content.model_turn.parts if part.text
                    )
                    if text.strip():
                        self.last_text = text.strip()[:500]
                        log.debug("model: %s", self.last_text)
                if content.interrupted:
                    log.debug("turn interrupted")
                    self._idle.set()
                if content.turn_complete:
                    self._idle.set()

            if message.session_resumption_update:
                update = message.session_resumption_update
                if update.resumable and update.new_handle:
                    # Lets a dropped connection resume mid-game instead of
                    # restarting with no memory of what just happened.
                    self._resume_handle = update.new_handle

            if message.go_away:
                left = getattr(message.go_away, "time_left", None)
                log.info("server signalled go_away (time left: %s); "
                         "will reconnect with resumption handle", left)
                # Unlike a turn ending, this really is the session closing.
                self._session_over = True
                return saw_message

        return saw_message

    async def _handle_tool_call(self, session, tool_call) -> None:
        if self._awaiting_first_call:
            now = time.perf_counter()
            self.last_latency_ms = (now - self._turn_sent_at) * 1000
            if self._last_frame_captured_at:
                # The number that actually matters: how old the world was when
                # the agent finally acted on it.
                self.last_reaction_ms = (now - self._last_frame_captured_at) * 1000
                self.best_reaction_ms = (
                    min(self.best_reaction_ms, self.last_reaction_ms)
                    if self.best_reaction_ms else self.last_reaction_ms
                )
            self._awaiting_first_call = False

        responses = []
        for call in tool_call.function_calls:
            # Dispatch is pure bookkeeping against the intent bus: microseconds,
            # no I/O. The control loop picks it up on its very next tick.
            result = self.dispatcher.dispatch(call.name, dict(call.args or {}))
            log.debug("skill %s(%s) -> %s", call.name, call.args, result.get("status"))
            responses.append(
                # No `scheduling` here: it applies only to NON_BLOCKING
                # declarations, which this model does not support. The ack must
                # go out promptly regardless — with blocking calls the model is
                # waiting on it before it can issue the next one.
                types.FunctionResponse(
                    id=call.id,
                    name=call.name,
                    response=result,
                )
            )
        if responses:
            await session.send_tool_response(function_responses=responses)


def _describe(exc: BaseException) -> str:
    """Flatten an ExceptionGroup into something readable in one log line."""
    if isinstance(exc, BaseExceptionGroup):
        inner = "; ".join(_describe(e) for e in exc.exceptions)
        return f"{type(exc).__name__}({inner})"
    return f"{type(exc).__name__}: {exc}"
