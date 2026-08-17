"""The Gemini Live session — the agent's slow, deliberate half.

Three asyncio tasks share one WebSocket, which is what makes this genuinely
full duplex rather than a request/response loop wearing a costume:

    uplink    ships a JPEG at the API's 1 fps cap, but not into a turn that is
              already generating (see below). It never waits for a reply.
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
image a full second old. The pacer pulls a fresh frame before opening a turn —
but only when the last one is genuinely stale, because unconditionally waiting
for the next send slot would idle for most of a second before every turn and
throttle the action rate below what the model can deliver. Measured end-to-end
reaction, pixels on screen to controller acting on them: ~207 ms.

The other half of the pause between actions was context, not network. A turn
with blocking function calls can chain ~25 calls over ~17 s, and streaming a
frame every second into it left every later call in the chain attending over
~17 frames it could not act on until the turn ended. Suppressing mid-turn
frames, and trimming tool acknowledgements to `{"ok": 1}`, took the median gap
between actions from ~3.2 s to ~0.8 s.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

from google import genai
from google.genai import types

from .capture import LatestFrame
from .encode import encode_frame, scene_change, scene_signature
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

YOUR GOAL: {goal}

You are the deliberate half of a two-part control system. A local controller
runs at 125 Hz and physically holds the sticks; you decide what it should be
doing. You see the screen about once a second and can act about twice a second,
so you are always slightly behind the game. Plan around that instead of
fighting it: commit to actions that stay correct for the next second.

READ THE SCREEN BEFORE YOU ACT. Every time, establish, in order:
 1. Am I even in control? Gameplay, or a menu, cutscene, loading screen, death
    screen, dialogue box? A menu needs `press`, not `move`. Getting this wrong
    is the single most common way to waste a run.
 2. Where am I on screen, and which way am I facing?
 3. What is the most urgent thing — a threat about to hit me, an enemy exposed,
    an objective marker, a pickup, an exit? Where is it, as a point?
 4. Am I actually making progress since last time? You will be told how long
    the screen has been static. If it has not changed in a few seconds, you are
    stuck and must do something qualitatively different.

THEN ACT, in this priority order:
 1. Avoid dying — dodge, block, break away, heal.
 2. Take a clear opportunity — an exposed enemy, an open path, a pickup.
 3. Advance the goal.
 4. If none apply, explore deliberately. Never stand still by default.

TIMING — the constraint everything else bends around
- Roughly half a second of real game time passes between one command and your
  next, and the game does not pause while you think.
- Movement and camera commands persist until you replace them, so you never
  need to re-send the same thing to keep it going — send a command when you
  want something to CHANGE.
- Lead your targets. Act on where things are going, not where they were.
- Every call spends that half second, including `note`. Prefer acting. Never
  call `note` twice in a row or merely to narrate what you see.
- You may issue several commands in a row — that is how you move, aim and fire
  at once. Do that rather than alternating one thing at a time.

MOVING AND LOOKING
- `move` takes a plain direction relative to the camera: forward, backward,
  left, right, or a diagonal. It keeps going until your next command, so there
  is never a pause — send a new direction to change course, `idle` to stand
  still, `stop` to drop everything.
- `look` takes dx/dy turn rates: dx negative is left, positive right; dy
  positive looks up. It also continues until your next command, so the RATE is
  what controls how far the camera sweeps. Use ~0.3 for a fine adjustment and
  1.0 to spin round fast.
- `aim_at(y, x)` is better than `look` whenever you can see your target: give
  the point in the [y, x] 0-1000 format you already use for pointing, and a
  local controller turns the camera onto it and keeps tracking it.
- Do not try to be gentle by using a tiny rate. The controller has a deadzone:
  anything under about 0.25 is discarded before the game sees it, so it will be
  scaled up for you. Fine control comes from a modest rate plus a prompt
  follow-up command, not from tiny numbers.

BUTTONS
- `press` with style `tap` for quick inputs; `long` for charged attacks and
  hold-to-interact prompts; `hold` for sustained sprint, block, or accelerate.
- `release` ends a hold early. `combo` runs a timed sequence with millisecond
  precision you could not achieve by issuing separate calls.

WHEN THINGS GO WRONG
- Screen static for several seconds: you are stuck. Do not repeat what you just
  did. Back away, turn 90 or 180 degrees, try a different button, or press
  START or B in case an unnoticed menu is open.
- If an action visibly failed twice, it will fail a third time. Change approach.
- Genuinely confused: `stop`, look at the next frame, then act.
- Deliberately waiting on a cutscene or cooldown: call `idle`, never silence.
  Silence is indistinguishable from having crashed, and your last command keeps
  running until it lapses.
- A human on the physical controller: your calls are acknowledged but ignored.
  Keep watching; you will get control back.

Be decisive. A good action now beats a perfect action a second late.
"""


def _status_line(app_state: dict) -> str:
    """Proprioception and situational awareness, fed back with each nudge.

    The model cannot see its own controller or remember what it just did, so
    everything it needs to avoid repeating itself has to be restated here.
    """
    bits = [f"t={app_state['elapsed']:.1f}s"]
    if app_state.get("mode") != "agent":
        bits.append(f"CONTROL={app_state['mode'].upper()}")

    static_s = app_state.get("static_s") or 0.0
    if static_s >= 2.5:
        # Stated as an instruction, not a statistic: a bare number gets
        # acknowledged and ignored, whereas this reliably changes behaviour.
        bits.append(
            f"WARNING: the screen has not changed for {static_s:.0f}s — you are "
            "probably stuck or in a menu. Do something different from last time"
        )

    repeats, what = app_state.get("repetition") or (0, "")
    if repeats >= 3:
        bits.append(
            f"WARNING: you have now called {what} {repeats} times in a row and "
            "it is not working. Do something else entirely"
        )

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
        bits.append("your last actions: " + ", ".join(f"{n}({d})" for _, n, d in recent))
    if app_state.get("plan"):
        bits.append(f"your plan: {app_state['plan']}")
    return " | ".join(bits)


class Brain:
    """Owns the Live session and everything that flows over it."""

    # Mean absolute frame difference below which the scene counts as static.
    # Loose enough to ignore compression noise and idle animations.
    SCENE_STATIC_THRESHOLD = 0.012

    # How old the last-sent frame may be before a turn waits for a newer one.
    # Above this we pay the wait; below it we open the turn immediately, which
    # is what keeps the action rate at the model's limit rather than the video
    # rate limit's.
    FRESH_FRAME_MAX_STALE_S = 0.45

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
        self._last_frame_sent_at: float = 0.0
        # True while a turn is generating; suppresses redundant frame uploads.
        self._turn_active = False
        self._prev_signature = None
        self._scene_moved_at: float = 0.0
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
                # Don't push frames into a turn that is already generating.
                #
                # With blocking function calls a turn can chain 25 calls over
                # ~17 s. Streaming a frame every second into that adds ~17
                # frames of context which every subsequent call in the chain
                # then has to attend over — and the model cannot act on them
                # until the turn ends anyway. Suppressing them is worth about a
                # second per action. An explicit request from the pacer still
                # goes through, so each turn still opens on a fresh frame.
                if self._turn_active and not requested:
                    await asyncio.sleep(0.005)
                    continue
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
                        self._last_frame_sent_at = last_sent
                        self._mark_send()
                        self._track_scene(frame.image, last_sent)
                    self._want_frame.clear()
                    self._frame_sent.set()

            # Fine-grained poll so an on-demand request is served promptly
            # rather than waiting out a coarse tick.
            await asyncio.sleep(0.005)

    def _track_scene(self, image, now: float) -> None:
        """Notice when the world stops moving.

        An agent that cannot tell "I am stuck against a wall" from "I am making
        progress" will happily push into that wall forever. This is the cheapest
        possible signal for it: if consecutive frames are near-identical, the
        scene is static, and how long it has been static goes into the prompt.
        """
        try:
            signature = scene_signature(image)
        except Exception:  # noqa: BLE001 - never let telemetry break the uplink
            return
        if self._prev_signature is not None:
            if scene_change(signature, self._prev_signature) > self.SCENE_STATIC_THRESHOLD:
                self._scene_moved_at = now
        else:
            self._scene_moved_at = now
        self._prev_signature = signature

    @property
    def screen_static_s(self) -> float:
        if not self._scene_moved_at:
            return 0.0
        return time.perf_counter() - self._scene_moved_at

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

            # Get a fresh frame in front of the model before asking it to
            # decide — but only when the one it already has is actually stale.
            #
            # Video is capped at 1 fps, so unconditionally waiting for the next
            # send slot could idle here for most of a second before every turn,
            # throttling the action rate far below what the model can deliver.
            # If a frame went out recently, that frame is good enough and the
            # turn opens immediately.
            stale = time.perf_counter() - self._last_frame_sent_at
            if stale > self.FRESH_FRAME_MAX_STALE_S:
                self._frame_sent.clear()
                self._want_frame.set()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        self._frame_sent.wait(),
                        timeout=1.0 / max(self.cfg.vision.send_fps, 0.1) + 0.5,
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
            self._turn_active = True

            # Floor on turn rate, so a fast model can't spin us. Deliberately
            # short: the intended limiter is how long a turn takes, not this.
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
            "recent": self.dispatcher.log.recent(4),
            "static_s": self.screen_static_s,
            "plan": self.dispatcher.plan,
            "repetition": self.dispatcher.log.repetition_run(),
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
            self._turn_active = False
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
                    self._turn_active = False
                    self._idle.set()
                if content.turn_complete:
                    self._turn_active = False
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
