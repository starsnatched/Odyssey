"""Configuration for the Odyssey realtime game agent.

Every timing number in here is load-bearing. The agent runs three loops at very
different rates and most of the tuning is about keeping them decoupled:

    capture   ~60 Hz   grab frames, never block
    vision     ~2 Hz   ship a frame to Gemini
    control  ~125 Hz   turn intents into gamepad state
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(slots=True)
class CaptureConfig:
    """Where gameplay video comes from."""

    # Capture backend: "dxcam" (Desktop Duplication, fastest), "mss" (portable
    # fallback), or "auto".
    backend: str = "auto"
    # Monitor to capture when no window is targeted.
    monitor: int = 0
    # Substring of the target window title, e.g. "Rocket League". When set, the
    # capture region is locked to that window's client area and follows it.
    window_title: str | None = None
    # Explicit region (left, top, right, bottom) in physical pixels. Overrides
    # `window_title` when set.
    region: tuple[int, int, int, int] | None = None
    # Upper bound on the capture thread. The control loop never waits on this.
    target_fps: int = 60
    # Re-resolve the target window's rectangle this often (it can move/resize).
    window_poll_interval_s: float = 1.0


@dataclass(slots=True)
class VisionConfig:
    """How frames get to the model.

    Frames are the dominant cost of this agent, in both latency and tokens.
    Sending 60 fps would be pointless: the model reasons at a few Hz, so
    anything faster is discarded upstream anyway.
    """

    # Frames per second actually sent over the wire.
    #
    # 1.0 is a hard ceiling, not a preference: the Live API documents video
    # input as "rate-limited to one frame per second". Sending faster gets the
    # extra frames throttled or dropped, so it buys latency nothing and may
    # still be billed. Responsiveness has to come from the local control loop.
    send_fps: float = 1.0
    # Long edge of the frame after downscaling, in pixels. 768 keeps small UI
    # text (ammo counters, health bars) legible while staying cheap.
    max_edge: int = 768
    # JPEG quality for the uplink.
    jpeg_quality: int = 72
    # Drop a frame rather than queue it if the uplink is still busy. This is
    # what keeps the video stream realtime instead of a growing backlog.
    drop_when_busy: bool = True


@dataclass(slots=True)
class ModelConfig:
    """Gemini Live session settings."""

    # The streaming robotics model is purpose-built for low-latency function
    # calling over continuous audio/video. See README for alternatives.
    model: str = "gemini-robotics-er-2-streaming-preview"
    # "low" | "medium" | "high". Medium is the documented balance point; for a
    # 60 Hz game, low/medium is usually the only viable setting.
    thinking_level: str = "low"
    # GOOGLE_API_KEY is accepted too, since the google-genai SDK honours it and
    # plenty of machines already have it set.
    api_key: str | None = field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
    )
    # Text-only downlink. We want function calls, not speech, and skipping
    # audio synthesis removes a large chunk of round-trip latency.
    response_modalities: tuple[str, ...] = ("TEXT",)
    # Floor on the gap between decisions. The real cadence is
    # max(this, how long a turn takes), since we never start a turn while the
    # previous one is still generating.
    #
    # Keep this comfortably below ControlConfig.default_intent_ttl_s, or the
    # agent spends part of every cycle sitting at neutral waiting to be told
    # what to do next. It is also the main cost dial: halving it roughly
    # doubles token spend.
    nudge_interval_s: float = 1.0
    # Reconnect backoff bounds, seconds.
    reconnect_min_s: float = 0.5
    reconnect_max_s: float = 15.0
    # Server-side frame tokenization: "low" | "medium" | "high". Low is much
    # cheaper per frame; medium keeps small HUD text readable.
    media_resolution: str = "medium"
    temperature: float = 0.7
    # If a turn never completes within this long, nudge anyway. Guards against
    # a wedged turn silently stalling the agent forever. Turns legitimately run
    # ~8 s when the model chains several skills, so this has real headroom.
    turn_timeout_s: float = 20.0


@dataclass(slots=True)
class ControlConfig:
    """The fast deterministic loop that actually holds the sticks."""

    # Control tick rate. Comfortably above a 60 Hz game's input sampling so we
    # never miss a frame's worth of input.
    tick_hz: float = 125.0
    # How long an intent stays live without being refreshed by the model.
    # This is the single most important safety number: if the model stalls,
    # dies, or falls behind, every input decays to neutral instead of sticking
    # on. A held-forward stick with a dead brain is how agents walk off cliffs.
    #
    # Sized from measured latency: ~2.2-2.7 s from turn trigger to the first
    # tool call, ~0.7-0.8 s between calls inside a turn. At 1.5 s the pad
    # dropped to neutral in the gap between turns; 3.0 s spans it with margin
    # while still being far shorter than the deadman.
    default_intent_ttl_s: float = 3.0

    # Continuous inputs (movement, aim, triggers, held buttons) are held until
    # the model's next command is actually due, rather than for exactly as long
    # as it asked. Without this the pad sat neutral ~60% of the time, which is
    # felt as the character stuttering to a stop once a second.
    sustain_intents: bool = True
    # Safety factor on the worst recently-observed gap between commands.
    sustain_margin: float = 1.3
    # Hard ceiling on any intent's lifetime, sustain included. This bounds how
    # long a stale input can survive a quiet brain, so it must stay well below
    # SafetyConfig.deadman_timeout_s.
    max_intent_ttl_s: float = 4.0
    # Ceiling on how fast an analog axis may travel, in fraction per second.
    # Bounds the worst-case single-tick change so a large commanded jump can
    # never appear as an instantaneous burst.
    stick_slew_rate: float = 8.0
    # Time constant of the critically-damped filter on the sticks: roughly how
    # long an axis takes to settle on a new target. Larger is smoother but
    # laggier. Below ~0.05 s the easing stops being perceptible.
    stick_smooth_time: float = 0.09
    # Triggers settle faster — throttle and fire want to feel responsive, but
    # still not instantaneous.
    trigger_smooth_time: float = 0.06
    # Proportional gain for the closed-loop `aim_at` controller.
    aim_gain: float = 2.2
    # Aim is considered converged inside this radius (normalized 0-1 units).
    aim_deadzone: float = 0.02
    # Cap on aim stick deflection, so a far-away target doesn't whip the camera.
    aim_max_speed: float = 0.85
    # Plant model for aim dead-reckoning: how far the view moves, in screen
    # widths per second, at full right-stick deflection. Game-specific; tune it
    # by watching whether the agent overshoots (too high) or crawls (too low).
    aim_rate: float = 1.4


@dataclass(slots=True)
class SafetyConfig:
    """Ways to make the agent stop."""

    # If the brain produces no tool call and no frame ack for this long, release
    # every input. Distinct from intent TTL: this covers a wholly dead session.
    deadman_timeout_s: float = 6.0
    # Physical controller input above this magnitude takes control away from the
    # agent immediately.
    takeover_stick_threshold: float = 0.35
    # Agent stays suspended this long after the human stops touching the pad.
    takeover_release_s: float = 1.5
    # Panic key (releases everything and exits). Virtual-key code; 0x23 is END.
    panic_vk: int = 0x23
    # Poll rate for the physical pad / panic key.
    input_poll_hz: float = 250.0


@dataclass(slots=True)
class Config:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    # Free-text description of the game and what the agent should try to do.
    # This lands in the model's system instruction.
    goal: str = "Play the game well. Survive, make progress, and avoid getting stuck."
    game: str = "an unknown video game"
    # Don't touch a real virtual controller; log what would have been pressed.
    dry_run: bool = False
    # Print a live telemetry HUD to the terminal.
    hud: bool = True
