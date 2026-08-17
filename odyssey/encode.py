"""Turning captured frames into something cheap enough to stream.

Frames dominate both the latency and the token cost of this agent, so the
encoder's job is to throw away everything the model doesn't need: resolution
beyond what's legible, colour fidelity, and above all *old frames*.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(slots=True)
class EncodedFrame:
    data: bytes
    mime_type: str
    width: int
    height: int
    source_width: int
    source_height: int
    captured_at: float
    seq: int

    @property
    def kilobytes(self) -> float:
        return len(self.data) / 1024.0


def downscale(image: np.ndarray, max_edge: int) -> np.ndarray:
    """Shrink so the long edge is at most `max_edge`, preserving aspect ratio."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_edge:
        return image
    scale = max_edge / longest
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    # INTER_AREA is the right filter for downscaling — it averages rather than
    # point-samples, which keeps thin UI elements like health bars from
    # disappearing entirely between sample points.
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def encode_frame(frame, max_edge: int, jpeg_quality: int) -> EncodedFrame | None:
    """Downscale and JPEG-encode a captured frame."""
    image = frame.image
    if image is None or image.size == 0:
        return None

    source_height, source_width = image.shape[:2]

    # dxcam can hand back BGRA depending on the output format; drop alpha.
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    small = downscale(image, max_edge)
    ok, buffer = cv2.imencode(
        ".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    )
    if not ok:
        log.warning("JPEG encode failed")
        return None

    height, width = small.shape[:2]
    return EncodedFrame(
        data=buffer.tobytes(),
        mime_type="image/jpeg",
        width=width,
        height=height,
        source_width=source_width,
        source_height=source_height,
        captured_at=frame.captured_at,
        seq=frame.seq,
    )


def scene_signature(image: np.ndarray, size: tuple[int, int] = (32, 18)) -> np.ndarray:
    """A tiny greyscale fingerprint of a frame, for change detection.

    Costs about 0.1 ms. Coarse on purpose: we want to know whether the *scene*
    is moving, not whether a few pixels flickered.
    """
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return small.astype(np.int16)


def scene_change(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference between two signatures, 0.0 to 1.0."""
    if a is None or b is None or a.shape != b.shape:
        return 1.0
    return float(np.mean(np.abs(a - b))) / 255.0


def point_1000_to_unit(y: float, x: float) -> tuple[float, float]:
    """Convert the robotics models' `[y, x]` 0-1000 point into `(x, y)` 0-1.

    Gemini's spatial-reasoning output is normalized to a 0-1000 grid with the
    vertical axis first — a convention that is easy to get backwards, so every
    conversion in this codebase goes through here.
    """
    return (max(0.0, min(1.0, x / 1000.0)), max(0.0, min(1.0, y / 1000.0)))


def unit_to_screen(
    x: float, y: float, region: tuple[int, int, int, int] | None,
    fallback: tuple[int, int] = (1920, 1080),
) -> tuple[int, int]:
    """Map a normalized point back into absolute screen pixels."""
    if region:
        left, top, right, bottom = region
        return (int(left + x * (right - left)), int(top + y * (bottom - top)))
    return (int(x * fallback[0]), int(y * fallback[1]))
