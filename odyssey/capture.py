"""Realtime screen capture.

Design rule: the capture thread must never block anything else, and consumers
must never receive a stale frame just because they were slow. So capture
publishes into a single latest-wins slot. A slow consumer skips frames; it does
not build a backlog. For a realtime agent, a dropped frame is free and a late
frame is actively harmful.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


def enable_dpi_awareness() -> None:
    """Opt into per-monitor DPI awareness.

    Without this, Windows lies to us about window rectangles on any display
    with scaling other than 100%, and the capture region silently lands in the
    wrong place. Must run before any geometry query or capture backend init.
    """
    if sys.platform != "win32":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:  # noqa: BLE001 - older Windows, fall through
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:  # noqa: BLE001
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            log.debug("could not set DPI awareness")


@dataclass(slots=True)
class Frame:
    """One captured frame plus the moment it was grabbed."""

    image: np.ndarray  # HxWx3, BGR
    captured_at: float  # time.perf_counter()
    seq: int

    @property
    def age_s(self) -> float:
        return time.perf_counter() - self.captured_at


class LatestFrame:
    """A thread-safe latest-wins slot.

    Writers never block. Readers either take whatever is current, or wait for
    something strictly newer than what they last saw.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame: Frame | None = None
        self._seq = 0

    def publish(self, image: np.ndarray, captured_at: float) -> None:
        with self._cond:
            self._seq += 1
            self._frame = Frame(image=image, captured_at=captured_at, seq=self._seq)
            self._cond.notify_all()

    def get(self) -> Frame | None:
        with self._lock:
            return self._frame

    def wait_newer(self, last_seq: int, timeout: float = 1.0) -> Frame | None:
        """Block until a frame newer than `last_seq` exists, or timeout."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while self._frame is None or self._frame.seq <= last_seq:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            return self._frame


def find_window_rect(title_substring: str) -> tuple[int, int, int, int] | None:
    """Return the client-area rect of the first visible window matching a title.

    Returns physical-pixel (left, top, right, bottom) in screen coordinates, or
    None if no match. We use the *client* area so window borders and title bars
    don't end up in the model's view.
    """
    if sys.platform != "win32":
        return None
    try:
        import win32con
        import win32gui
    except ImportError:
        log.warning("pywin32 not installed; cannot target a window by title")
        return None

    needle = title_substring.lower()
    matches: list[int] = []

    def _enum(hwnd: int, _ctx: object) -> None:
        if not win32gui.IsWindowVisible(hwnd):
            return
        if win32gui.IsIconic(hwnd):  # minimized windows have meaningless rects
            return
        text = win32gui.GetWindowText(hwnd)
        if text and needle in text.lower():
            matches.append(hwnd)

    win32gui.EnumWindows(_enum, None)
    if not matches:
        return None

    hwnd = matches[0]
    # GetClientRect is window-relative; map its corners into screen space.
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    sx, sy = win32gui.ClientToScreen(hwnd, (left, top))
    ex, ey = win32gui.ClientToScreen(hwnd, (right, bottom))
    if ex - sx < 16 or ey - sy < 16:
        return None
    _ = win32con  # imported for clarity of intent; geometry needs no constants
    return (sx, sy, ex, ey)


def list_windows() -> list[tuple[str, tuple[int, int, int, int]]]:
    """Every visible, non-trivial top-level window, for `--list-windows`."""
    if sys.platform != "win32":
        return []
    try:
        import win32gui
    except ImportError:
        return []

    found: list[tuple[str, tuple[int, int, int, int]]] = []

    def _enum(hwnd: int, _ctx: object) -> None:
        if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            return
        title = win32gui.GetWindowText(hwnd)
        if not title:
            return
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        sx, sy = win32gui.ClientToScreen(hwnd, (left, top))
        ex, ey = win32gui.ClientToScreen(hwnd, (right, bottom))
        if ex - sx < 200 or ey - sy < 200:  # skip tray/tooltip-sized windows
            return
        found.append((title, (sx, sy, ex, ey)))

    win32gui.EnumWindows(_enum, None)
    return found


class CaptureThread(threading.Thread):
    """Grabs frames as fast as the backend allows and publishes the latest."""

    def __init__(self, cfg, latest: LatestFrame) -> None:  # cfg: CaptureConfig
        super().__init__(name="odyssey-capture", daemon=True)
        self.cfg = cfg
        self.latest = latest
        self._stop = threading.Event()
        self._backend_name = "none"
        self._region: tuple[int, int, int, int] | None = None
        self.frames_captured = 0
        self.last_error: str | None = None
        self._rate_window: list[float] = []
        self.fps = 0.0

    def _tick_rate(self, now: float) -> None:
        """Rolling capture rate over the last couple of seconds."""
        self._rate_window.append(now)
        cutoff = now - 2.0
        while self._rate_window and self._rate_window[0] < cutoff:
            self._rate_window.pop(0)
        if len(self._rate_window) > 1:
            span = self._rate_window[-1] - self._rate_window[0]
            self.fps = (len(self._rate_window) - 1) / span if span > 0 else 0.0

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def region(self) -> tuple[int, int, int, int] | None:
        return self._region

    def stop(self) -> None:
        self._stop.set()

    def _resolve_region(self) -> tuple[int, int, int, int] | None:
        if self.cfg.region:
            return tuple(self.cfg.region)  # type: ignore[return-value]
        if self.cfg.window_title:
            rect = find_window_rect(self.cfg.window_title)
            if rect is None:
                log.warning("window %r not found; capturing full monitor",
                            self.cfg.window_title)
            return rect
        return None

    def run(self) -> None:
        enable_dpi_awareness()
        backend = self.cfg.backend
        if backend == "auto":
            backend = "dxcam" if sys.platform == "win32" else "mss"
        try:
            if backend == "dxcam":
                self._run_dxcam()
            else:
                self._run_mss()
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            log.exception("capture backend %s failed", backend)
            if backend == "dxcam" and not self._stop.is_set():
                log.warning("falling back to mss capture")
                try:
                    self._run_mss()
                except Exception:  # noqa: BLE001
                    log.exception("mss fallback also failed")

    # -- backends ---------------------------------------------------------

    def _grab_once_mss(self, region: tuple[int, int, int, int] | None) -> np.ndarray | None:
        """A single guaranteed frame, whatever the desktop is doing."""
        import cv2
        import mss

        try:
            with mss.MSS() as sct:
                if region:
                    left, top, right, bottom = region
                    area = {"left": left, "top": top,
                            "width": right - left, "height": bottom - top}
                else:
                    idx = min(self.cfg.monitor + 1, len(sct.monitors) - 1)
                    area = sct.monitors[idx]
                return cv2.cvtColor(np.asarray(sct.grab(area)), cv2.COLOR_BGRA2BGR)
        except Exception:  # noqa: BLE001
            log.debug("mss seed grab failed", exc_info=True)
            return None

    def _run_dxcam(self) -> None:
        """Desktop Duplication, polled.

        Two behaviours of the underlying API shape this loop. It only produces
        a frame when the screen *changes*, so a paused game or a menu yields
        nothing at all — including the very first grab, which is why we seed
        from mss. And because a consumer still needs a current view of a static
        screen, we republish the last image on a keepalive rather than letting
        the pipeline go dry.
        """
        import dxcam

        self._backend_name = "dxcam"
        self._region = self._resolve_region()
        camera = dxcam.create(output_idx=self.cfg.monitor, output_color="BGR")
        if camera is None:
            raise RuntimeError(f"dxcam found no output at index {self.cfg.monitor}")

        period = 1.0 / max(self.cfg.target_fps, 1)
        # Republish a static screen often enough that the newest available
        # frame is never meaningfully stale. Costs nothing — it re-publishes
        # the same array — and it keeps the uplink's on-demand grab fresh.
        keepalive = 0.05

        last_image = self._grab_once_mss(self._region)
        last_publish = 0.0
        if last_image is not None:
            last_publish = time.perf_counter()
            self.latest.publish(last_image, last_publish)
            self.frames_captured += 1
            self._tick_rate(last_publish)

        next_region_check = time.perf_counter() + self.cfg.window_poll_interval_s
        try:
            while not self._stop.is_set():
                started = time.perf_counter()
                try:
                    image = camera.grab(region=self._region)
                except Exception:  # noqa: BLE001 - transient device loss
                    log.debug("dxcam grab failed", exc_info=True)
                    image = None

                now = time.perf_counter()
                if image is not None:
                    last_image = image
                    last_publish = now
                    self.latest.publish(image, now)
                    self.frames_captured += 1
                    self._tick_rate(now)
                elif last_image is not None and now - last_publish >= keepalive:
                    # Same pixels, fresh timestamp: the screen genuinely has
                    # not changed, and downstream must not conclude we died.
                    last_publish = now
                    self.latest.publish(last_image, now)
                    # Counted toward the rate but not `frames_captured`: the
                    # pipeline is healthy, the screen just isn't moving.
                    self._tick_rate(now)

                # Games get alt-tabbed, moved, and resized mid-session; follow.
                if self.cfg.window_title and now >= next_region_check:
                    next_region_check = now + self.cfg.window_poll_interval_s
                    new_region = self._resolve_region()
                    if new_region and new_region != self._region:
                        log.info("target window moved -> %s", new_region)
                        self._region = new_region
                        last_image = self._grab_once_mss(new_region)

                elapsed = time.perf_counter() - started
                if elapsed < period:
                    time.sleep(period - elapsed)
        finally:
            try:
                camera.release()
            except Exception:  # noqa: BLE001
                pass

    def _run_mss(self) -> None:
        import cv2
        import mss

        self._backend_name = "mss"
        min_period = 1.0 / max(self.cfg.target_fps, 1)
        with mss.MSS() as sct:
            monitors = sct.monitors
            # monitors[0] is the union of all displays; real ones start at 1.
            idx = min(self.cfg.monitor + 1, len(monitors) - 1)
            next_region_check = 0.0
            grab_area = monitors[idx]
            while not self._stop.is_set():
                started = time.perf_counter()
                if started >= next_region_check:
                    next_region_check = started + self.cfg.window_poll_interval_s
                    region = self._resolve_region()
                    if region:
                        left, top, right, bottom = region
                        grab_area = {"left": left, "top": top,
                                     "width": right - left, "height": bottom - top}
                        self._region = region
                    else:
                        grab_area = monitors[idx]

                raw = sct.grab(grab_area)
                # mss hands back BGRA; the rest of the pipeline speaks BGR.
                image = cv2.cvtColor(np.asarray(raw), cv2.COLOR_BGRA2BGR)
                published_at = time.perf_counter()
                self.latest.publish(image, published_at)
                self.frames_captured += 1
                self._tick_rate(published_at)

                elapsed = time.perf_counter() - started
                if elapsed < min_period:
                    time.sleep(min_period - elapsed)
