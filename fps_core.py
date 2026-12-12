#!/usr/bin/env python3
"""
Android FPS Monitor — Stage 1: measurement core.

MEASUREMENT METHOD (revised after real-device testing)
--------------------------------------------------------
The original design used `dumpsys gfxinfo <package> framestats`, which
only sees frames drawn through Android's HWUI/View pipeline. Testing
against a real device (itel A662LM, Android 12 Go) with a real game
(Call of Duty: Mobile) showed that assumption breaking in practice:
the game renders gameplay directly to its own SurfaceView, which HWUI
never sees, so gfxinfo's frame counter stayed almost frozen (a couple
of frames a second) no matter how much was actually happening on
screen — this was confirmed by watching `Total frames rendered:` not
move between two probes taken 1.5s apart during active play.

This module now reads timing from `dumpsys SurfaceFlinger --latency
<layer_name>` instead, targeted at the game's own render surface
(found automatically by name via `dumpsys SurfaceFlinger --list`).
This works regardless of which rendering pipeline the app uses
internally (HWUI, SurfaceView/GL, Vulkan, etc.) because it measures at
the compositor, after every app has already drawn — it's the same
technique GPU-profiling and frame-pacing tools use. Verified against
real output from the phone above: it correctly resolved to ~30fps
(with the game's periodic 60Hz-cadence frames included), matching the
expected behavior of a frame-rate-capped mobile shooter on this SoC.

Standard library only. Runs on Windows, macOS, or Linux as long as
`adb` is installed and on PATH (or passed explicitly).

ACCURACY NOTE: this measures the rate at which the app's surface
actually presents frames to the compositor. That is a strong proxy
for "the FPS the player sees," but it is still not literally identical
to a game engine's internal simulation-tick rate. Treat it as an
accurate on-screen frame rate, not an engine-internal ground truth —
see README.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from collections import deque
from dataclasses import dataclass
from typing import Optional

NS_PER_SEC = 1_000_000_000
ROLLING_WINDOW_FRAMES = 600

# Every real frame interval now feeds the avg/min/1%-low stats (see
# FpsCalculator docstring for why), so this needs to cover a full
# play session rather than ~120 one-per-second polls. At floats-only
# 8 bytes each, even 50,000 entries is ~400KB — trivial — and covers
# roughly 15-25 minutes of continuous play at 30-60fps.
SESSION_SAMPLE_CAPACITY = 50_000

# The main "current FPS" number shown to the user is smoothed over
# this many of the most recent real frame intervals, so a single
# anomalous frame (e.g. one 1000ms hitch) doesn't make the display
# flash "1 FPS" for a full second — confirmed necessary after
# real-device testing showed exactly that happening repeatedly during
# an otherwise-normal match.
CURRENT_FPS_SMOOTHING_WINDOW = 5

# A frame slower than this is counted as a "hitch" (see hitch_count on
# FpsSnapshot) even though it's far short of MAX_FRAME_INTERVAL_NS —
# real stutters, not scene transitions. 10 FPS (100ms/frame) sits
# comfortably below the 15-20fps dips seen during normal action in
# real-device testing, so it flags genuine stalls without flagging
# ordinary frame-rate variance.
HITCH_FPS_THRESHOLD = 10.0

# A gap between consecutive frames longer than this is treated as a
# scene transition / loading stall, not a real slow gameplay frame —
# confirmed necessary after real-device testing showed a ~9-second
# lobby-load stall being recorded as a literal "0.1 FPS" sample, which
# then sat in the rolling window poisoning the reported minimum FPS
# for the rest of the session.
MAX_FRAME_INTERVAL_NS = 2_000_000_000  # 2 seconds

# SurfaceFlinger uses this sentinel (int64 max) in --latency output to
# mark a buffer slot that hasn't presented a frame yet — must be
# filtered out, not treated as a real timestamp.
INT64_SENTINEL = 9223372036854775807

# Legacy gfxinfo column names, kept only in case a future game DOES
# render through HWUI and this path is revived — not used by the
# current SurfaceFlinger-based pipeline below.
FRAME_START_COL_CANDIDATES = ("INTENDED_VSYNC", "VSYNC")
FRAME_END_COL_CANDIDATES = ("FRAME_COMPLETED", "SWAP_BUFFERS_COMPLETED", "DEQUEUE_BUFFER_DURATION")


# --------------------------------------------------------------------------
# Foreground-app detection (for the "a different game is running" prompt)
# --------------------------------------------------------------------------

# Matches a line like:
#   mCurrentFocus=Window{2b17fcb u0 com.tencent.ig/com.tencent.ig.SplashActivity}
# from `dumpsys window`. The activity name after '/' is ignored — only
# the package before it is extracted.
FOREGROUND_PACKAGE_RE = re.compile(r"mCurrentFocus=Window\{\S+ u\d+ ([^/}\s]+)(?:/[^}]*)?\}")

# Packages that are never worth offering to "switch to" — system UI,
# launchers, keyboards, etc. This is a best-effort denylist by
# substring, not an exhaustive list of every OEM's package names.
SYSTEM_PACKAGE_MARKERS = ("systemui", "launcher", "inputmethod", "android.settings", "android.settings")


def parse_foreground_package(raw_output: str) -> Optional[str]:
    """Extracts the foreground app's package name from `dumpsys window`
    (or a pre-grepped `mCurrentFocus` line) output. Returns None for
    empty/unrecognized output rather than raising."""
    if not raw_output or not raw_output.strip():
        return None
    match = FOREGROUND_PACKAGE_RE.search(raw_output)
    if not match:
        return None
    pkg = match.group(1).strip()
    return pkg or None


def is_system_package(package: str) -> bool:
    lowered = package.lower()
    return any(marker in lowered for marker in SYSTEM_PACKAGE_MARKERS)


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class FpsSnapshot:
    current_fps: Optional[float] = None  # smoothed over CURRENT_FPS_SMOOTHING_WINDOW real frames
    average_fps: Optional[float] = None  # session-wide, from every real frame interval
    minimum_fps: Optional[float] = None  # session-wide
    frame_time_ms: Optional[float] = None  # derived from the smoothed current_fps, for display consistency
    low_1_percent: Optional[float] = None
    low_0_1_percent: Optional[float] = None
    sample_count: int = 0
    hitch_count: int = 0  # cumulative frames slower than HITCH_FPS_THRESHOLD this session
    stalled: bool = False  # True when the most recent gap between frames
    # looked like a scene/loading transition (see MAX_FRAME_INTERVAL_NS)
    # rather than an actual slow gameplay frame. A caller/UI should show
    # something like "Loading..." instead of a real FPS number when set.

    def as_overlay_string(self) -> str:
        """Compact string that will eventually be sent to the phone:
        current,avg,min,frametime"""
        def f(v):
            return "0" if v is None else f"{v:.1f}"
        return f"{f(self.current_fps)},{f(self.average_fps)},{f(self.minimum_fps)},{f(self.frame_time_ms)}"


@dataclass
class DeviceInfo:
    serial: str = ""
    model: str = ""
    android_version: str = ""


# --------------------------------------------------------------------------
# ADB wrapper
# --------------------------------------------------------------------------

class AdbError(RuntimeError):
    pass


class Adb:
    """Thin wrapper around the `adb` binary with defensive error handling."""

    def __init__(self, adb_path: Optional[str] = None):
        self.adb_path = adb_path or shutil.which("adb") or "adb"

    def _run(self, args: list[str], timeout: float = 5.0) -> str:
        try:
            kwargs = {}
            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            result = subprocess.run(
                [self.adb_path, *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                **kwargs,
            )
        except FileNotFoundError as e:
            raise AdbError(
                "adb executable not found. Install Android platform-tools "
                "and make sure adb is on your PATH."
            ) from e
        except subprocess.TimeoutExpired as e:
            raise AdbError(f"adb command timed out: {' '.join(args)}") from e

        if result.returncode != 0 and "error" in (result.stderr or "").lower():
            raise AdbError(result.stderr.strip() or f"adb failed: {' '.join(args)}")
        return result.stdout

    def is_available(self) -> bool:
        return shutil.which(self.adb_path) is not None or self.adb_path == "adb"

    def start_server(self) -> None:
        try:
            self._run(["start-server"], timeout=10)
        except AdbError:
            pass  # devices() will surface the real problem

    def list_devices(self) -> list[tuple[str, str]]:
        out = self._run(["devices"], timeout=5)
        devices = []
        for line in out.splitlines()[1:]:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            serial, state = line.split("\t", 1)
            devices.append((serial.strip(), state.strip()))
        return devices

    def shell(self, serial: str, command: str, timeout: float = 5.0) -> str:
        return self._run(["-s", serial, "shell", command], timeout=timeout)

    def get_prop(self, serial: str, prop: str) -> str:
        return self.shell(serial, f"getprop {prop}", timeout=3).strip()

    def list_third_party_packages(self, serial: str) -> list[str]:
        out = self.shell(serial, "pm list packages -3", timeout=8)
        return [
            line.strip()[len("package:"):].strip()
            for line in out.splitlines()
            if line.strip().startswith("package:")
        ]

    def gfxinfo_framestats(self, serial: str, package: str) -> str:
        # Kept for potential future use (see module docstring) — not
        # called by the current measurement path.
        return self.shell(serial, f"dumpsys gfxinfo {package} framestats", timeout=4)

    def is_package_running(self, serial: str, package: str) -> bool:
        try:
            out = self.shell(serial, f"pidof {package}", timeout=3)
            return bool(out.strip())
        except AdbError:
            return False

    def list_surfaceflinger_layers(self, serial: str) -> str:
        return self.shell(serial, "dumpsys SurfaceFlinger --list", timeout=5)

    def surface_latency(self, serial: str, layer_name: str) -> str:
        # Wrap layer_name in single quotes so /system/bin/sh on the device
        # does not interpret '(', ')', or '#' in Android 15 (BLAST)#<id>
        # layer names; escape any embedded single quote safely.
        escaped = layer_name.replace("'", "'\\''")
        return self.shell(serial, f"dumpsys SurfaceFlinger --latency '{escaped}'", timeout=5)

    def get_foreground_package(self, serial: str) -> Optional[str]:
        # grep runs on-device so only the matching line comes back over
        # ADB, not the full (often huge) window dump.
        try:
            raw = self.shell(serial, "dumpsys window | grep mCurrentFocus", timeout=5)
        except AdbError:
            return None
        return parse_foreground_package(raw)


# --------------------------------------------------------------------------
# Framestats parsing
# --------------------------------------------------------------------------

class FramestatsParser:
    """
    Robust parser for `dumpsys gfxinfo <pkg> framestats` output.
    Never raises on malformed input — always returns a (possibly empty)
    list of frame-completion timestamps in nanoseconds.
    """

    PROFILE_BLOCK_RE = re.compile(r"---PROFILEDATA---(.*?)---PROFILEDATA---", re.DOTALL)

    def parse(self, raw_output: str) -> list[int]:
        if not raw_output or not raw_output.strip():
            return []

        block_match = self.PROFILE_BLOCK_RE.search(raw_output)
        if not block_match:
            return []

        lines = [ln for ln in block_match.group(1).strip().splitlines() if ln.strip()]
        if len(lines) < 2:
            return []

        header = [h.strip() for h in lines[0].split(",")]
        header_normalized = [self._normalize_col(h) for h in header]
        start_idx = self._find_column(header_normalized, FRAME_START_COL_CANDIDATES)
        end_idx = self._find_column(header_normalized, FRAME_END_COL_CANDIDATES)
        if start_idx is None or end_idx is None:
            return []

        timestamps: list[int] = []
        for row in lines[1:]:
            fields = row.split(",")
            if len(fields) <= max(start_idx, end_idx):
                continue
            ts = self._safe_int(fields[end_idx].strip())
            if ts is None or ts <= 0:
                continue
            timestamps.append(ts)

        return sorted(set(timestamps))

    @staticmethod
    def _find_column(header_normalized: list[str], candidates: tuple[str, ...]) -> Optional[int]:
        normalized_candidates = [FramestatsParser._normalize_col(c) for c in candidates]
        for candidate in normalized_candidates:
            if candidate in header_normalized:
                return header_normalized.index(candidate)
        return None

    @staticmethod
    def _normalize_col(name: str) -> str:
        """Different Android/OEM builds report framestats headers in
        different cases/separators — some use ALL_CAPS_WITH_UNDERSCORES
        (e.g. FRAME_COMPLETED), others use camelCase (e.g.
        FrameCompleted, seen on this itel A662LM / Android 12 Go build).
        Normalizing to lowercase-no-separators lets one candidate list
        match either style."""
        return name.strip().lower().replace("_", "").replace("-", "")

    @staticmethod
    def _safe_int(value: str) -> Optional[int]:
        try:
            return int(value)
        except (ValueError, TypeError):
            return None


# --------------------------------------------------------------------------
# Surface discovery (auto-find the game's render layer by package name)
# --------------------------------------------------------------------------

class SurfaceFinder:
    """
    Finds the SurfaceFlinger layer name for a given package from the
    output of `dumpsys SurfaceFlinger --list`, supporting both plain
    Android 12 layer lines and Android 15 `RequestedLayerState{...}`
    wrapper lines with `(BLAST)#<id>`.

    Preference order:
    1. A "SurfaceView[<package>/...]" layer with a "(BLAST)" suffix —
       this is the actual game-rendering surface on modern
       (BLAST-based) Android versions, and is what we confirmed works
       against the target device.
    2. Any "SurfaceView[<package>/...]" or "SurfaceView - <package>..."
       layer (older Android without BLAST).

    Deliberately NOT included: a generic "any layer line containing the
    package name" fallback. An earlier version had one, and real-device
    testing showed it silently locking onto
    "ActivityRecordInputSink com.activision.callofduty.shooter/..." —
    an input-routing helper, not a rendering surface — during a brief
    permission-dialog screen with no real game surface yet.
    """

    LAYER_TOKEN_RE = re.compile(
        r"(SurfaceView(?:\[[^\]]+\]|\s*-\s*[^\s#]+)(?:\(BLAST\))?#\d+)"
    )

    def find(self, list_output: str, package: str) -> Optional[str]:
        if not list_output or not list_output.strip():
            return None

        candidates: list[str] = []
        for raw_line in list_output.splitlines():
            line = raw_line.strip()
            if not line or package not in line:
                continue

            if "ActivityRecordInputSink" in line or line.startswith(("Background for ", "Bounds for ")):
                continue

            # Extract clean `SurfaceView[pkg/Act](BLAST)#123` even when wrapped
            # inside Android 15 `RequestedLayerState{... parentId=...}`
            match = self.LAYER_TOKEN_RE.search(line)
            if match and f"/{package}" in match.group(1) or (match and f"[{package}" in match.group(1)):
                candidates.append(match.group(1))
                continue

            if line.startswith("SurfaceView[") or line.startswith("SurfaceView - "):
                hash_match = re.match(r"^(.*?#\d+)\b", line)
                candidates.append(hash_match.group(1) if hash_match else line)

        blast_matches = [c for c in candidates if "(BLAST)" in c]
        if blast_matches:
            return blast_matches[0]
        if candidates:
            return candidates[0]

        return None


# --------------------------------------------------------------------------
# SurfaceFlinger --latency parsing
# --------------------------------------------------------------------------

class SurfaceLatencyParser:
    """
    Parses `dumpsys SurfaceFlinger --latency <layer>` output.

    Format: first line is the display refresh period in nanoseconds.
    Every following line is three whitespace-separated int64 values:
    desired-present-time, actual-present-time, frame-ready-time. A
    line of all zeros (or containing the int64-max sentinel) means an
    empty/pending buffer slot and must be skipped, not treated as a
    real frame. "unable to find layer"-type error text, empty output,
    and short/malformed lines are all handled without raising.
    """

    def parse(self, raw_output: str) -> tuple[Optional[int], list[int]]:
        if not raw_output or not raw_output.strip():
            return None, []

        lines = [ln.strip() for ln in raw_output.strip().splitlines() if ln.strip()]
        if not lines:
            return None, []

        refresh_period = self._safe_int(lines[0])
        # A layer-not-found error or similar message won't parse as an
        # int at all — that's our signal this layer name is stale/wrong
        # rather than a real reading.
        if refresh_period is None:
            return None, []

        timestamps: list[int] = []
        for line in lines[1:]:
            parts = line.split()
            if len(parts) < 2:
                continue
            actual_present = self._safe_int(parts[1])
            if actual_present is None:
                continue
            if actual_present <= 0 or actual_present == INT64_SENTINEL:
                continue  # empty/pending buffer slot, not a real frame
            timestamps.append(actual_present)

        return refresh_period, sorted(set(timestamps))

    @staticmethod
    def _safe_int(value: str) -> Optional[int]:
        try:
            return int(value)
        except (ValueError, TypeError):
            return None


# --------------------------------------------------------------------------
# FPS calculation
# --------------------------------------------------------------------------

class FpsCalculator:
    """
    Turns a stream of frame-completion timestamps into display-ready
    stats.

    Two separate things are tracked, deliberately:
    - `current_fps` (display value): smoothed over the last
      CURRENT_FPS_SMOOTHING_WINDOW real frames, so one anomalous
      frame doesn't make the live number flash "1 FPS" for a second.
    - `average_fps` / `minimum_fps` / percentile-lows (session
      stats): built from EVERY real frame interval seen this
      session, not just one sample per poll. An earlier version only
      derived one FPS reading per `ingest()` call (from the single
      most recent frame), even when several new frames arrived in
      that poll — which silently dropped most real per-frame data,
      including genuine hitches that just didn't happen to be the
      last frame in a poll, from the session statistics entirely.

    `hitch_count` is a cumulative count of frames slower than
    HITCH_FPS_THRESHOLD — real stutters are still visible even though
    they're smoothed out of the live `current_fps` number.
    """

    def __init__(self):
        self._seen_timestamps: deque[int] = deque(maxlen=ROLLING_WINDOW_FRAMES)
        self._seen_set: set[int] = set()
        self._last_processed_ts: Optional[int] = None

        self._session_samples: deque[float] = deque(maxlen=SESSION_SAMPLE_CAPACITY)
        self._recent_intervals: deque[float] = deque(maxlen=CURRENT_FPS_SMOOTHING_WINDOW)
        self._hitch_count = 0

    def ingest(self, frame_timestamps_ns: list[int]) -> FpsSnapshot:
        new_frames = [t for t in frame_timestamps_ns if t not in self._seen_set]
        for t in new_frames:
            self._seen_timestamps.append(t)
            self._seen_set.add(t)
        if len(self._seen_set) > len(self._seen_timestamps):
            self._seen_set = set(self._seen_timestamps)

        snapshot = FpsSnapshot()

        for t in new_frames:
            if self._last_processed_ts is None:
                # First frame ever seen — no prior frame to measure an
                # interval against yet.
                self._last_processed_ts = t
                continue

            interval = t - self._last_processed_ts
            self._last_processed_ts = t

            if interval <= 0:
                continue  # out-of-order/duplicate timestamp, ignore

            if interval > MAX_FRAME_INTERVAL_NS:
                # Scene transition / loading stall (e.g. the ~9-second
                # lobby-load gap seen on real device testing) — not a
                # real slow gameplay frame. Excluded from both the
                # session stats and the smoothing window so it can't
                # poison minimum/1%-low or make current_fps read ~0.
                snapshot.stalled = True
                continue

            fps = NS_PER_SEC / interval
            if fps >= 240:  # sanity guard vs. garbage timestamps
                continue

            self._session_samples.append(fps)
            self._recent_intervals.append(fps)
            if fps < HITCH_FPS_THRESHOLD:
                self._hitch_count += 1

        snapshot.hitch_count = self._hitch_count

        if self._recent_intervals:
            snapshot.current_fps = sum(self._recent_intervals) / len(self._recent_intervals)
            snapshot.frame_time_ms = 1000.0 / snapshot.current_fps

        if self._session_samples:
            samples = list(self._session_samples)
            snapshot.sample_count = len(samples)
            snapshot.average_fps = sum(samples) / len(samples)
            snapshot.minimum_fps = min(samples)
            if len(samples) >= 20:
                snapshot.low_1_percent = self._percentile_low(sorted(samples), 0.01)
            if len(samples) >= 100:
                snapshot.low_0_1_percent = self._percentile_low(sorted(samples), 0.001)

        return snapshot

    @staticmethod
    def _percentile_low(sorted_samples: list[float], fraction: float) -> float:
        count = max(1, int(len(sorted_samples) * fraction))
        return sum(sorted_samples[:count]) / count

    def reset(self) -> None:
        self._seen_timestamps.clear()
        self._seen_set.clear()
        self._last_processed_ts = None
        self._session_samples.clear()
        self._recent_intervals.clear()
        self._hitch_count = 0