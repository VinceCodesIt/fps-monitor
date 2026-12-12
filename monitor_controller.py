#!/usr/bin/env python3
"""
Stage 2 controller: runs the same measurement pipeline from fps_core.py
on a background thread and reports state/results through callbacks, so
a GUI (or anything else) never blocks waiting on ADB.

Deliberately has NO GUI toolkit import. This lets the polling/state
logic be unit-tested directly (see test suite in this conversation) —
the sandbox this was built in has no display and no tkinter module
available, so keeping this file toolkit-free was the only way to
actually verify the control-flow logic before handing it over, rather
than asking you to be the only one who ever exercises it.

Threading contract: every `on_*` callback may be invoked from the
background polling thread, NOT the main/GUI thread. A Tkinter (or any
other) GUI consuming these callbacks MUST marshal back to its own main
thread before touching any widgets (e.g. via `root.after(0, ...)`).
This module never touches a GUI toolkit itself, so it has no way to
enforce that — it's on the caller.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from fps_core import (
    Adb,
    AdbError,
    DeviceInfo,
    FpsCalculator,
    FpsSnapshot,
    SurfaceFinder,
    SurfaceLatencyParser,
    is_system_package,
)

POLL_INTERVAL_SECONDS = 1.0
REDISCOVER_AFTER_CONSECUTIVE_FAILURES = 3
EMPTY_DATA_REDISCOVER_THRESHOLD = 5
RECONNECT_BACKOFF_SECONDS = 2.0


class MonitorState:
    NO_ADB = "no_adb"
    NO_DEVICE = "no_device"
    UNAUTHORIZED = "unauthorized"
    NO_GAME_SELECTED = "no_game_selected"
    GAME_NOT_RUNNING = "game_not_running"
    SEARCHING_SURFACE = "searching_surface"
    MONITORING = "monitoring"
    RECONNECTING = "reconnecting"


@dataclass
class ControllerCallbacks:
    """Every field is a callable; unset ones default to a no-op so the
    GUI only needs to provide the callbacks it actually cares about."""
    on_status_change: Callable[[str, str], None] = lambda state, message: None
    on_device_info: Callable[[Optional[DeviceInfo]], None] = lambda device: None
    on_snapshot: Callable[[FpsSnapshot], None] = lambda snapshot: None
    # Called once when a NEW different foreground app is detected while
    # the tracked package isn't producing data. The GUI decides how to
    # ask the user (banner, dialog, etc.) and calls back via
    # controller.accept_foreground_switch() / dismiss_foreground_prompt().
    on_foreground_app_detected: Callable[[str], None] = lambda package: None
    on_log: Callable[[str], None] = lambda message: None


class FpsMonitorController:
    def __init__(self, callbacks: Optional[ControllerCallbacks] = None):
        self.adb = Adb()
        self.finder = SurfaceFinder()
        self.parser = SurfaceLatencyParser()
        self.calculator = FpsCalculator()
        self.callbacks = callbacks or ControllerCallbacks()

        self.device: Optional[DeviceInfo] = None
        self.package: str = ""
        self.state: str = MonitorState.NO_DEVICE

        self._surface_name: Optional[str] = None
        self._consecutive_failures = 0
        self._consecutive_empty_polls = 0
        self._last_prompted_foreground: Optional[str] = None
        self._foreground_prompt_open: Optional[str] = None  # package currently awaiting a GUI answer

        # Set by the GUI thread from a button click; read by the
        # background thread on its next tick. Simple attribute
        # read/write is safe here under the GIL for this single-value
        # handoff — no lock needed for this narrow a case.
        self._switch_requested: Optional[str] = None

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- public API (called from the GUI thread) ------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def set_package(self, package: str) -> None:
        self.package = package.strip()
        self._surface_name = None
        self._consecutive_failures = 0
        self._consecutive_empty_polls = 0
        self._last_prompted_foreground = None
        self._foreground_prompt_open = None
        self.calculator.reset()

    def accept_foreground_switch(self) -> None:
        """Call from the GUI when the user clicks 'Switch' on the
        foreground-app prompt."""
        if self._foreground_prompt_open:
            self._switch_requested = self._foreground_prompt_open
            self._foreground_prompt_open = None

    def dismiss_foreground_prompt(self) -> None:
        """Call from the GUI when the user dismisses/ignores the
        foreground-app prompt without switching."""
        self._last_prompted_foreground = self._foreground_prompt_open
        self._foreground_prompt_open = None

    def list_installed_packages(self) -> list[str]:
        if not self.device:
            return []
        try:
            return self.adb.list_third_party_packages(self.device.serial)
        except AdbError:
            return []

    # -- background thread loop -----------------------------------------

    def _set_state(self, state: str, message: str = "") -> None:
        self.state = state
        self.callbacks.on_status_change(state, message)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._tick()
            except AdbError as e:
                self.callbacks.on_log(f"ADB error: {e}")
                self._set_state(MonitorState.RECONNECTING, str(e))
                self.device = None
                self.callbacks.on_device_info(None)
                time.sleep(RECONNECT_BACKOFF_SECONDS)
                continue
            except Exception as e:  # last-resort guard: never crash the thread silently
                self.callbacks.on_log(f"Unexpected error (continuing): {e}")
                time.sleep(1.0)
                continue
            time.sleep(POLL_INTERVAL_SECONDS)

    def _tick(self) -> None:
        if not self.adb.is_available():
            self._set_state(MonitorState.NO_ADB, "adb not found on PATH")
            time.sleep(2.0)
            return

        devices = self.adb.list_devices()
        if not devices:
            self._set_state(MonitorState.NO_DEVICE, "No device detected")
            if self.device is not None:
                self.device = None
                self.callbacks.on_device_info(None)
            return

        serial, dstate = devices[0]
        if dstate == "unauthorized":
            self._set_state(MonitorState.UNAUTHORIZED, "Accept the USB debugging prompt on your phone")
            return
        if dstate != "device":
            self._set_state(MonitorState.NO_DEVICE, f"Device state: {dstate}")
            return

        if self.device is None or self.device.serial != serial:
            self.device = self._probe_device(serial)
            self.callbacks.on_device_info(self.device)

        # Handle a pending switch request from the GUI before anything else.
        if self._switch_requested:
            self.set_package(self._switch_requested)
            self.callbacks.on_log(f"switched tracking to {self.package}")
            self._switch_requested = None

        if not self.package:
            self._set_state(MonitorState.NO_GAME_SELECTED, "Select a game package")
            return

        # Checked every tick, unconditionally — NOT only when the tracked
        # package "looks broken" (not running / surface missing). Real
        # testing showed backgrounding a game usually does neither of
        # those: the process often stays alive and its render surface
        # can remain resolvable (just not producing new frames), so a
        # foreground check gated behind those conditions never fired at
        # all when switching to a different game while the first one sat
        # backgrounded but technically still "running".
        self._maybe_offer_foreground_switch(serial)

        if not self.adb.is_package_running(serial, self.package):
            self._set_state(MonitorState.GAME_NOT_RUNNING, f"{self.package} is not running")
            self._surface_name = None
            self.calculator.reset()
            return

        if self._surface_name is None:
            self._set_state(MonitorState.SEARCHING_SURFACE, "")
            list_output = self.adb.list_surfaceflinger_layers(serial)
            self._surface_name = self.finder.find(list_output, self.package)
            if self._surface_name is None:
                return
            self.callbacks.on_log(f"found surface: {self._surface_name}")
            self._consecutive_failures = 0
            self._consecutive_empty_polls = 0

        raw = self.adb.surface_latency(serial, self._surface_name)
        refresh_period, timestamps = self.parser.parse(raw)

        if refresh_period is None:
            self._consecutive_failures += 1
            if self._consecutive_failures >= REDISCOVER_AFTER_CONSECUTIVE_FAILURES:
                self.callbacks.on_log("surface seems to have gone stale, re-searching...")
                self._surface_name = None
                self.calculator.reset()
                self._consecutive_failures = 0
            return

        self._consecutive_failures = 0

        if not timestamps:
            self._consecutive_empty_polls += 1
            if self._consecutive_empty_polls >= EMPTY_DATA_REDISCOVER_THRESHOLD:
                self.callbacks.on_log("this surface never produced a frame — likely the wrong layer, re-searching...")
                self._surface_name = None
                self.calculator.reset()
                self._consecutive_empty_polls = 0
            self._set_state(MonitorState.SEARCHING_SURFACE, "no frame data from this surface yet")
            return

        self._consecutive_empty_polls = 0
        snapshot = self.calculator.ingest(timestamps)
        self._set_state(MonitorState.MONITORING, "")
        self.callbacks.on_snapshot(snapshot)

    def _probe_device(self, serial: str) -> DeviceInfo:
        model = self.adb.get_prop(serial, "ro.product.model") or "Unknown"
        version = self.adb.get_prop(serial, "ro.build.version.release") or "Unknown"
        return DeviceInfo(serial=serial, model=model, android_version=version)

    def _maybe_offer_foreground_switch(self, serial: str) -> None:
        foreground = self.adb.get_foreground_package(serial)
        # TEMPORARY DIAGNOSTIC — remove once the switch-prompt issue is
        # confirmed fixed. Shows what this check sees on every tick so
        # we can tell live whether detection itself is the problem or
        # something downstream (the GUI banner) is.
        self.callbacks.on_log(
            f"[debug] foreground={foreground!r} tracked={self.package!r} "
            f"prompt_open={self._foreground_prompt_open!r} last_prompted={self._last_prompted_foreground!r}"
        )

        if self._foreground_prompt_open is not None:
            return  # already waiting on a GUI answer for one; don't pile up more
        if foreground is None or foreground == self.package or is_system_package(foreground):
            return
        if foreground == self._last_prompted_foreground:
            return  # already asked about this one and it was dismissed
        self._foreground_prompt_open = foreground
        self.callbacks.on_foreground_app_detected(foreground)