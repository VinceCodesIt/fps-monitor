#!/usr/bin/env python3
"""
Android FPS Monitor — Stage 2: Windows GUI.

Thin Tkinter view layer around monitor_controller.FpsMonitorController.
All the actual polling/state-machine logic lives in monitor_controller.py
(and fps_core.py underneath that) and is unit-tested there — this file
only builds widgets and marshals controller callbacks onto the Tkinter
main thread via `root.after(0, ...)`, since Tkinter is not thread-safe
and the controller runs its polling loop on a background thread.

Run with: python fps_monitor_gui.py
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox

from fps_core import DeviceInfo, FpsSnapshot
from monitor_controller import ControllerCallbacks, FpsMonitorController, MonitorState

STATUS_LABELS = {
    MonitorState.NO_ADB: "adb not found on PATH",
    MonitorState.NO_DEVICE: "No device connected",
    MonitorState.UNAUTHORIZED: "Unauthorized — accept the prompt on your phone",
    MonitorState.NO_GAME_SELECTED: "Select a game package",
    MonitorState.GAME_NOT_RUNNING: "Game not running",
    MonitorState.SEARCHING_SURFACE: "Looking for the game's render surface...",
    MonitorState.MONITORING: "Monitoring",
    MonitorState.RECONNECTING: "Connection lost — retrying",
}


class FpsMonitorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Android FPS Monitor")
        self.root.geometry("400x480")
        self.root.resizable(False, False)

        callbacks = ControllerCallbacks(
            on_status_change=self._threadsafe(self._apply_status),
            on_device_info=self._threadsafe(self._apply_device_info),
            on_snapshot=self._threadsafe(self._apply_snapshot),
            on_foreground_app_detected=self._threadsafe(self._show_foreground_prompt),
            on_log=self._threadsafe(self._apply_log),
        )
        self.controller = FpsMonitorController(callbacks)

        self._build_ui()
        self.controller.start()

    # -- thread marshaling -------------------------------------------------

    def _threadsafe(self, fn):
        """Wraps a callback so it always runs on the Tkinter main thread,
        regardless of which thread the controller called it from."""
        def wrapper(*args, **kwargs):
            self.root.after(0, lambda: fn(*args, **kwargs))
        return wrapper

    # -- UI construction ----------------------------------------------------

    def _build_ui(self) -> None:
        pad = {"padx": 10, "pady": 4}

        ttk.Label(self.root, text="ANDROID FPS MONITOR", font=("Segoe UI", 13, "bold")).pack(pady=(12, 8))

        device_frame = ttk.LabelFrame(self.root, text="Device")
        device_frame.pack(fill="x", **pad)
        self.device_var = tk.StringVar(value="Device: —")
        self.android_var = tk.StringVar(value="Android: —")
        for var in (self.device_var, self.android_var):
            ttk.Label(device_frame, textvariable=var).pack(anchor="w", padx=8, pady=1)

        game_frame = ttk.LabelFrame(self.root, text="Game")
        game_frame.pack(fill="x", **pad)
        self.package_entry = ttk.Entry(game_frame)
        self.package_entry.insert(0, "com.example.game")
        self.package_entry.pack(fill="x", padx=8, pady=(6, 2))
        btn_row = ttk.Frame(game_frame)
        btn_row.pack(fill="x", padx=8, pady=(0, 6))
        ttk.Button(btn_row, text="Set Game", command=self._on_set_package).pack(side="left")
        ttk.Button(btn_row, text="List Installed Apps", command=self._on_list_apps).pack(side="left", padx=6)

        # Foreground-switch banner — hidden until the controller detects
        # a different app running while the tracked game isn't producing data.
        self.switch_frame = ttk.Frame(self.root, relief="ridge", borderwidth=1)
        self.switch_label_var = tk.StringVar(value="")
        ttk.Label(self.switch_frame, textvariable=self.switch_label_var, wraplength=360).pack(
            anchor="w", padx=8, pady=(6, 2)
        )
        switch_btn_row = ttk.Frame(self.switch_frame)
        switch_btn_row.pack(fill="x", padx=8, pady=(0, 6))
        ttk.Button(switch_btn_row, text="Switch", command=self._on_accept_switch).pack(side="left")
        ttk.Button(switch_btn_row, text="Ignore", command=self._on_dismiss_switch).pack(side="left", padx=6)
        # not packed initially — shown/hidden by _show_foreground_prompt / _hide_foreground_prompt

        stats_frame = ttk.LabelFrame(self.root, text="Statistics")
        stats_frame.pack(fill="x", **pad)
        self.fps_var = tk.StringVar(value="FPS:          —")
        self.frametime_var = tk.StringVar(value="Frame Time:   —")
        self.avg_var = tk.StringVar(value="Average:      —")
        self.min_var = tk.StringVar(value="Minimum:      —")
        self.hitches_var = tk.StringVar(value="Hitches:      —")
        big = ("Consolas", 22, "bold")
        ttk.Label(stats_frame, textvariable=self.fps_var, font=big).pack(anchor="w", padx=8, pady=(6, 4))
        for var in (self.frametime_var, self.avg_var, self.min_var, self.hitches_var):
            ttk.Label(stats_frame, textvariable=var, font=("Consolas", 10)).pack(anchor="w", padx=8, pady=1)

        status_frame = ttk.LabelFrame(self.root, text="Status")
        status_frame.pack(fill="x", **pad)
        self.status_var = tk.StringVar(value="Status:       Starting…")
        ttk.Label(status_frame, textvariable=self.status_var).pack(anchor="w", padx=8, pady=(6, 6))

        self.log_var = tk.StringVar(value="")
        ttk.Label(self.root, textvariable=self.log_var, foreground="#888", wraplength=370).pack(
            padx=10, pady=(0, 8)
        )

    # -- UI actions -----------------------------------------------------

    def _on_set_package(self) -> None:
        self._hide_foreground_prompt()
        self.controller.set_package(self.package_entry.get())
        self._reset_stats_display()

    def _on_list_apps(self) -> None:
        packages = self.controller.list_installed_packages()
        if not packages:
            messagebox.showinfo("Installed Apps", "No third-party packages found. Is the device connected?")
            return
        picker = tk.Toplevel(self.root)
        picker.title("Select a package")
        listbox = tk.Listbox(picker, width=50, height=15)
        for p in packages:
            listbox.insert("end", p)
        listbox.pack(padx=8, pady=8)

        def choose(_event=None):
            selection = listbox.curselection()
            if selection:
                pkg = listbox.get(selection[0])
                self.package_entry.delete(0, "end")
                self.package_entry.insert(0, pkg)
                self._on_set_package()
                picker.destroy()

        listbox.bind("<Double-Button-1>", choose)

    def _on_accept_switch(self) -> None:
        self.controller.accept_foreground_switch()
        self._hide_foreground_prompt()
        self.package_entry.delete(0, "end")
        self.package_entry.insert(0, self.controller.package)
        self._reset_stats_display()

    def _on_dismiss_switch(self) -> None:
        self.controller.dismiss_foreground_prompt()
        self._hide_foreground_prompt()

    def _reset_stats_display(self) -> None:
        self.fps_var.set("FPS:          —")
        self.frametime_var.set("Frame Time:   —")
        self.avg_var.set("Average:      —")
        self.min_var.set("Minimum:      —")
        self.hitches_var.set("Hitches:      —")

    # -- controller callback handlers (always run on the main thread here) --

    def _apply_status(self, state: str, message: str) -> None:
        label = STATUS_LABELS.get(state, state)
        self.status_var.set(f"Status:       {label}")
        if message and state == MonitorState.RECONNECTING:
            self.log_var.set(message)

    def _apply_device_info(self, device) -> None:
        if device is None:
            self.device_var.set("Device: —")
            self.android_var.set("Android: —")
            return
        self.device_var.set(f"Device: {device.model}")
        self.android_var.set(f"Android: {device.android_version}")

    def _apply_snapshot(self, snapshot: FpsSnapshot) -> None:
        if snapshot.stalled:
            self.log_var.set("Loading / scene transition detected (excluded from stats)")
        if snapshot.current_fps is None:
            return
        self.fps_var.set(f"FPS:          {snapshot.current_fps:.1f}")
        self.frametime_var.set(f"Frame Time:   {snapshot.frame_time_ms:.1f} ms")
        self.avg_var.set(f"Average:      {snapshot.average_fps:.1f}")
        self.min_var.set(f"Minimum:      {snapshot.minimum_fps:.1f}")
        self.hitches_var.set(f"Hitches:      {snapshot.hitch_count}  (samples: {snapshot.sample_count})")

    def _show_foreground_prompt(self, package: str) -> None:
        self.switch_label_var.set(
            f"Detected a different app in the foreground: {package}\n"
            f"Switch tracking to it?"
        )
        self.switch_frame.pack(fill="x", padx=10, pady=4)

    def _hide_foreground_prompt(self) -> None:
        self.switch_frame.pack_forget()

    def _apply_log(self, message: str) -> None:
        self.log_var.set(message)

    def on_close(self) -> None:
        self.controller.stop()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:
        pass
    app = FpsMonitorApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()