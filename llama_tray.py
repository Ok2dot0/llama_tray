#!/usr/bin/env python3
import sys
import os
import subprocess
import signal
import json
from datetime import datetime
from PyQt6.QtWidgets import QApplication, QSystemTrayIcon, QMenu
from PyQt6.QtGui import QIcon, QAction
from PyQt6.QtCore import QTimer

# Load configuration from file
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

def load_config():
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)

CONFIG = load_config()
LLAMA_DIR = os.path.expanduser(CONFIG.get("llama_dir", "~/tools/llama.cpp"))
MODELS = CONFIG.get("models", [])
LOG_DIR = os.path.join(LLAMA_DIR, "logs")
TRAY_LOG_PATH = os.path.join(LOG_DIR, "tray.log")


class LlamaTrayApp:
    def __init__(self):
        self.processes = {}
        self.log_files = {}
        self.is_running = False
        os.makedirs(LOG_DIR, exist_ok=True)

        # Split models into coldswap "groups" (mutually exclusive, e.g. main
        # chat model) and standalone models that always run together
        # (auxiliary, embedding).
        self.groups = {}
        self.standalone = []
        for m in MODELS:
            g = m.get("group")
            if g:
                self.groups.setdefault(g, []).append(m)
            else:
                self.standalone.append(m)

        # Track which member of each group is currently selected. Defaults
        # to whichever entry has "default": true, else the first one listed.
        self.active_in_group = {}
        for g, members in self.groups.items():
            default_member = next((m for m in members if m.get("default")), members[0])
            self.active_in_group[g] = default_member["name"]

        # Standalone models (auxiliary, embedding) can be individually
        # switched off. Defaults to config's "enabled" field, or true.
        self.standalone_enabled = {m["name"]: m.get("enabled", True) for m in self.standalone}

        self.app = QApplication(sys.argv)
        self.app.setQuitOnLastWindowClosed(False)

        # System Tray Icon Setup
        self.tray = QSystemTrayIcon()
        self.update_icon()

        # Build Context Menu
        self.menu = QMenu()

        self.status_action = QAction("Status: Disabled (Gaming Mode)")
        self.status_action.setEnabled(False)
        self.menu.addAction(self.status_action)

        self.menu.addSeparator()

        self.toggle_action = QAction("Enable AI (Allow Loading)")
        self.toggle_action.triggered.connect(self.toggle_servers)
        self.menu.addAction(self.toggle_action)

        # One submenu per coldswap group, with a checkable action per member
        self.group_actions = {}
        for g, members in self.groups.items():
            label = "Main Model" if g == "main" else f"{g.title()} Model"
            submenu = self.menu.addMenu(label)
            actions = {}
            for m in members:
                act = QAction(m["name"])
                act.setCheckable(True)
                act.setChecked(m["name"] == self.active_in_group[g])
                act.triggered.connect(
                    lambda checked, grp=g, name=m["name"]: self.swap_group_model(grp, name)
                )
                submenu.addAction(act)
                actions[m["name"]] = act
            self.group_actions[g] = actions

        if self.standalone:
            self.menu.addSeparator()
            self.standalone_actions = {}
            for m in self.standalone:
                act = QAction(f"{m['name']} server")
                act.setCheckable(True)
                act.setChecked(self.standalone_enabled[m["name"]])
                act.triggered.connect(lambda checked, name=m["name"]: self.toggle_standalone(name))
                self.menu.addAction(act)
                self.standalone_actions[m["name"]] = act

        self.menu.addSeparator()

        self.quit_action = QAction("Quit")
        self.quit_action.triggered.connect(self.quit)
        self.menu.addAction(self.quit_action)

        self.tray.setContextMenu(self.menu)
        self.tray.show()

        # Watchdog: llama-server can hard-crash (e.g. CUDA OOM) without the
        # tray noticing, leaving the icon showing "Running" while nothing is
        # actually listening. Poll every 30s and surface it instead.
        self.watchdog = QTimer()
        self.watchdog.timeout.connect(self._check_for_crashes)
        self.watchdog.start(30000)

    def update_icon(self):
        if self.is_running:
            self.tray.setIcon(QIcon.fromTheme("state-ok", QIcon.fromTheme("media-playback-start")))
        else:
            self.tray.setIcon(QIcon.fromTheme("state-pause", QIcon.fromTheme("media-playback-pause")))

    def toggle_servers(self):
        if self.is_running:
            self.stop_servers()
        else:
            self.start_servers()

    def _models_to_run(self):
        """Enabled standalone models plus the active member of each coldswap group."""
        to_run = [m for m in self.standalone if self.standalone_enabled.get(m["name"], True)]
        for g, members in self.groups.items():
            active_name = self.active_in_group[g]
            match = next((m for m in members if m["name"] == active_name), None)
            if match:
                to_run.append(match)
        return to_run

    def _log_event(self, message):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with open(TRAY_LOG_PATH, "a") as f:
                f.write(f"[{ts}] {message}\n")
        except OSError:
            pass

    def _launch_model(self, model):
        name = model.get("name", "unknown")
        cmd = model.get("cmd", [])
        if not cmd:
            return
        # Log to a file per model instead of discarding output, so download
        # progress, load errors, and OOMs are actually visible (tail -f
        # ~/tools/llama.cpp/logs/<name>.log).
        log_path = os.path.join(LOG_DIR, f"{name}.log")
        log_file = open(log_path, "ab", buffering=0)
        proc = subprocess.Popen(
            cmd, cwd=LLAMA_DIR, stdout=log_file,
            stderr=subprocess.STDOUT, preexec_fn=os.setsid
        )
        self.processes[name] = proc
        self.log_files[name] = log_file

    def _stop_model(self, name):
        proc = self.processes.pop(name, None)
        if proc:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
        log_file = self.log_files.pop(name, None)
        if log_file:
            log_file.close()

    def start_servers(self):
        try:
            models = self._models_to_run()
            for model in models:
                self._launch_model(model)

            self.is_running = True
            self.status_action.setText("Status: Running (On-Demand)")
            self.toggle_action.setText("Disable AI (Gaming Mode)")
            self.update_icon()
            self._log_event(f"started: {', '.join(m['name'] for m in models)}")
        except Exception as e:
            self.status_action.setText(f"Error starting: {str(e)}")
            self._log_event(f"start failed: {e}")

    def stop_servers(self):
        for name in list(self.processes.keys()):
            self._stop_model(name)

        self.processes.clear()
        self.is_running = False
        self.status_action.setText("Status: Disabled (Gaming Mode)")
        self.toggle_action.setText("Enable AI (Allow Loading)")
        self.update_icon()
        self._log_event("stopped all")

    def _check_for_crashes(self):
        """Detect processes that died on their own (e.g. CUDA OOM, port bind
        failure) and clean up ONLY those — never the healthy siblings. A
        previous version called stop_servers() here, which meant one small
        helper model (e.g. auxiliary losing a port race) would take down a
        perfectly healthy qwen_main mid-response. That was the bug, not the
        model itself."""
        if not self.is_running:
            return
        dead = [name for name, proc in self.processes.items() if proc.poll() is not None]
        if not dead:
            return
        for name in dead:
            proc = self.processes.pop(name, None)
            code = proc.returncode if proc else None
            log_file = self.log_files.pop(name, None)
            if log_file:
                log_file.close()
            self._log_event(f"CRASH detected: {name} (exit code {code}) \u2014 see logs/{name}.log")

        if self.processes:
            # Something is still alive — don't touch it, just report.
            self.status_action.setText(
                f"Status: Running \u2014 {', '.join(dead)} crashed, see logs"
            )
        else:
            self.is_running = False
            self.status_action.setText(
                f"Status: CRASHED ({', '.join(dead)}) \u2014 check logs, then Enable AI"
            )
            self.toggle_action.setText("Enable AI (Allow Loading)")
            self.update_icon()

    def toggle_standalone(self, name):
        """Turn a standalone server (auxiliary, embedding) on or off. If AI
        is currently running, takes effect immediately; otherwise applies
        on the next Enable AI."""
        self.standalone_enabled[name] = not self.standalone_enabled[name]
        enabled = self.standalone_enabled[name]
        self.standalone_actions[name].setChecked(enabled)
        self._log_event(f"{name} {'enabled' if enabled else 'disabled'} by user")

        if not self.is_running:
            return
        if enabled:
            match = next((m for m in self.standalone if m["name"] == name), None)
            if match:
                self._launch_model(match)
        else:
            self._stop_model(name)

    def swap_group_model(self, group, name):
        """Cold-swap the active model within a group (e.g. qwen_main <-> gemma_secondary)."""
        for model_name, act in self.group_actions[group].items():
            act.setChecked(model_name == name)

        old_name = self.active_in_group[group]
        if old_name == name:
            return
        self.active_in_group[group] = name
        self._log_event(f"swapped {group}: {old_name} -> {name}")

        if self.is_running:
            self._stop_model(old_name)
            match = next((m for m in self.groups[group] if m["name"] == name), None)
            if match:
                self._launch_model(match)
            self.status_action.setText(f"Status: Running (On-Demand) \u2014 swapped {group} \u2192 {name}")

    def quit(self):
        self.stop_servers()
        self.app.quit()

    def run(self):
        sys.exit(self.app.exec())


if __name__ == "__main__":
    app = LlamaTrayApp()
    app.run()