#!/usr/bin/env python3
"""Optional cleanup for dedicated teleop workstations.
The launcher invokes this only for --free-cpu or --free-cpu-dry-run.

    python scripts/hmv2_free_cpu.py [--dry-run] [--pct 20] [--log ~/hmv2_free_cpu.log]

1. leftovers of earlier runs: another teleop / publisher, replays and checks of this repo -> stopped
2. GNOME's file indexer (tracker-miner-fs-3, tracker-extract-3) -> stopped for this login session (it comes back at the next
   login; nothing is changed permanently)
3. any other process of this user that uses more than --pct % of one core (measured over 1.5 s), and any other GPU compute
   process -> stopped (SIGTERM, then SIGKILL after 3 s)
Never stopped: the XRoboToolkit headset service, the desktop (Xorg, gnome, ibus, pipewire), ssh, TeamViewer, editors /
browsers / terminals / coding agents (listed when busy, left running), this launcher and its parents. Processes of other
users (root) cannot be stopped: they are listed as a warning. Everything stopped is written to the log.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path

import psutil

# ours: earlier teleop runs, replays and checks (stopped whatever their load)
OURS = ("simple.cli.teleop_hmv2", "teleop/hmv2/publisher.py", "simple.cli.replay_hmv2", "scripts/hmv2_checks/",
        "hmv2_checks/smoke.sh", "hmv2_checks/batch_hold.sh")
# never stopped (substring of the process name or its command line)
KEEP_SYSTEM = ("roboticsservice", "Xorg", "Xwayland", "gnome-", "gsd-", "gdm", "ibus", "pipewire", "pulseaudio", "wireplumber",
               "dbus", "systemd", "sshd", "ssh-agent", "teamviewer", "at-spi", "xdg-", "evolution", "gvfs", "nautilus",
               "polkit", "NetworkManager", "nvidia-", "tracker3")
# the user's own interactive programs: listed when busy, never stopped
KEEP_USER = ("code", "chrome", "chromium", "firefox", "gnome-terminal", "terminator", "tmux", "screen", "bash", "zsh",
             "claude", "cursor", "vim", "nvim", "emacs")
INDEXER_UNITS = ("tracker-miner-fs-3.service", "tracker-extract-3.service", "tracker-miner-fs-control-3.service")


def _desc(p: psutil.Process) -> str:
    try:
        cmd = " ".join(p.cmdline()) or p.name()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        cmd = "?"
    return cmd[:180]


def _matches(p: psutil.Process, keys) -> bool:
    try:
        text = (p.name() + " " + " ".join(p.cmdline())).lower()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False
    return any(k.lower() in text for k in keys)


def _gpu_pids() -> set[int]:
    if not shutil.which("nvidia-smi"):
        return set()
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=10).stdout
        return {int(x) for x in out.split() if x.strip().isdigit()}
    except Exception:
        return set()


def _stop(procs: list[psutil.Process], why: dict[int, str], dry: bool, log) -> list[str]:
    done = []
    for p in procs:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  pid {p.pid}  {why[p.pid]}  {_desc(p)}"
        done.append(line)
        if not dry:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
    if not dry and procs:
        _gone, alive = psutil.wait_procs(procs, timeout=3)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
    if log and done and not dry:
        with open(os.path.expanduser(log), "a") as f:
            f.write("\n".join(done) + "\n")
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="only list what would be stopped")
    ap.add_argument("--pct", type=float, default=float(os.environ.get("FREE_CPU_PCT", 20)), help="CPU %% of one core above which a process is stopped")
    ap.add_argument("--log", default="~/hmv2_free_cpu.log")
    a = ap.parse_args()
    me = os.getuid()
    protected = {os.getpid()}
    try:
        for parent in psutil.Process().parents():                # this launcher and the shell that started it
            protected.add(parent.pid)
    except psutil.Error:
        pass
    tag = "[free-cpu]" + (" (dry run)" if a.dry_run else "")
    print(f"{tag} load average {os.getloadavg()[0]:.1f} / {os.getloadavg()[1]:.1f} (1 / 5 min) on {psutil.cpu_count()} cores", flush=True)

    # 1. leftovers of earlier runs
    procs = [p for p in psutil.process_iter() if p.pid not in protected and p.uids().real == me and _matches(p, OURS)]
    verb = "would stop" if a.dry_run else "stopped"
    for line in _stop(procs, {p.pid: "earlier teleop / replay / check" for p in procs}, a.dry_run, a.log):
        print(f"{tag} {verb} {line}", flush=True)
    handled = {p.pid for p in procs}

    # 2. the file indexer, for this login session
    if shutil.which("systemctl"):
        active = [u for u in INDEXER_UNITS if subprocess.run(["systemctl", "--user", "is-active", "--quiet", u]).returncode == 0]
        if active:
            if not a.dry_run:
                subprocess.run(["systemctl", "--user", "stop", *active], capture_output=True)
                with open(os.path.expanduser(a.log), "a") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  systemctl --user stop {' '.join(active)}\n")
            print(f"{tag} {verb} the file indexer for this login session: {', '.join(active)}", flush=True)

    # 3. busy processes, measured over 1.5 s
    plist = [p for p in psutil.process_iter() if p.pid not in protected and p.pid not in handled]
    for p in plist:
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    time.sleep(1.5)
    gpu = _gpu_pids()
    stop, why, kept, foreign = [], {}, [], []
    for p in plist:
        try:
            cpu = p.cpu_percent(None)
            mine = p.uids().real == me
        except psutil.Error:
            continue
        busy = cpu > a.pct
        on_gpu = p.pid in gpu
        if not (busy or on_gpu):
            continue
        reason = f"{cpu:.0f}% CPU" + (" + GPU compute" if on_gpu else "")
        if _matches(p, KEEP_SYSTEM):
            continue
        if not mine:
            foreign.append(f"pid {p.pid} ({p.username()}) {reason}  {_desc(p)}")
            continue
        if _matches(p, KEEP_USER):
            kept.append(f"pid {p.pid} {reason}  {_desc(p)}")
            continue
        stop.append(p); why[p.pid] = reason
    for line in _stop(stop, why, a.dry_run, a.log):
        print(f"{tag} {verb} {line}", flush=True)
    for line in kept:
        print(f"{tag} busy but kept (an interactive program of yours): {line}", flush=True)
    for line in foreign:
        print(f"{tag} WARNING busy, another user's process (cannot stop it): {line}", flush=True)
    if not (procs or stop):
        print(f"{tag} nothing else was using the machine", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
