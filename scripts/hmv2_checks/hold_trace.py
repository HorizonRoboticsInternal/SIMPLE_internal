"""How well a body controller keeps a held start: reads HOLOMOTION_BODY_TRACE files (one JSON line per 20 ms step, written by
simple.cli.teleop_hmv2 when that variable is set) and reports, per file, how far the robot moved while it was held.

    python hold_trace.py <trace.jsonl> [...]            one line per file
    python hold_trace.py --table <dir>                  files named <variant>_<slice>_<seed>.jsonl -> a variant x slice table

The hold = the steps with the quick start holding and motion tracking on, without the last 0.7 s (the hand-over to the operator).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CUT_S = 0.7


def analyse(path: Path) -> dict | None:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    hold = [r for r in rows if r["holding"] and r["mode"] == "motion"]
    if len(hold) < 60:
        return None
    t0 = hold[0]["t"]; hold = [r for r in hold if r["t"] <= hold[-1]["t"] - CUT_S]
    p0 = np.array(hold[0]["pelvis"]); l0, r0 = np.array(hold[0]["lfoot"]), np.array(hold[0]["rfoot"])
    pel = np.array([r["pelvis"] for r in hold]) - p0
    lf = np.array([r["lfoot"] for r in hold]) - l0; rf = np.array([r["rfoot"] for r in hold]) - r0
    foot_xy = np.maximum(np.linalg.norm(lf[:, :2], axis=1), np.linalg.norm(rf[:, :2], axis=1))
    out = dict(file=path.name, hold_s=round(hold[-1]["t"] - t0, 1),
               pelvis_xy_mm=float(np.linalg.norm(pel[:, :2], axis=1).max() * 1e3), pelvis_xy_end_mm=float(np.linalg.norm(pel[-1, :2]) * 1e3),
               pelvis_z_mm=float(pel[-1, 2] * 1e3), pelvis_z_max_mm=float(np.abs(pel[:, 2]).max() * 1e3),
               foot_xy_mm=float(foot_xy.max() * 1e3), foot_lift_mm=float(max(lf[:, 2].max(), rf[:, 2].max()) * 1e3),
               yaw_deg=float(max(abs(r["yaw_deg"] - hold[0]["yaw_deg"]) for r in hold)), lean_deg=float(max(r["lean_deg"] for r in hold)),
               fell=bool(min(r["pelvis"][2] for r in hold) < 0.45))
    touch = defaultdict(float)
    for r in hold:
        for k, f in (r.get("touch") or {}).items():
            touch[k] = max(touch[k], f)
    plate = hold[0].get("plate")
    if plate:
        out["plate_dz_mm"] = float(min(r["plate"]["pos"][2] for r in hold if r.get("plate")) - plate["pos"][2]) * 1e3
        out["plate_tilt_deg"] = float(max(abs(r["plate"]["tilt_deg"] - plate["tilt_deg"]) for r in hold if r.get("plate")))   # change from the start
        held = {k: v for k, v in touch.items() if "plate" in k.split("|")[1]}
        out["plate_in_hand"] = bool(any("plate" in k.split("|")[1] for k in (hold[-1].get("touch") or {})))
        touch = {k: v for k, v in touch.items() if k not in held}
    pedal = {k: v for k, v in touch.items() if k.split("|")[1] == "k_bin_pedal" and "ankle" in k.split("|")[0]}   # a foot on the pedal is the start itself (A5)
    out["on_pedal_start"] = bool(any(k.split("|")[1] == "k_bin_pedal" for k in (hold[0].get("touch") or {})))
    out["on_pedal_end"] = bool(any(k.split("|")[1] == "k_bin_pedal" for k in (hold[-1].get("touch") or {})))
    touch = {k: v for k, v in touch.items() if k not in pedal}
    out["touch"] = {k: round(v, 1) for k, v in sorted(touch.items(), key=lambda kv: -kv[1])[:4] if v > 0.5}
    return out


def line(a: dict) -> str:
    s = (f"{a['file']:28s} hold {a['hold_s']:4.1f} s  pelvis xy {a['pelvis_xy_mm']:5.0f} mm (end {a['pelvis_xy_end_mm']:4.0f}) z {a['pelvis_z_mm']:+5.0f}  "
         f"feet xy {a['foot_xy_mm']:5.0f} lift {a['foot_lift_mm']:4.0f}  yaw {a['yaw_deg']:4.1f}")
    if "plate_dz_mm" in a:
        s += f"  plate dz {a['plate_dz_mm']:+5.0f} tilt change {a['plate_tilt_deg']:4.1f}{'' if a['plate_in_hand'] else ' DROPPED'}"
    if a["on_pedal_start"]:
        s += "  foot on the pedal: " + ("kept" if a["on_pedal_end"] else "LOST")
    return s + ("  FELL" if a["fell"] else "") + (f"  touches {a['touch']}" if a["touch"] else "")


def table(folder: Path) -> None:
    groups = defaultdict(list)
    for f in sorted(folder.glob("*.jsonl")):
        parts = f.stem.rsplit("_", 2)
        if len(parts) != 3:
            continue
        a = analyse(f)
        if a is None:
            groups[(parts[0], parts[1])].append(None)
            continue
        groups[(parts[0], parts[1])].append(a)
    print(f"{'variant':12s} {'slice':5s}  n  {'pelvis xy mm':>14s}  {'pelvis z mm':>12s}  {'feet xy mm':>12s}  {'foot lift':>9s}  stepped  touched  plate lost  tilt change  pedal lost  fell")
    for (var, sl), L in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        ok = [a for a in L if a]
        if not ok:
            print(f"{var:12s} {sl:5s}  0 of {len(L)} traces had a hold"); continue
        med = lambda k: float(np.median([a[k] for a in ok])); mx = lambda k: float(max(a[k] for a in ok))      # noqa: E731
        pl = [a for a in ok if "plate_dz_mm" in a]
        print(f"{var:12s} {sl:5s} {len(ok):2d}  {med('pelvis_xy_mm'):6.0f} / {mx('pelvis_xy_mm'):5.0f}  {np.median([abs(a['pelvis_z_mm']) for a in ok]):5.0f} / {max(abs(a['pelvis_z_mm']) for a in ok):4.0f}  "
              f"{med('foot_xy_mm'):5.0f} / {mx('foot_xy_mm'):4.0f}  {mx('foot_lift_mm'):9.0f}  {sum(a['foot_xy_mm'] > 20 for a in ok):7d}  {sum(bool(a['touch']) for a in ok):7d}  "
              + (f"{sum(not a['plate_in_hand'] for a in pl):10d}  {max(a['plate_tilt_deg'] for a in pl):11.1f}" if pl else f"{'-':>10s}  {'-':>11s}")
              + (f"  {sum(a['on_pedal_start'] and not a['on_pedal_end'] for a in ok):10d}" if any(a['on_pedal_start'] for a in ok) else f"  {'-':>10s}") + f"  {sum(a['fell'] for a in ok):4d}"
              + ("" if len(ok) == len(L) else f"   ({len(L) - len(ok)} without a hold)"))
    print("columns with a / b: median / worst over the starts; stepped = a foot moved more than 20 mm; touched = anything but the floor, the held plate and a foot on the pedal; tilt change = the held plate against its start")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--table":
        table(Path(sys.argv[2]))
    else:
        for f in sys.argv[1:]:
            a = analyse(Path(f))
            print(line(a) if a else f"{Path(f).name}: no hold in this trace")
