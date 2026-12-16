#!/usr/bin/env python3
"""One look at a recorded teleop session: how well did the PIPELINE run (not: was the task done; that is relabel_stages.py).

    .venv/bin/python scripts/hmv2_checks/session_report.py <level dir> [--episodes 0,3-9] [--json out.json]

From the recorded columns and meta/episodes.jsonl alone (no simulation, a few seconds per episode). Per episode and over the set:

  step      wall time per 20 ms control step: mean, share over 21 / 25 ms, and whether the long steps sit on one residue of the
            viewer's period (--viewer-hz 10 = every 5th step) = the desktop viewer's redraw
  real time simulated seconds per wall second (1.00 = the loop holds 20 ms)
  feed      --reference-feed step: which clock and pace, how much of the operator's motion one slot holds (difference of the fed
            pose stamps; 20 ms is right), share of slots within 2 ms of 20, share of steps fed the raw newest frame
  body      model_10000 only: next-step link target minus measured link, pelvis frame, for the two wrists (cm)
  stages    seconds per stage of a composed / atomic episode (from the labels in the episode line), time after the last event
  posture   pelvis height (min / median), largest roll and pitch

A line under "LOOK AT" names what is outside the usual range and what to do. Exit code 0 always: this is a report, not a check.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

LATE_MS, SLOW_MS, SLOT_MS, SLOT_TOL = 25.0, 21.0, 20.0, 2.0
WARN = dict(slots_ok=90.0, newest=2.0, late=2.0, realtime=0.985, wrist_p95=12.0, roll=20.0)   # outside these = a LOOK AT line
L_WRIST, R_WRIST = 10, 13                                    # hmv2_policy.LINKS


def _eps(s, have):
    if not s:
        return have
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [e for e in out if e in have]


def episode(level: Path, row: dict) -> dict:
    e = int(row["episode_index"])
    tab = pq.read_table(glob.glob(str(level / "data" / "*" / f"episode_{e:06d}.parquet"))[0])
    n, names = tab.num_rows, set(tab.column_names)
    col = lambda k: np.stack(tab[k].to_pandas().values).reshape(n, -1)
    R = dict(episode=e, rows=n, sim_s=round(0.02 * (n - 1), 1), excluded=bool(row.get("excluded")))
    # --- the loop
    tick = col("holomotion.tick_time")[:, 0]
    dt = np.diff(tick)[1:] * 1e3                              # the step after frame 0 is the record start (its own check: step_feed_check.py)
    long_ = np.flatnonzero(dt > LATE_MS)
    R["step_ms_mean"] = round(float(dt.mean()), 2)
    R["step_over_21_pct"] = round(100 * float((dt > SLOW_MS).mean()), 1)
    R["step_over_25_pct"] = round(100 * float((dt > LATE_MS).mean()), 1)
    R["step_ms_max"] = round(float(dt.max()), 1)
    R["real_time"] = round(0.02 * len(dt) / float(tick[-1] - tick[1]), 3)
    best = (0, 0.0)
    for period in (2, 3, 5, 10):                              # long steps on one residue of the viewer's period?
        if len(long_) >= 10:
            share = float(np.bincount(long_ % period, minlength=period).max()) / len(long_)
            if share > 0.9 and period > best[0]:
                best = (period, share)
    R["long_steps_every"] = best[0] or None
    # --- the feed
    feed = json.loads(row["reference_feed"]) if isinstance(row.get("reference_feed"), str) else (row.get("reference_feed") or {})
    R["feed"] = dict(mode=feed.get("mode"), clock=feed.get("clock"), pace=feed.get("pace", "step"), delay_ms=feed.get("delay_ms"))
    if "holomotion.MotionReference.resample" in names:
        rs = col("holomotion.MotionReference.resample")
        st = col("holomotion.MotionReference.frames_meta").reshape(n, -1, 2)[:, 0, 1]
        d = np.diff(st) * 1e3
        d = d[np.isfinite(d)]
        R["slot_ms_p5_p50_p95"] = [round(float(v), 1) for v in np.percentile(d, [5, 50, 95])]
        R["slots_within_2ms_pct"] = round(100 * float((np.abs(d - SLOT_MS) <= SLOT_TOL).mean()), 1)
        R["newest_pct"] = round(100 * float((rs[:, 0] == 0).mean()), 1)
        R["no_frame_steps"] = int((rs[:, 0] < 0).sum())
        R["received_per_step"] = round(float(rs[1:, 7].mean()), 2)
    # --- the body (model_10000's own error input)
    if "holomotion.obs.actor_link_position_error" in names:
        pe = col("holomotion.obs.actor_link_position_error").reshape(n, 5, 14, 3)[:, 0]
        en = np.linalg.norm(pe, axis=2) * 100
        R["wrist_err_cm_p50_p95"] = dict(left=[round(float(v), 1) for v in np.percentile(en[:, L_WRIST], [50, 95])],
                                         right=[round(float(v), 1) for v in np.percentile(en[:, R_WRIST], [50, 95])])
    else:
        en = None
    if "states.robot.root_pose" in names:
        z = col("states.robot.root_pose")[:, 2]
        R["pelvis_z_min_med"] = [round(float(z.min()), 3), round(float(np.median(z)), 3)]
    if "states.robot.imu_rpy" in names:
        rpy = np.degrees(col("states.robot.imu_rpy"))
        R["roll_pitch_max_deg"] = [round(float(np.abs(rpy[:, 0]).max()), 1), round(float(np.abs(rpy[:, 1]).max()), 1)]
    # --- the stages
    sl = json.loads(row["slice"]) if isinstance(row.get("slice"), str) else (row.get("slice") or {})
    stages = sl.get("stages") or ([dict(id=sl.get("id"), start_frame=0, event_frame=sl.get("event_frame"), complete=sl.get("complete"))] if sl.get("id") else [])
    R["stages"] = []
    last = None
    for s in stages:
        a, b = s.get("start_frame"), s.get("event_frame")
        if a is None or b is None:
            R["stages"].append(dict(id=s.get("id"), seconds=None, complete=bool(s.get("complete"))))
            continue
        item = dict(id=s["id"], seconds=round(0.02 * (b - a + 1), 1), complete=bool(s.get("complete")))
        if en is not None:
            item["wrist_err_cm_p95"] = [round(float(np.percentile(en[a:b + 1, k], 95)), 1) for k in (L_WRIST, R_WRIST)]
        R["stages"].append(item)
        last = b
    R["complete"] = bool(sl.get("complete")) if sl else None
    R["live_label"] = (sl.get("live") or {}).get("complete") if isinstance(sl.get("live"), dict) else None
    R["tail_s"] = round(0.02 * (n - 1 - last), 1) if last is not None else None
    return R


def look_at(E: list) -> list:
    out = []
    k = [e for e in E if not e["excluded"]] or E
    f = lambda key: [e[key] for e in k if e.get(key) is not None]
    if f("slots_within_2ms_pct") and np.mean(f("slots_within_2ms_pct")) < WARN["slots_ok"]:
        clock = {e["feed"]["clock"] for e in k}; pace = {e["feed"]["pace"] for e in k}
        fix = [x for x in ("--reference-clock stamp" if clock != {"stamp"} else "", "--pace even" if pace != {"even"} else "") if x]
        out.append(f"reference slots: {np.mean(f('slots_within_2ms_pct')):.0f} % hold 20 +- 2 ms of the operator's motion (clock {'/'.join(sorted(map(str, clock)))}, "
                   f"pace {'/'.join(sorted(pace))})" + (f" -> record with {' '.join(fix)}" if fix else " -> the headset's poses arrive unevenly: check the Wi-Fi link"))
    if f("newest_pct") and max(f("newest_pct")) > WARN["newest"] and {e["feed"]["clock"] for e in k} == {"stamp"}:
        out.append(f"up to {max(f('newest_pct')):.0f} % of an episode's steps were fed the raw newest frame: poses arrive more than the delay late (Wi-Fi), or raise --reference-delay-ms")
    even_ok = {e["feed"]["pace"] for e in k} == {"even"} and np.mean(f("real_time")) >= WARN["realtime"]   # long steps made up: harmless
    if np.mean(f("step_over_25_pct")) > WARN["late"] and not even_ok:
        every = {e["long_steps_every"] for e in k if e["long_steps_every"]}
        why = f"on every {sorted(every)[0]}th step = the desktop viewer's redraw" if len(every) == 1 else "no fixed period"
        out.append(f"late steps: {np.mean(f('step_over_25_pct')):.1f} % over 25 ms ({why})"
                   + (" -> --pace even makes them up; --headless or a lower --viewer-hz removes them" if {e["feed"]["pace"] for e in k} != {"even"} else ""))
    if np.mean(f("real_time")) < WARN["realtime"]:
        out.append(f"the simulation ran at {np.mean(f('real_time')):.3f} x real time (the robot is that much slower than the operator)"
                   + (" -> --pace even" if {e["feed"]["pace"] for e in k} != {"even"} else " although the pace is even: a step's own work is over 20 ms (see the status line's work=)"))
    big = [(e["episode"], s["id"], max(s["wrist_err_cm_p95"])) for e in k for s in e["stages"] if s.get("wrist_err_cm_p95") and max(s["wrist_err_cm_p95"]) > WARN["wrist_p95"]]
    if big:
        ids = sorted({b[1] for b in big})
        out.append(f"a wrist more than {WARN['wrist_p95']:.0f} cm from where the operator's hand is (95th percentile) in {len(big)} stage(s) of "
                   f"{len({b[0] for b in big})} episode(s), all in {', '.join(ids)}: the hand is held back by a contact (pressing on the counter / the plate) or the arm is at its limit")
    lean = [e["episode"] for e in k if e.get("roll_pitch_max_deg") and max(e["roll_pitch_max_deg"]) > WARN["roll"]]
    if lean:
        out.append(f"pelvis tilted more than {WARN['roll']:.0f} deg in episode(s) {lean}")
    wrong = [e["episode"] for e in E if e.get("live_label") is not None and e.get("complete") is not None and bool(e["live_label"]) != bool(e["complete"])]
    if wrong:
        out.append(f"live label differs from the replayed label in episode(s) {wrong} (the replayed one counts)")
    nf = [e["episode"] for e in E if e.get("no_frame_steps")]
    if nf:
        out.append(f"steps without any reference frame (tracking loss) in episode(s) {nf}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("level_dir", type=Path); ap.add_argument("--episodes", default=""); ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rows = {int(r["episode_index"]): r for r in map(json.loads, open(a.level_dir / "meta" / "episodes.jsonl"))}
    E = [episode(a.level_dir, rows[e]) for e in _eps(a.episodes, sorted(rows))]
    print(f"{a.level_dir}: {len(E)} episode(s)\n")
    print(" ep  rows  sim s | step ms  >21ms  >25ms  real time | clock    pace  slot ms p5/p50/p95  20+-2  newest | wrist p95 cm L/R | stages s" )
    for e in E:
        fd, w = e["feed"], e.get("wrist_err_cm_p50_p95")
        slot = e.get("slot_ms_p5_p50_p95")
        print(f"{e['episode']:3d} {e['rows']:5d} {e['sim_s']:6.1f} | {e['step_ms_mean']:6.2f} {e['step_over_21_pct']:5.1f}% {e['step_over_25_pct']:5.1f}%   {e['real_time']:.3f}    | "
              f"{str(fd['clock']):8s} {fd['pace']:5s} " + (f"{slot[0]:5.1f}/{slot[1]:5.1f}/{slot[2]:5.1f}  {e['slots_within_2ms_pct']:5.1f}% {e['newest_pct']:5.1f}%" if slot else " " * 32)
              + " | " + (f"{w['left'][1]:5.1f} /{w['right'][1]:5.1f}" if w else "    -      ") + "    | "
              + " ".join(f"{s['id']} {s['seconds'] if s['seconds'] is not None else '-'}" + ("" if s["complete"] else "(open)") for s in e["stages"])
              + (f"  +{e['tail_s']} s after the last event" if e.get("tail_s") is not None else "") + ("   EXCLUDED" if e["excluded"] else ""))
    k = [e for e in E if not e["excluded"]] or E
    print(f"\nover {len(k)} kept episode(s):")
    m = lambda key: float(np.mean([e[key] for e in k if e.get(key) is not None])) if any(e.get(key) is not None for e in k) else float("nan")
    print(f"  step {m('step_ms_mean'):.2f} ms mean, {m('step_over_21_pct'):.1f} % over 21 ms, {m('step_over_25_pct'):.1f} % over 25 ms; real time x {m('real_time'):.3f}")
    if any(e.get("slot_ms_p5_p50_p95") for e in k):
        print(f"  reference slots within 2 ms of 20: {m('slots_within_2ms_pct'):.1f} %; steps fed the raw newest frame: {m('newest_pct'):.1f} % (worst episode {max(e['newest_pct'] for e in k if e.get('newest_pct') is not None):.1f} %)")
    ids = []
    for e in k:
        ids += [s["id"] for s in e["stages"] if s["id"] not in ids]
    for i in ids:
        sec = [s["seconds"] for e in k for s in e["stages"] if s["id"] == i and s["seconds"] is not None]
        if sec:
            print(f"  stage {i}: median {np.median(sec):.1f} s (min {min(sec):.1f}, max {max(sec):.1f}), {len(sec)} episode(s)")
    L = look_at(E)
    print("\nLOOK AT" if L else "\nnothing outside the usual range")
    for x in L:
        print("  - " + x)
    if a.json:
        a.json.write_text(json.dumps(dict(level=str(a.level_dir), episodes=E, look_at=L), indent=1))


if __name__ == "__main__":
    main()
