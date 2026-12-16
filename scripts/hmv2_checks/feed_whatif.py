#!/usr/bin/env python3
"""What would the reference feed of a RECORDED session have looked like with other settings?  (2026-12-09)

    .venv/bin/python scripts/hmv2_checks/feed_whatif.py <level dir> [--json out.json]

A recording made with --reference-feed step keeps every headset frame it received (65 values, frame number, pose stamp,
arrival time) and the time of every step.  This feeds those same frames to the step resampler again, offline, with

    clock    arrival (holodeploy's rule: frame number against arrival time) | stamp (the poses' own time stamps)
    steps    real  = the step times as recorded (late steps included)
             even  = a fixed 20 ms schedule from the first step (what the loop's --pace even samples at)
    delay    30 / 40 ms

and measures, per setting, over all episodes:

    motion per slot   difference of the fed pose stamps = how much of the operator's motion one 20 ms slot holds
    20 +- 2           share of slots within 2 ms of 20
    newest            share of steps fed the raw newest frame (the later frame of the pair had not arrived)
    roughness         RMS of the second difference of the fed arm joints (rad per step^2, 14 arm joints): the jitter the uneven
                      slots add to the reference; "as recorded" = 1.00

The first line re-feeds with the recorded settings and must reproduce the recording's own numbers (printed next to it).
No simulation; about 10 s per episode.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from simple.teleop.hmv2 import ref_resample as RR                    # noqa: E402

ARMS = slice(15, 29)                                         # the 14 arm joints of a reference frame
SKIP = 60                                                    # steps left out at the start: the offline clock starts empty (16 frames)


class Offline(RR.StepResampler):
    def _arrivals(self, frames, now):
        return [float(f["arr"]) for f in frames]


def load(path: str):
    t = pq.read_table(path, columns=["holomotion.MotionReference.received", "holomotion.MotionReference.received_meta", "holomotion.MotionReference.received_this_tick",
                                     "holomotion.MotionReference.resample", "holomotion.MotionReference.frames", "holomotion.MotionReference.frames_meta"])
    n = t.num_rows
    c = lambda k: np.stack(t[k].to_pandas().values).reshape(n, -1)
    rx = c("holomotion.MotionReference.received").reshape(n, -1, 65).astype(np.float32)
    rm = c("holomotion.MotionReference.received_meta").reshape(n, -1, 3)
    rc = c("holomotion.MotionReference.received_this_tick")[:, 0].astype(int)
    rs = c("holomotion.MotionReference.resample")
    fed = c("holomotion.MotionReference.frames").reshape(n, -1, 65)[:, 0]
    fm = c("holomotion.MotionReference.frames_meta").reshape(n, -1, 2)[:, 0]
    frames = [(rm[k, j], rx[k, j]) for k in range(n) for j in range(min(rc[k], rm.shape[1]))]
    return frames, rs[:, 5], rs[:, 0], fm[:, 1], fed


def refeed(frames, times, clock: str, delay: float):
    r = Offline(delay_ms=delay, clock=clock)
    i, stamps, kinds, joints = 0, [], [], []
    for now in times:
        batch = []
        while i < len(frames) and frames[i][0][2] <= now + 1e-9:
            m, obs = frames[i]
            batch.append(dict(latest_obs=obs, frame_index=np.array([int(m[0])]), timestamp_ns=np.array([int(round(m[1] * 1e9))]), arr=m[2])); i += 1
        fed, info = r.step(batch, float(now))
        kinds.append(info["kind"])
        stamps.append(fed[0]["timestamp_ns"][0] * 1e-9 if fed else np.nan)
        joints.append(fed[0]["latest_obs"][:29] if fed else np.full(29, np.nan, np.float32))
    return np.array(stamps), np.array(kinds), np.array(joints)


def measure(stamps, kinds, joints) -> dict:
    d = np.diff(stamps[SKIP:]) * 1e3
    d = d[np.isfinite(d)]
    j = joints[SKIP:, ARMS]
    dd = np.diff(j, n=2, axis=0)
    dd = dd[np.isfinite(dd).all(axis=1)]
    return dict(d=d, newest=100 * float((kinds[SKIP:] == 0).mean()), rough=float(np.sqrt((dd ** 2).mean())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("level_dir", type=Path); ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    V = [("as recorded", None), ("arrival clock, 30 ms, real steps (= recorded settings, re-fed)", ("arrival", 30.0, "real")),
         ("stamp clock,   30 ms, real steps", ("stamp", 30.0, "real")), ("arrival clock, 30 ms, even steps", ("arrival", 30.0, "even")),
         ("stamp clock,   30 ms, even steps   <- --reference-clock stamp --pace even", ("stamp", 30.0, "even")),
         ("stamp clock,   40 ms, even steps", ("stamp", 40.0, "even"))]
    acc = {v[0]: [] for v in V}
    files = sorted(glob.glob(str(a.level_dir / "data" / "*" / "episode_*.parquet")))
    for f in files:
        frames, times, kinds, fedstamp, fed = load(f)
        for name, cfg in V:
            if cfg is None:
                acc[name].append(measure(fedstamp, kinds, fed[:, :29]))
            else:
                ts = times if cfg[2] == "real" else times[0] + RR.STEP_S * np.arange(len(times))
                acc[name].append(measure(*refeed(frames, ts, cfg[0], cfg[1])))
    base = float(np.mean([x["rough"] for x in acc["as recorded"]]))
    print(f"{a.level_dir}: {len(files)} episode(s)\n")
    print(f"{'setting':72s} motion per slot ms p5 / p50 / p95   20 +- 2   newest (worst ep.)   roughness")
    out = {}
    for name, _ in V:
        A = acc[name]
        d = np.concatenate([x["d"] for x in A])
        row = dict(slot_ms_p5_p50_p95=[round(float(v), 1) for v in np.percentile(d, [5, 50, 95])], within_2ms_pct=round(100 * float((np.abs(d - 20.0) <= 2.0).mean()), 1),
                   newest_pct=round(float(np.mean([x["newest"] for x in A])), 1), newest_worst_pct=round(max(x["newest"] for x in A), 1),
                   roughness=round(float(np.mean([x["rough"] for x in A])) / base, 2))
        out[name] = row
        p = row["slot_ms_p5_p50_p95"]
        print(f"{name:72s} {p[0]:5.1f} / {p[1]:5.1f} / {p[2]:5.1f}             {row['within_2ms_pct']:5.1f} %   {row['newest_pct']:4.1f} % ({row['newest_worst_pct']:4.1f} %)      {row['roughness']:.2f}")
    if a.json:
        a.json.write_text(json.dumps(dict(level=str(a.level_dir), episodes=len(files), settings=out), indent=1))


if __name__ == "__main__":
    main()
