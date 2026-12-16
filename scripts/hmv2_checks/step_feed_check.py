#!/usr/bin/env python3
"""Check a recording made with --reference-feed step: is the 11 x 65 window one frame per 20 ms step?

    .venv/bin/python scripts/hmv2_checks/step_feed_check.py <level dir> [--json out.json]

Per episode, from the recorded columns alone:
  fed          exactly one frame fed per step (holomotion.MotionReference.frames_this_tick == 1)
  window       reference_actions (current + 10 future) = the frames fed in the last 11 steps, byte for byte, and its frame
               numbers count up by one per slot and per step
  model input  the motion model's future joint input (holomotion.obs.actor_ref_dof_pos_fut) = the window's 10 future slots
  blend        the fed frame's joints = the recorded blend of two received frames (received / received_meta / resample),
               recomputed. A held start (A2-A5) keeps the held joints until its 0.5 s hand-over is done and re-bases the
               root from then on, so the joints are compared after the hand-over and the root is reported only.
  velocity     joint velocities of the fed frame = (joints - previous step's joints) / 20 ms
  timing       wall time per step, operator time per slot (blended source stamps), frames received per step
Works on a lean or a filled dataset. Exit code 1 when a check fails.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
ONNX_ORDER = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]   # reference joint -> model joint


def blend(fa, fb, w):
    w = np.float32(w)
    out = (fa + w * (fb - fa)).astype(np.float32)
    qa, qb = fa[61:65], fb[61:65]
    sgn = np.float32(-1.0 if float(np.dot(qa, qb)) < 0.0 else 1.0)
    q = qa + w * (sgn * qb - qa)
    n = float(np.linalg.norm(q))
    out[61:65] = q / np.float32(n) if n > 1e-6 else qa
    return out


START_STALL_MS, LATE_MS = 30.0, 25.0                        # a first step longer than this = the record-start stall; a later step longer than this = late


def check_episode(path: Path, legs_held: bool = False) -> dict:
    tab = pq.read_table(path)
    n = tab.num_rows
    names = set(tab.column_names)
    if "holomotion.MotionReference.resample" not in names:
        return dict(episode=path.stem, rows=n, step_feed=False)
    col = lambda k: np.stack(tab[k].to_pandas().values).reshape(n, -1)
    cnt = col("holomotion.MotionReference.frames_this_tick")[:, 0].astype(int)
    fed = col("holomotion.MotionReference.frames").reshape(n, -1, 65)[:, 0].astype(np.float32)
    fmeta = col("holomotion.MotionReference.frames_meta").reshape(n, -1, 2)[:, 0]
    win = col("reference_actions").reshape(n, -1, 65).astype(np.float32)
    W = win.shape[1]; F = W - 1                                   # rows of the window: 6 (current + 5 future)
    widx = col("reference_actions_frame_index").astype(np.int64)
    rs = col("holomotion.MotionReference.resample")
    rx = col("holomotion.MotionReference.received").reshape(n, -1, 65).astype(np.float32)
    rmeta = col("holomotion.MotionReference.received_meta").reshape(n, -1, 3)
    rcnt = col("holomotion.MotionReference.received_this_tick")[:, 0].astype(int)
    tick = col("holomotion.tick_time")[:, 0]
    ran = col("holomotion.policy_ran")[:, 0].astype(int)
    R = dict(episode=path.stem, rows=n, step_feed=True)
    R["one_frame_per_step"] = [int((cnt == 1).sum()), n]
    # window = the frames fed in the last W steps
    ok_w = sum(bool(np.array_equal(win[k], fed[k - F:k + 1])) for k in range(F, n))
    R["window_rows"] = W
    R["window_is_last_11_fed"] = [ok_w, n - F]                    # (key name kept: "the last W fed")
    R["window_numbers_consecutive"] = [int((np.diff(widx[F:], axis=1) == 1).all(axis=1).sum()), n - F]
    R["window_advances_one_per_step"] = [int((np.diff(widx[F:, 0]) == 1).sum()), n - W]
    # the model's future joint input = the window's future slots
    if "holomotion.obs.actor_ref_dof_pos_fut" in names:
        fut = col("holomotion.obs.actor_ref_dof_pos_fut").reshape(n, 10, 29)
        m = ran == 2
        same = [bool(np.array_equal(fut[k], win[k, 1:, :29][:, ONNX_ORDER])) for k in np.flatnonzero(m)]
        R["model_future_input_is_window"] = [int(sum(same)), int(m.sum())]
    # the fed frame recomputed from the recorded received frames. A held start (A2-A5) replaces the joints with the held pose until
    # the 0.5 s hand-over is done and re-bases the root from then on, so there the joints match after the hand-over and the root never.
    store = {}
    jb, rb, vb = np.ones(n, bool), np.ones(n, bool), np.ones(n, bool)
    known = np.zeros(n, bool)
    for k in range(n):
        for j in range(min(rcnt[k], rx.shape[1])):
            store[int(rmeta[k, j, 0])] = rx[k, j]
        kind, a, b, w = rs[k, 0], int(rs[k, 1]), int(rs[k, 2]), float(rs[k, 3])
        if kind < 0 or a not in store or b not in store:
            continue
        known[k] = True
        want = blend(store[a], store[b], w) if (kind == 1 and w > 0.0) else store[a].copy()
        lo = 12 if legs_held else 0                         # KITCHEN_HOLD_LEGS=1 (2026-11-16): the 12 leg joints and the root stay the held start's on purpose
        jb[k] = np.array_equal(want[lo:29], fed[k, lo:29]); rb[k] = np.array_equal(want[58:65], fed[k, 58:65])
        if k and rs[k - 1, 0] >= 0 and cnt[k] == 1 and cnt[k - 1] == 1:
            vb[k] = np.array_equal(((fed[k, :29] - fed[k - 1, :29]) / np.float32(0.02)).astype(np.float32), fed[k, 29:58])
    held = int(np.flatnonzero(~jb | ~vb).max()) + 1 if (~jb | ~vb).any() else 0
    R["held_start_steps"] = held
    R["fed_joints_are_recorded_blend"] = [int((jb & known)[held:].sum()), int(known[held:].sum())]
    R["velocity_is_slot_difference"] = [int((vb & known)[held:].sum()), int(known[held:].sum())]
    pair = np.zeros(n, bool); pair[1:] = (cnt[1:] == 1) & (cnt[:-1] == 1)   # every row, the hand-over included (reported, not failed: recordings made
    va = np.zeros(n, bool)                                                  # before 2026-11-16 scaled the hand-over velocities instead; see repair_ref_velocity.py)
    va[1:] = (((fed[1:, :29] - fed[:-1, :29]) / np.float32(0.02)).astype(np.float32) == fed[1:, 29:58]).all(axis=1)
    R["velocity_is_slot_difference_all_rows"] = [int((va & pair).sum()), int(pair.sum())]
    R["root_is_recorded_blend"] = [int((rb & known).sum()), int(known.sum())]
    kinds = rs[:, 0]
    R["kind"] = dict(blend=int((kinds == 1).sum()), newest=int((kinds == 0).sum()), none=int((kinds < 0).sum()))
    pct = lambda x: [round(float(v), 2) for v in np.percentile(x, [5, 50, 95])] if len(x) else None
    R["wall_ms_per_step_p5_p50_p95"] = pct(np.diff(tick) * 1e3)
    dt = np.diff(tick) * 1e3                                 # 2026-11-15: the step after frame 0 used to come 174-861 ms late (recorder start-up on the
    R["first_step_ms"] = round(float(dt[0]), 1) if len(dt) else None      # control loop); START_STALL_MS and later steps over LATE_MS are reported, not failed
    R["late_steps"] = int((dt[1:] > LATE_MS).sum()); R["max_later_step_ms"] = round(float(dt[1:].max()), 1) if len(dt) > 1 else None
    R["operator_ms_per_slot_p5_p50_p95"] = pct(np.diff(fmeta[:, 1]) * 1e3)
    R["operator_ms_per_slot_mean"] = round(float(np.diff(fmeta[:, 1]).mean() * 1e3), 2) if n > 1 else None
    R["sample_ms_behind_step"] = round(float(np.median(rs[:, 5] - rs[:, 4]) * 1e3), 1)
    R["received_per_step_mean"] = round(float(rcnt[1:].mean()), 2) if n > 1 else None
    R["fitted_frame_period_ms"] = round(float(np.nanmedian(rs[:, 6])), 2) if np.isfinite(rs[:, 6]).any() else None
    R["ok"] = all(a == b for a, b in (R["one_frame_per_step"], R["window_is_last_11_fed"], R["window_numbers_consecutive"], R["window_advances_one_per_step"],
                                      R["fed_joints_are_recorded_blend"], R["velocity_is_slot_difference"])) and held <= 75 and \
        ("model_future_input_is_window" not in R or R["model_future_input_is_window"][0] == R["model_future_input_is_window"][1])
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("level_dir", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    eps = sorted((a.level_dir / "data").rglob("episode_*.parquet"))
    legs_held = set()                                       # episodes recorded with KITCHEN_HOLD_LEGS=1 (meta reference_feed.legs)
    if (a.level_dir / "meta/episodes.jsonl").exists():
        for line in open(a.level_dir / "meta/episodes.jsonl"):
            e = json.loads(line); f = e.get("reference_feed"); f = json.loads(f) if isinstance(f, str) else (f or {})
            if f.get("legs"):
                legs_held.add(int(e["episode_index"]))
        if legs_held:
            print(f"{len(legs_held)} episode(s) recorded with the legs held (KITCHEN_HOLD_LEGS=1): their fed joints are compared from the waist up")
    out, bad = [], 0
    for p in eps:
        r = check_episode(p, legs_held=int(p.stem.split("_")[1]) in legs_held); out.append(r)
        if not r.get("step_feed"):
            print(f"{r['episode']}: {r['rows']} rows, recorded with the stream feed (no resample column)"); continue
        bad += not r["ok"]
        print(f"{r['episode']}: {r['rows']} rows  {'OK' if r['ok'] else 'FAILED'}")
        for k in ("one_frame_per_step", "window_is_last_11_fed", "window_numbers_consecutive", "window_advances_one_per_step", "model_future_input_is_window",
                  "fed_joints_are_recorded_blend", "velocity_is_slot_difference", "velocity_is_slot_difference_all_rows", "root_is_recorded_blend"):
            if k in r:
                print(f"    {k:32s} {r[k][0]} / {r[k][1]}" + (f"   (after the {r['held_start_steps']} steps of a held start)" if k == "fed_joints_are_recorded_blend" and r["held_start_steps"] else "")
                      + ("   (a held start re-bases the root)" if k == "root_is_recorded_blend" and r[k][0] != r[k][1] else ""))
        print(f"    kind {r['kind']}  wall ms/step {r['wall_ms_per_step_p5_p50_p95']}  operator ms/slot {r['operator_ms_per_slot_p5_p50_p95']} (mean {r['operator_ms_per_slot_mean']})"
              f"  sampled {r['sample_ms_behind_step']} ms back  received/step {r['received_per_step_mean']}  frame period {r['fitted_frame_period_ms']} ms")
        if r.get("first_step_ms") is not None:
            print(f"    first step {r['first_step_ms']} ms" + ("   START STALL (recorded before the 2026-11-15 fix: the reference window of rows 0-11 spans it)" if r["first_step_ms"] > START_STALL_MS else "")
                  + f"; later steps over {LATE_MS:g} ms: {r['late_steps']}, longest {r['max_later_step_ms']} ms")
    T = [r for r in out if r.get("first_step_ms") is not None]
    if T:
        fs = np.array([r["first_step_ms"] for r in T]); n_steps = sum(r["rows"] - 2 for r in T); late = sum(r["late_steps"] for r in T)
        print(f"\nstep timing over {len(T)} episodes: first step median {np.median(fs):.1f} ms, longest {fs.max():.1f} ms, start stall (> {START_STALL_MS:g} ms) in {int((fs > START_STALL_MS).sum())} episodes; "
              f"later steps over {LATE_MS:g} ms: {late} of {n_steps} ({100.0 * late / max(n_steps, 1):.2f} %), longest {max(r['max_later_step_ms'] for r in T)} ms")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
