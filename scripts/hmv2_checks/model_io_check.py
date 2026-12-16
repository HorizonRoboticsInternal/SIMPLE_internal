#!/usr/bin/env python3
"""model_10000's recorded inputs give its recorded outputs: an open-loop check on a recording, no simulator.

    .venv/bin/python scripts/hmv2_checks/model_io_check.py <level dir> [--episodes 0,1]

Per episode, from the dataset alone (data/chunk-000/episode_*.parquet + replay/episode_*.npz for the memory at frame 0):

  1. names     the 14 columns holomotion.obs.<term>, in order, are holomotion.policy_obs (1448) bit for bit
  2. model     the ONNX file run on the three recorded inputs of every step -- obs = holomotion.policy_obs, step_idx =
               holomotion_v2.step_idx, past_key_values = its own previous output, starting from holomotion_start.v2.kv --
               returns holomotion.actions_onnx bit for bit
  3. chain     obs' actor_last_action of step k+1 is the output of step k, and the step counter runs on without a gap
  4. targets   output x action_scale + default pose = holomotion.action on the joints nothing else holds (reported, the
               pinned / blended joints of a held start differ by design)

The closed-loop check (the controller re-run on the replayed physics) is ../controller_replay_check.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from simple.teleop.hmv2 import v2_body as VB                         # noqa: E402
from simple.teleop.hmv2.hmv2_policy import KV_SHAPE                  # noqa: E402


def check(level: Path, ep: int, sess, meta: dict) -> dict:
    tab = pq.read_table(level / "data/chunk-000" / f"episode_{ep:06d}.parquet")
    n = tab.num_rows
    col = lambda k: np.stack(tab[k].to_pandas().values).reshape(n, -1)             # noqa: E731
    obs, ran = col("holomotion.policy_obs").astype(np.float32), col("holomotion.policy_ran")[:, 0].astype(int)
    out, step = col("holomotion.actions_onnx").astype(np.float32), col("holomotion_v2.step_idx")[:, 0].astype(int)
    res = dict(episode=ep, frames=n, model_steps=int((ran == 2).sum()))
    if obs.shape[1] != VB.OBS_DIM:
        return dict(res, error=f"holomotion.policy_obs is {obs.shape[1]} wide, not {VB.OBS_DIM}: not a model_10000 recording")
    # 1. the named terms
    names = [f"holomotion.obs.{t[0]}" for t in VB.OBS_TERMS]
    missing = [k for k in names if k not in tab.column_names]
    if missing:
        res["names"] = f"MISSING {len(missing)} of {len(names)} term columns (recorded before 2026-12-05?)"
    else:
        cat = np.concatenate([col(k) for k in names], axis=1).astype(np.float32)
        m2 = ran == 2
        res["names"] = "identical" if np.array_equal(cat[m2], obs[m2]) and not cat[~m2].any() else "DIFFERENT"
    # 2. the model on its recorded inputs
    z = np.load(level / "replay" / f"episode_{ep:06d}.npz", allow_pickle=True)
    kv = np.asarray(z["holomotion_start.v2.kv"], np.float32).reshape(KV_SHAPE).copy()
    last = np.asarray(z["holomotion_start.v2.last_action"], np.float32).reshape(29)
    start_idx, was_on = int(z["holomotion_start.v2.step_idx"][0]), bool(int(z["holomotion_start.v2.active"][0]))
    res["start"] = f"memory at frame 0: {'running, step counter ' + str(start_idx) if was_on else 'cold (cleared on the first step)'}"
    bad_out = bad_last = bad_step = 0; worst = 0.0; prev_step = None; first_bad = None
    for k in range(n):
        if ran[k] != 2:
            prev_step = None                                                 # the model paused: its memory is cleared at the next step
            continue
        fresh = (prev_step is None and not (k == 0 and was_on)) or step[k] == 0
        if fresh:
            kv[:] = 0
            if step[k] != 0:
                bad_step += 1
        elif step[k] != (start_idx if prev_step is None else prev_step + 1):
            bad_step += 1
        if not fresh or step[k] == 0 and prev_step is not None:              # the previous output is an input of this step
            if not np.array_equal(obs[k, 64:93], last):
                bad_last += 1
        y, kv = sess.run(["actions", "present_key_values"], {"obs": obs[k][None], "past_key_values": kv, "step_idx": np.array([step[k]], np.int64)})
        y = y.reshape(29).astype(np.float32)
        if not np.array_equal(y, out[k]):
            bad_out += 1; worst = max(worst, float(np.abs(y - out[k]).max())); first_bad = k if first_bad is None else first_bad
        last, prev_step = out[k].copy(), int(step[k])
    res.update(model="BIT-EXACT" if bad_out == 0 else f"{bad_out} steps differ (first {first_bad}, worst {worst:.3g})",
               chain="consistent" if (bad_last == 0 and bad_step == 0) else f"{bad_last} last-action / {bad_step} step-counter breaks")
    # 4. the published targets
    tgt = out * meta["scale"][None] + meta["default"][None]
    act = col("holomotion.action").astype(np.float32)[:, meta["to_model"]]
    same = np.all(tgt == act, axis=0) if (ran == 2).all() else np.all(tgt[ran == 2] == act[ran == 2], axis=0)
    res["targets"] = f"{int(same.sum())}/29 joints identical on every step" + ("" if same.all() else f" (held or blended at a start: {', '.join(np.array(meta['joints'])[~same][:8])}{'...' if (~same).sum() > 8 else ''})")
    res["ok"] = bool(bad_out == 0 and bad_last == 0 and bad_step == 0 and res["names"] == "identical")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("level"); ap.add_argument("--episodes", default="")
    a = ap.parse_args()
    level = Path(a.level)
    eps = sorted(int(p.stem.split("_")[1]) for p in (level / "data/chunk-000").glob("episode_*.parquet"))
    if a.episodes:
        eps = [int(x) for x in a.episodes.split(",")]
    spec = json.loads((level / "meta/holomotion_v2.json").read_text()) if (level / "meta/holomotion_v2.json").exists() else {}
    import onnxruntime as ort
    onnx = VB.MODEL_DIR / f"{VB.MODEL_NAME}.onnx"
    sha = VB.file_sha256(onnx)
    if sha != VB.MODEL_SHA256 or (spec.get("sha256") and spec["sha256"] != sha):
        raise SystemExit(f"{onnx} (sha256 {sha[:16]}) is not the model this dataset was recorded with ({(spec.get('sha256') or VB.MODEL_SHA256)[:16]})")
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
    mm = sess.get_modelmeta().custom_metadata_map
    f = lambda k: np.array([float(v) for v in mm[k].split(",")], dtype=np.float32)   # noqa: E731
    joints = [s.strip() for s in mm["joint_names"].split(",")]
    real = json.loads((level / "meta/info.json").read_text())["features"]["holomotion.action"]["names"]
    meta = dict(scale=f("action_scale"), default=f("default_joint_pos"), joints=joints, to_model=np.array([real.index(j) for j in joints]))
    print(f"[model i/o] {VB.MODEL_NAME} sha256 {sha[:16]}..., {len(eps)} episode(s) in {level}")
    ok = 0
    for ep in eps:
        r = check(level, ep, sess, meta)
        if "error" in r:
            print(f"[model i/o] episode {ep}: {r['error']}"); continue
        ok += r["ok"]
        print(f"[model i/o] episode {ep}: {r['frames']} frames, {r['model_steps']} model steps; {r['start']}; recorded inputs -> recorded outputs: {r['model']}; "
              f"term columns {r['names']}; chain {r['chain']}; targets {r['targets']}")
    print(f"[model i/o] {ok}/{len(eps)} episodes reproduce")
    sys.exit(0 if ok == len(eps) else 1)


if __name__ == "__main__":
    main()
