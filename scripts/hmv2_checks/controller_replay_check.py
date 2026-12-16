#!/usr/bin/env python3
"""Re-run the controller of recorded episodes from their recorded inputs and compare with the recording, step by step.

    MUJOCO_GL=egl .venv/bin/python -u scripts/hmv2_checks/controller_replay_check.py <level dir> [--episodes 0,1]

The scene, start state and controller memory are restored from the exact log; every step the agent is fed the reference
frames the recording says were fed (holomotion.MotionReference.frames), the recorded PICO sample and finger commands; the
policy then drives MuJoCo. Compared per step: the full physics state and the policy's ONNX input / output. Works on lean
recordings (no images needed) and on both reference feeds: a --reference-feed step recording stores its one frame per step
as fed, so it replays through the same pass-through agent.  (The same procedure as the generation campaign's baseline check,
on the current sources.)  One recording setup per process.

--counter-solid (2026-12-05): NOT a reproduction check -- the same recorded operator stream with the policy in the loop, in the
scene with the solid white counter (KITCHEN_COUNTER_SOLID=1) whatever the recording had: where the run leaves the recording,
what touched the added boxes and how deep, whether the robot stayed up.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from simple.agents.hmv2_agent import HMV2Agent              # noqa: E402
from simple.cli import teleop_hmv2 as T                              # noqa: E402
from simple.cli.replay_hmv2 import _build_env, _reset_to             # noqa: E402
from simple.teleop.hmv2.replay_feed import ReplaySubscriber as _ReplaySubscriber, pico_sample as _pico_sample  # noqa: E402
from simple.teleop.hmv2 import exact_log as XL, controller as NS     # noqa: E402
from simple.teleop.hmv2.hand_skeleton import hands_sample_from_vector  # noqa: E402
from simple.teleop.hmv2.sim_clock import ControllerClock             # noqa: E402


def load(level: Path, ep: int) -> dict:
    log = XL.load(level / "replay" / f"episode_{ep:06d}.npz")
    tab = pq.read_table(level / "data/chunk-000" / f"episode_{ep:06d}.parquet")
    n = tab.num_rows
    col = lambda k: np.stack(tab[k].to_pandas().values).reshape(n, -1)
    S = dict(ep=ep, n=n, log=log, info=log["info"], setup=log["setup"], snap=NS.unpack(log),
             frames=col("holomotion.MotionReference.frames").reshape(n, -1, 65).astype(np.float32),
             fm=col("holomotion.MotionReference.frames_meta").reshape(n, -1, 2), cnt=col("holomotion.MotionReference.frames_this_tick")[:, 0].astype(int),
             pico=col("holomotion.pico"), tt=col("holomotion.tick_time")[:, 0], obs=col("holomotion.policy_obs"), out=col("holomotion.actions_onnx"),
             dim=col("holomotion.policy_obs_dim")[:, 0].astype(int), ran=col("holomotion.policy_ran")[:, 0].astype(int),
             hands=col("holomotion.pico_hands") if "holomotion.pico_hands" in tab.column_names else None)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("level_dir", type=Path)
    ap.add_argument("--episodes", default="")
    ap.add_argument("--counter-solid", action="store_true")
    a = ap.parse_args()
    from simple.teleop.hmv2 import counter_solid as CS
    level = a.level_dir
    eps = [int(x) for x in a.episodes.split(",")] if a.episodes else sorted(int(p.stem.split("_")[1]) for p in (level / "replay").glob("episode_*.npz"))
    env = se = mod = agent = clock = None
    bad = 0
    for ep in eps:
        s = load(level, ep)
        if env is None:
            env, se, mod = _build_env(s["info"], s["setup"], check_legacy=False)
            if a.counter_solid:
                os.environ[CS.KNOB] = "1"                        # read at every scene build
            se._render_frame = lambda: {}
            hk = s["info"].get("hand_skeleton") if s["info"].get("hand_source") == "skeleton" else None
            if s["info"].get("body_policy") != "v2":
                raise SystemExit(f"{level}: not a model_10000 recording (body_policy {s['info'].get('body_policy')!r})")
            rows = int(json.loads((level / "meta/info.json").read_text())["features"]["reference_actions"]["shape"][0]) // 65
            if rows != NS.ROWS:
                raise SystemExit(f"{level}: reference window of {rows} rows; this controller keeps {NS.ROWS} (recordings since 2026-12-09)")
            agent = HMV2Agent(se.task.robot, enable_pico_stream=False, quiet=True,
                                       **(dict(hand_source="skeleton", hand_sides=tuple(hk["sides"]), hand_min_conf=hk["min_conf"], hand_smooth_hz=hk["smooth_hz"],
                                               hand_pinch_blend=hk["pinch_blend"], hand_calib=hk["calib"]) if hk else {}))
            agent.sub.close(); agent.sub = _ReplaySubscriber()
            clock = ControllerClock(s["tt"][0]); clock.install()
        _reset_to(env, se, mod, s["info"], s["setup"])
        agent.robot = se.task.robot
        agent.reset_policy(); clock.now = float(s["tt"][0])
        T._stand_on_floor(se, agent, s["info"].get("init_pose"))
        m, d = se.mujoco.mjModel, se.mujoco.mjData
        se.task._start_xy = d.qpos[:2].copy()
        log = s["log"]
        XL.set_state(m, d, CS.state_for(m, log["state0"], XL.INTEGRATION) if a.counter_solid else log["state0"], XL.INTEGRATION)
        if len(log["rest_idx"]) and log["rest_idx"][0] == 0:
            XL.set_state(m, d, CS.state_for(m, log["rest_val"][0], XL.REST) if a.counter_solid else log["rest_val"][0], XL.REST)
        mujoco.mj_forward(m, d); XL.restore_band(agent.robot, log["action_band_state"][0])
        se.mujoco.render_step = int(log["render_step0"]); agent.ctrl.restore(s["snap"])     # (a snapshot of the robot policy node, before 2026-12-11, is converted)
        if agent._v2 is not None:                              # model_10000's memory at frame 0 (holomotion_start.v2.*)
            assert agent._v2.restore(s["snap"]), f"episode {ep}: the exact log holds no model_10000 memory"
        agent.main_state = "POLICY"; agent._state_t0 = 0.; agent._quick = None; agent._dropping = False; agent._last_bits = 0
        agent._hold_real = agent._mtd_from = None
        st = None
        if "agent_json" in s["snap"]:
            st = json.loads(str(s["snap"]["agent_json"]))
            agent.main_state = st["main_state"]; agent._last_bits = int(st["last_bits"]); agent._dropping = st["dropping"]
            agent._state_t0 = float(s["tt"][0]) - float(st.get("state_age", 0))
            for attr, key in [("_left_hand", "left_hand"), ("_right_hand", "right_hand"), ("_hold_real", "hold_real"), ("_mtd_from", "mtd_from")]:
                setattr(agent, attr, None if st[key] is None else np.asarray(st[key], np.float32))
        arm_hold = None if st is None or st.get("arm_hold") is None else np.asarray(st["arm_hold"], np.float32)
        agent._arm_hold = agent._arm_pin = None
        same_model = XL.model_sha256(m) == s["info"]["model_sha256"]
        obs, priv = se._get_obs(), se._get_info()
        first_bad, pio_bad, max_diff = None, 0, 0.0
        solid = CS.geom_ids(m) if a.counter_solid else set(); hits = {}; pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis"); pz = []
        for i in range(s["n"]):
            clock.now = float(s["tt"][i]); K = min(int(s["cnt"][i]), s["frames"].shape[1])
            f = [{"latest_obs": s["frames"][i, j], "frame_index": np.array([int(s["fm"][i, j, 0])]),
                  "timestamp_ns": np.array([int(round(s["fm"][i, j, 1] * 1e9))])} for j in range(K)]
            agent.sub.set_tick(f, _pico_sample(s["pico"][i]), None if s["hands"] is None else hands_sample_from_vector(s["hands"][i]))
            action = agent.get_action(obs, instruction=se.task.instruction, privileged_info=priv)
            p = action.parameters
            hold = np.asarray(log["action_kp"][i]) > np.asarray(p["kp"]) + 1e-4       # the recorded start-hold: pinned channels only
            if arm_hold is not None and np.any(hold):
                p["target_q"] = np.asarray(p["target_q"]).copy(); p["target_q"][hold] = log["action_target_q"][i][hold]
            p["kp"] = log["action_kp"][i].copy(); p["kd"] = log["action_kd"][i].copy()
            for side in ("left", "right"):
                p[f"{side}_hand_q"] = log[f"action_{side}_hand_q"][i].copy()
            obs, _r, _t, _tr, priv = se.step(action)
            diff = float(np.max(np.abs(XL.get_state(m, d, XL.PHYSICS) - log["physics"][i])))
            max_diff = max(max_diff, diff)
            if diff and first_bad is None:
                first_bad = i
            if a.counter_solid:
                pz.append(float(d.xpos[pelvis][2])); seen = {}
                for box, _g, body_, depth in CS.contacts(m, d, solid):
                    seen[(box, body_)] = max(seen.get((box, body_), -1.0), depth)
                for k, depth in seen.items():
                    h = hits.setdefault(k, dict(frames=0, first=i, last=i, deepest_mm=-1e9, deepest_frame=i))
                    h["frames"] += 1; h["last"] = i
                    if depth * 1000 > h["deepest_mm"]:
                        h["deepest_mm"], h["deepest_frame"] = round(depth * 1000, 1), i
            if s["ran"][i]:
                po, oo = p.get("raw_policy_obs"), p.get("raw_policy_out")
                if po is None or oo is None or not np.array_equal(np.asarray(po, np.float32), s["obs"][i, :s["dim"][i]].astype(np.float32)) \
                        or not np.array_equal(np.asarray(oo, np.float32)[:29], s["out"][i].astype(np.float32)):
                    pio_bad += 1
        if a.counter_solid:
            rows = sorted(hits.items(), key=lambda kv: -kv[1]["deepest_mm"])
            print(f"[solid counter re-run] episode {ep}: {s['n']} steps with the policy in the loop; leaves the recording at step {first_bad}; pelvis height lowest {min(pz):.3f} m, at the end {pz[-1]:.3f} m "
                  f"({'STAYED UP' if min(pz) > 0.45 else 'FELL'}); {len(rows)} (box, body) pair(s) touched"
                  + "".join(f"\n[solid counter re-run]    {k[0]:26s} <- {k[1]:28s} {v['deepest_mm']:6.1f} mm deep at step {v['deepest_frame']}, {v['frames']} steps ({v['first']}-{v['last']})" for k, v in rows[:10]), flush=True)
            continue
        ok = first_bad is None and pio_bad == 0
        bad += not ok
        print(f"[controller replay] episode {ep}: {s['n']} steps, body model_10000 (HoloMotion V2), feed {s['info'].get('reference_feed') or 'stream'}, frames fed per step "
              f"{s['cnt'].mean():.2f}, model identical {same_model}: " + ("BIT-EXACT (physics state and policy input / output)" if ok else
              f"MISMATCH (first physics difference at step {first_bad}, max {max_diff:.3g}; policy I/O differs in {pio_bad} steps)"), flush=True)
    print(f"[controller replay] {len(eps) - bad}/{len(eps)} episodes reproduce", flush=True)
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
