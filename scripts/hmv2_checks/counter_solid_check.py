#!/usr/bin/env python3
"""Check the solid kitchen counter (KITCHEN_COUNTER_SOLID=1, src/simple/teleop/hmv2/counter_solid.py).

    MUJOCO_GL=egl .venv/bin/python -u scripts/hmv2_checks/counter_solid_check.py <level dir> [--episodes 0,3-9] [--out x.json]

The scene of the first chosen episode is rebuilt WITH the solid counter (whatever the recording had) and

  boxes     every added collision box against the drawn part it stands for (the white / steel meshes split into their
            parts): the largest face difference in mm.  PASS: 1 mm (a drawer front: its top is 9.5 mm lower on purpose).
  start     contacts with an added box in the recorded start state.  PASS: none.
  joints    every kitchen joint (drawers, doors, racks, bin lid, pedal) at both ends and the middle of its range: contacts
            of the kitchen's own moving parts with an added box.  PASS: none (the bin lid / end panel pair is excluded).
  episodes  every recorded state of the chosen episodes put into this scene (no stepping): what touched an added box, how
            deep and for how many frames -- what a solid counter would have stopped.  A report, not a pass / fail.

  --drive   instead of `episodes`: the chosen episodes' recorded ACTIONS are driven through the solid scene (joint targets,
            the joint PD recomputed on the new state; the body policy is not in the loop, so after a blocked motion the
            robot may well fall -- this only shows that the boxes stop the robot).  Per episode: the deepest contact with
            an added box, next to how deep the recorded motion went.

Episodes of another recording setup (state size) are skipped and named: run them on their own.  One simulation.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from simple.cli.replay_hmv2 import _build_env, _reset_to             # noqa: E402
from simple.teleop.hmv2 import counter_solid as CS                   # noqa: E402
from simple.teleop.hmv2 import exact_log as XL                       # noqa: E402

DRAWN = ("k_countertops_white_world", "k_cabinet_fronts_white_world", "k_countertops_steel_world")


def _eps(s: str, have: list[int]) -> list[int]:
    if not s:
        return have
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [e for e in out if e in have]


def _mesh_world(m, d, g):
    mid = int(m.geom_dataid[g]); va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid]); fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
    return m.mesh_vert[va:va + vn] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g], m.mesh_face[fa:fa + fn].copy()


def _box_world(m, d, g):
    C = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * m.geom_size[g]
    P = C @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    return P.min(0), P.max(0)


def boxes_vs_drawn(m, d) -> list[dict]:
    import trimesh
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    parts = []
    for name in DRAWN:
        V, F = _mesh_world(m, d, gid(name))
        parts += [(name, p.bounds[0], p.bounds[1]) for p in trimesh.Trimesh(V, F, process=False).split(only_watertight=False)]
    out = []
    for n in CS.names():
        lo, hi = _box_world(m, d, gid(n))
        if "_drawer_" in n:
            k = n.split("_drawer_")[1].split("_")[0]
            V, _ = _mesh_world(m, d, gid(f"k_cabinet_fronts_white_peninsula_drawer_{k}"))
            src, plo, phi = f"k_cabinet_fronts_white_peninsula_drawer_{k}", V.min(0), V.max(0)
        else:
            vol = lambda a: float(np.prod(np.clip(np.minimum(hi, a[2]) - np.maximum(lo, a[1]), 0, None)))
            src, plo, phi = max(parts, key=vol)
        diff = np.concatenate([lo - plo, hi - phi]) * 1000.0
        allowed = 1.0
        worst = float(np.abs(diff).max())
        if "_drawer_" in n:                                          # the top face: 9.5 mm under the drawn one, on purpose
            worst = float(np.abs(np.delete(diff, 5)).max()); allowed_top = abs(diff[5] + 9.5) < 1.0
        else:
            allowed_top = True
        out.append(dict(box=n, drawn=src, lo=lo.round(4).tolist(), hi=hi.round(4).tolist(), face_diff_mm=diff.round(2).tolist(),
                        worst_mm=round(worst, 2), ok=bool(worst <= allowed and allowed_top)))
    return out


solid_contacts = CS.contacts
_state_for = CS.state_for


def drive(sonic_env, log: dict, solid: set[int]) -> dict:
    """The recorded actions through this scene (replay_hmv2._replay_action's loop): contacts with the added boxes per frame."""
    from simple.core.action import ActionCmd
    eng = sonic_env.mujoco
    m, d, robot = eng.mjModel, eng.mjData, sonic_env.task.robot
    XL.set_state(m, d, _state_for(m, log["state0"], XL.INTEGRATION), XL.INTEGRATION); mujoco.mj_forward(m, d)
    rest_at = {int(i): _state_for(m, v, XL.REST) for i, v in zip(log["rest_idx"], log["rest_val"])}
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    call, hits, first_diff, z_min = 0, {}, None, 9.0
    for t, n_calls in enumerate(log["frame_calls"]):
        cmd = ActionCmd("holomotion", target_q=log["action_target_q"][t], kp=log["action_kp"][t], kd=log["action_kd"][t],
                        left_hand_q=log["action_left_hand_q"][t], right_hand_q=log["action_right_hand_q"][t], apply_elastic_band=False)
        for _ in range(int(n_calls)):
            if call in rest_at:
                XL.set_state(m, d, rest_at[call], XL.REST)
            robot.apply_action(cmd)
            mujoco.mj_step(m, d, nstep=int(log["nstep"][call])); call += 1
        if first_diff is None and XL.get_state(m, d, XL.PHYSICS).tobytes() != log["physics"][t].tobytes():
            first_diff = t
        if pelvis >= 0:
            z_min = min(z_min, float(d.xpos[pelvis][2]))
        seen = {}
        for box, _, body, depth in solid_contacts(m, d, solid):
            seen[(box, body)] = max(seen.get((box, body), -1.0), depth)
        for k, depth in seen.items():
            h = hits.setdefault(k, dict(frames=0, first=t, last=t, deepest_mm=-1e9, deepest_frame=t))
            h["frames"] += 1; h["last"] = t
            if depth * 1000 > h["deepest_mm"]:
                h["deepest_mm"], h["deepest_frame"] = round(depth * 1000, 1), t
    rows = sorted(([dict(box=k[0], body=k[1], **v) for k, v in hits.items()]), key=lambda r: -r["deepest_mm"])
    return dict(frames=len(log["frame_calls"]), first_frame_off_the_recording=first_diff, pelvis_z_min=round(z_min, 3), contacts=rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("level_dir"); ap.add_argument("--episodes", default=""); ap.add_argument("--out", default=""); ap.add_argument("--drive", action="store_true")
    a = ap.parse_args()
    level = Path(a.level_dir)
    have = sorted(int(p.stem.split("_")[1]) for p in (level / "replay").glob("episode_*.npz"))
    todo = _eps(a.episodes, have)
    log = XL.load(str(level / "replay" / f"episode_{todo[0]:06d}.npz"))
    env, se, mod = _build_env(log["info"], log["setup"], check_legacy=False)
    recorded = log["info"].get("env_knobs", {}).get(CS.KNOB, "0")
    os.environ[CS.KNOB] = "1"                                         # this check always looks at the solid counter
    _reset_to(env, se, mod, log["info"], log["setup"])
    m, d = se.mujoco.mjModel, se.mujoco.mjData
    CS.verify(m)
    solid = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in CS.names()}
    print(f"[solid] scene of episode {todo[0]} rebuilt with {CS.KNOB}=1 (recorded with {recorded}): {len(solid)} boxes, {m.ngeom} geoms, {m.nbody} bodies", flush=True)
    res = dict(level=str(level), boxes=[], start=[], joints=[], episodes={})

    XL.set_state(m, d, log["physics"][0], XL.PHYSICS); mujoco.mj_forward(m, d)
    res["boxes"] = boxes_vs_drawn(m, d)
    for b in res["boxes"]:
        print(f"[solid] box {b['box']:28s} vs {b['drawn']:46s} worst face difference {b['worst_mm']:5.2f} mm  {'ok' if b['ok'] else 'DIFFERS ' + str(b['face_diff_mm'])}", flush=True)
    res["start"] = solid_contacts(m, d, solid)
    print(f"[solid] start state: {len(res['start'])} contact(s) with an added box" + "".join(f"\n[solid]    {c}" for c in res["start"][:20]), flush=True)

    q0 = d.qpos.copy(); n_swept = 0
    for j in range(m.njnt):
        name = m.joint(j).name
        if not name.startswith("k_") or int(m.jnt_type[j]) not in (2, 3) or not m.jnt_limited[j]:
            continue
        adr = int(m.jnt_qposadr[j]); lo, hi = (float(v) for v in m.jnt_range[j]); n_swept += 1
        for q in (lo, (lo + hi) / 2.0, hi):
            d.qpos[:] = q0; d.qpos[adr] = q; mujoco.mj_forward(m, d)
            for c in solid_contacts(m, d, solid):
                if c[2].startswith("k_") and c not in res["start"]:
                    res["joints"].append(dict(joint=name, q=round(q, 4), box=c[0], geom=c[1], body=c[2], depth_mm=round(c[3] * 1000, 2)))
    d.qpos[:] = q0; mujoco.mj_forward(m, d)
    print(f"[solid] {n_swept} kitchen joints over their range: {len(res['joints'])} contact(s) of a moving kitchen part with an added box"
          + "".join(f"\n[solid]    {c}" for c in res["joints"][:20]), flush=True)

    size0 = len(log["physics"][0]); skipped = []
    for e in todo:
        lg = log if e == todo[0] else XL.load(str(level / "replay" / f"episode_{e:06d}.npz"))
        if len(lg["physics"][0]) != size0:
            skipped.append(e); continue
        _reset_to(env, se, mod, lg["info"], lg["setup"])
        m, d = se.mujoco.mjModel, se.mujoco.mjData
        solid = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in CS.names()}
        if a.drive:
            R = drive(se, lg, solid); res["episodes"][e] = R
            print(f"[solid] ep {e:3d} DRIVEN through the solid scene, {R['frames']} fr: leaves the recording at frame {R['first_frame_off_the_recording']}, lowest pelvis {R['pelvis_z_min']} m, "
                  f"{len(R['contacts'])} (box, body) pair(s) touched" + "".join(f"\n[solid]    {r['box']:26s} <- {r['body']:28s} {r['deepest_mm']:6.1f} mm deep at frame {r['deepest_frame']}, {r['frames']} frames ({r['first']}-{r['last']})" for r in R["contacts"][:8]), flush=True)
            continue
        hits: dict = {}
        for t in range(len(lg["physics"])):
            XL.set_state(m, d, lg["physics"][t], XL.PHYSICS); mujoco.mj_forward(m, d)
            seen = {}
            for box, _, body, depth in solid_contacts(m, d, solid):
                seen[(box, body)] = max(seen.get((box, body), -1.0), depth)
            for k, depth in seen.items():
                h = hits.setdefault(k, dict(frames=0, first=t, last=t, deepest_mm=-1e9, deepest_frame=t))
                h["frames"] += 1; h["last"] = t
                if depth * 1000 > h["deepest_mm"]:
                    h["deepest_mm"], h["deepest_frame"] = round(depth * 1000, 1), t
        rows = sorted(([dict(box=k[0], body=k[1], **v) for k, v in hits.items()]), key=lambda r: -r["deepest_mm"])
        res["episodes"][e] = rows
        deep = [r for r in rows if r["deepest_mm"] >= 5.0]
        print(f"[solid] ep {e:3d} {len(lg['physics']):5d} fr: {len(rows)} (box, body) pair(s) touched, {len(deep)} deeper than 5 mm"
              + "".join(f"\n[solid]    {r['box']:26s} <- {r['body']:28s} {r['deepest_mm']:6.1f} mm deep at frame {r['deepest_frame']}, {r['frames']} frames ({r['first']}-{r['last']})" for r in rows[:8]), flush=True)
    if skipped:
        print(f"[solid] another recording setup, not done here: --episodes {','.join(map(str, skipped))}", flush=True)
    ok = all(b["ok"] for b in res["boxes"]) and not res["start"] and not res["joints"]
    print(f"[solid] boxes / start / joints: {'PASS' if ok else 'FAIL'}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    sys.stdout.flush(); os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
