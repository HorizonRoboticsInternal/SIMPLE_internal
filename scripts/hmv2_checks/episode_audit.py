#!/usr/bin/env python3
"""What happened in recorded kitchen episodes, frame by frame, from their exact logs (no stepping: every recorded physics
state is put back and only the geometry / contacts are worked out).

    MUJOCO_GL=egl .venv/bin/python -u scripts/hmv2_checks/episode_audit.py <level dir> --out <dir> [--episodes 0,3,5-9]

Writes <out>/episode_XXXXXX.npz, one row per frame:

    pelvis (3), pelvis_yaw, pelvis_speed, lid, pedal
    plate_pos (2,3), plate_tilt_deg (2), plate_con (2) = who touches the plate, bits:
        1 worktop   2 other fixed kitchen   4 left hand   8 right hand   16 other robot part   32 the other plate   64 a ball   128 bin
    gate_* : the atomic end rules as they are today (at_counter, lifted3, lifted10, at_bin, lid_ge), per frame, unlatched
    over_bin (2), tip_dist (2,2) = nearest fingertip of the [left, right] hand to each plate centre
    sink   : (frames, 5 groups, boxes) how deep the DRAWN shapes are inside the drawn white counter, in m. Groups: target plate,
             other plate, left hand, right hand, rest of the robot. Boxes = DRAWN (the parts of the white peninsula as they are
             drawn, measured from the meshes 2026-12-05); a point counts only where no collision box is (COLLIDE)
    robot_world: contacts robot <-> fixed kitchen, counted per (robot body, kitchen geom) over the episode (JSON)

One simulation (the scene is rebuilt per episode in the same process).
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
from simple.teleop.hmv2 import exact_log as XL                       # noqa: E402
from simple.teleop.hmv2.slices import SLICES, SliceCut               # noqa: E402

PLATES = ("plate_a", "plate_b")
# the white peninsula as it is DRAWN (parts of k_countertops_white_world / k_cabinet_fronts_white_*, measured 2026-12-05):
# name -> (lo xyz, hi xyz)
DRAWN = {
    "worktop":       ((0.475, -1.430, 0.840), (1.175, 0.640, 0.872)),
    "back_wall":     ((1.110, -2.080, 0.000), (1.220, 0.670, 1.090)),
    "bar_ledge":     ((1.085, -2.105, 1.085), (1.505, 0.695, 1.125)),
    "drawer_fronts": ((0.527, -1.412, 0.723), (0.563, 0.607, 0.848)),
    "lower_fronts":  ((0.535, -1.412, 0.089), (0.565, 0.607, 0.711)),
    "end_panel":     ((0.556, 0.616, 0.068), (1.066, 0.641, 0.848)),
    "corner_top":    ((0.475, -2.065, 0.840), (1.175, -1.425, 0.872)),
}
# ... and what collides there today (the kit's boxes): a drawn point inside one of these is an ordinary contact, not an overlap
COLLIDE = [((0.475, -1.430, 0.840), (1.175, 0.640, 0.872)),                    # k_peninsula_worktop
           ((1.100, -1.435, 0.025), (1.150, 0.625, 0.885)),                    # k_peninsula_back
           ((0.561, -1.412, 0.045), (0.589, 0.607, 0.695)),                    # lower fronts
           ((0.563, -1.412, 0.729), (0.581, 0.607, 0.839)),                    # drawer front backings
           ((0.575, 0.603, 0.020), (1.055, 0.617, 0.840))]                     # end partition
BOXES = list(DRAWN)


def _eps(s: str | None, n: int) -> list[int]:
    if not s:
        return list(range(n))
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _hull_points(m, g: int, cap: int = 500) -> np.ndarray:
    """A mesh geom's vertices in its own frame, thinned to its convex hull's (enough for 'is any part inside a box')."""
    mid = int(m.geom_dataid[g]); va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
    V = np.asarray(m.mesh_vert[va:va + vn], dtype=float)
    V = V @ _quat_mat(m.mesh_quat[mid]).T * 1.0 if False else V
    try:
        from scipy.spatial import ConvexHull
        V = V[ConvexHull(V).vertices]
    except Exception:
        pass
    if len(V) > cap:
        V = V[np.random.RandomState(0).choice(len(V), cap, replace=False)]
    return V


def _quat_mat(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float)); return R.reshape(3, 3)


def _all_points(m, g: int, cap: int = 3000) -> np.ndarray:
    mid = int(m.geom_dataid[g]); va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
    V = np.asarray(m.mesh_vert[va:va + vn], dtype=float)
    if len(V) > cap:
        V = V[np.random.RandomState(0).choice(len(V), cap, replace=False)]
    return V


def _depths(P: np.ndarray) -> np.ndarray:
    """Per DRAWN box: the deepest point of P inside it (distance to the box's nearest face), points inside a collision box left out."""
    out = np.zeros(len(BOXES))
    if not len(P):
        return out
    free = np.ones(len(P), bool)
    for lo, hi in COLLIDE:
        free &= ~np.all((P > np.asarray(lo) - 0.002) & (P < np.asarray(hi) + 0.002), axis=1)
    Q = P[free]
    if not len(Q):
        return out
    for k, name in enumerate(BOXES):
        lo, hi = (np.asarray(v) for v in DRAWN[name])
        ins = np.all((Q > lo) & (Q < hi), axis=1)
        if ins.any():
            out[k] = float(np.minimum(Q[ins] - lo, hi - Q[ins]).min(axis=1).max())
    return out


def audit(sonic_env, log: dict) -> dict:
    m, d = sonic_env.mujoco.mjModel, sonic_env.mujoco.mjData
    name = lambda t, i: mujoco.mj_id2name(m, t, i) or ""
    cut = SliceCut("A1-A5"); cut.bind(m)
    bp = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "k_" + p) for p in PLATES]
    gbody = np.asarray(m.geom_bodyid); root = np.asarray(m.body_rootid)
    bname = [name(mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
    gname = [name(mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)]
    b_pelvis = cut.b_pelvis; robot_root = int(root[b_pelvis])
    is_robot = root[gbody] == robot_root
    side = cut.hand_side                                                       # 0 none, 1 left, 2 right (per geom)
    cat = np.zeros(m.ngeom, dtype=np.int32)                                    # what touching this geom means for a plate
    for g in range(m.ngeom):
        b = int(gbody[g]); bn = bname[b]
        if side[g] == 1: cat[g] = 4
        elif side[g] == 2: cat[g] = 8
        elif is_robot[g]: cat[g] = 16
        elif bn in ("k_plate_a", "k_plate_b"): cat[g] = 32
        elif bn.startswith("k_ball"): cat[g] = 64
        elif "bin" in bn: cat[g] = 128
        elif gname[g] in ("k_peninsula_worktop",) or gname[g].startswith("k_counter_"): cat[g] = 1
        else: cat[g] = 2
    jq = lambda n: (int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0 else None)
    q_lid, q_pedal = jq("k_bin_lid"), jq("k_bin_pedal")
    feet = {b for b in range(m.nbody) if "ankle" in bname[b]}
    # drawn shapes to test against the drawn counter: the plates' visual mesh, the hands' and the body's visual meshes (hulls)
    vis = lambda g: int(m.geom_type[g]) == 7 and not (int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))
    plate_vis = [[(g, _all_points(m, g)) for g in range(m.ngeom) if int(gbody[g]) == b and vis(g)] for b in bp]
    hand_vis = {s: [(g, _hull_points(m, g)) for g in range(m.ngeom) if side[g] == s and vis(g)] for s in (1, 2)}
    body_vis = [(g, _hull_points(m, g, 300)) for g in range(m.ngeom) if is_robot[g] and side[g] == 0 and vis(g)]
    world_pts = lambda g, V: V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]

    n = len(log["physics"])
    R = dict(pelvis=np.zeros((n, 3)), pelvis_yaw=np.zeros(n), pelvis_speed=np.zeros(n), lid=np.zeros(n), pedal=np.zeros(n),
             plate_pos=np.zeros((n, 2, 3)), plate_tilt_deg=np.zeros((n, 2)), plate_con=np.zeros((n, 2), dtype=np.int32),
             gate_at_counter=np.zeros(n, bool), gate_lifted3=np.zeros((n, 2), bool), gate_lifted10=np.zeros((n, 2), bool),
             gate_at_bin=np.zeros(n, bool), gate_lid_ge=np.zeros(n, bool), over_bin=np.zeros((n, 2), bool), tip_dist=np.full((n, 2, 2), np.nan),
             sink=np.zeros((n, 5, len(BOXES))), ncon=np.zeros(n, dtype=np.int32))
    tk = 0 if ((log["setup"].get("target_plate") or {}).get("plate") or "plate_a") == "plate_a" else 1
    sink_body_geom: dict[str, float] = {}
    robot_world: dict[str, int] = {}
    for t in range(n):
        XL.set_state(m, d, log["physics"][t], XL.PHYSICS)
        mujoco.mj_forward(m, d)
        p = d.xpos[b_pelvis]; Rm = d.xmat[b_pelvis].reshape(3, 3)
        R["pelvis"][t] = p; R["pelvis_yaw"][t] = np.arctan2(Rm[1, 0], Rm[0, 0]); R["pelvis_speed"][t] = cut._pelvis_speed(d)
        R["lid"][t] = d.qpos[q_lid] if q_lid is not None else np.nan
        R["pedal"][t] = d.qpos[q_pedal] if q_pedal is not None else np.nan
        cut._first_frame(d)
        R["gate_at_counter"][t] = cut._gate(d, SLICES["A1"]["gate"])
        R["gate_lifted3"][t] = cut._lifted(d, 0.03); R["gate_lifted10"][t] = cut._lifted(d, 0.10)
        R["gate_at_bin"][t] = cut._gate(d, SLICES["A3"]["gate"]); R["gate_lid_ge"][t] = cut._gate(d, SLICES["A4"]["gate"])
        nc = int(d.ncon); R["ncon"][t] = nc
        g1 = np.asarray(d.contact.geom1[:nc]); g2 = np.asarray(d.contact.geom2[:nc])
        for k, b in enumerate(bp):
            R["plate_pos"][t, k] = d.xpos[b]
            R["plate_tilt_deg"][t, k] = np.degrees(np.arccos(np.clip(d.xmat[b].reshape(3, 3)[2, 2], -1, 1)))
            R["over_bin"][t, k] = cut._over_bin(d, b)
            on1, on2 = gbody[g1] == b, gbody[g2] == b
            R["plate_con"][t, k] = int(np.bitwise_or.reduce(np.concatenate([cat[g2[on1]], cat[g1[on2]], [0]])))
            for s in (1, 2):
                tips = cut.tips.get(("", "left", "right")[s]) or []
                if tips:
                    R["tip_dist"][t, k, s - 1] = min(float(np.linalg.norm(d.xpos[tp] - d.xpos[b])) for tp in tips)
            for g, V in plate_vis[k]:
                R["sink"][t, 0 if k == tk else 1] = np.maximum(R["sink"][t, 0 if k == tk else 1], _depths(world_pts(g, V)))
        for i in range(nc):                                                    # the robot against the fixed kitchen (not feet on the floor / pedal)
            a, b_ = int(g1[i]), int(g2[i])
            if is_robot[a] == is_robot[b_]:
                continue
            rg, wg = (a, b_) if is_robot[a] else (b_, a)
            if cat[wg] in (1, 2) and int(gbody[rg]) not in feet:
                key = f"{bname[int(gbody[rg])]} -> {gname[wg] or bname[int(gbody[wg])]}"
                robot_world[key] = robot_world.get(key, 0) + 1
        if p[0] > 0.0:                                                         # the drawn-counter test only while the robot is at the peninsula
            for sd in (1, 2):
                for g, V in hand_vis[sd]:
                    if d.geom_xpos[g][0] > 0.35:
                        R["sink"][t, 1 + sd] = np.maximum(R["sink"][t, 1 + sd], _depths(world_pts(g, V)))
            for g, V in body_vis:
                if d.geom_xpos[g][0] < 0.30:
                    continue
                dd = _depths(world_pts(g, V))
                if dd.max() > 0.003:
                    key = f"{bname[int(gbody[g])]} in {BOXES[int(dd.argmax())]}"; sink_body_geom[key] = max(sink_body_geom.get(key, 0.0), float(dd.max()))
                R["sink"][t, 4] = np.maximum(R["sink"][t, 4], dd)
    R["robot_world_json"] = np.array(json.dumps(robot_world)); R["sink_body_json"] = np.array(json.dumps(sink_body_geom)); R["boxes_json"] = np.array(json.dumps(BOXES))
    R["plate_z0"] = cut.plate_z0; R["bin_xy"] = np.asarray(cut.bin_xy, dtype=float); R["bin_rim"] = np.array(float(cut.bin_rim))
    R["model_same"] = np.array(XL.model_sha256(m) == log["info"]["model_sha256"])
    return R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("level_dir"); ap.add_argument("--out", required=True); ap.add_argument("--episodes", default="")
    a = ap.parse_args()
    paths = sorted((Path(a.level_dir) / "replay").glob("episode_*.npz"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    env = se = mod = None
    for i in _eps(a.episodes, len(paths)):
        log = XL.load(str(paths[i]))
        if env is None:
            env, se, mod = _build_env(log["info"], log["setup"], check_legacy=False)
        _reset_to(env, se, mod, log["info"], log["setup"])
        R = audit(se, log)
        R["setup_json"] = np.array(json.dumps(log["setup"]))
        np.savez_compressed(out / paths[i].name, **R)
        worst = R["sink"].max(axis=0)                                           # (5 groups, boxes)
        G = ("target plate", "other plate", "left hand", "right hand", "body")
        hits = [f"{G[a]} in {BOXES[b]} {worst[a, b] * 1000:.0f} mm ({int((R['sink'][:, a, b] > 0.005).sum())} fr)" for a in range(5) for b in range(len(BOXES)) if worst[a, b] > 0.005]
        print(f"[audit] {paths[i].name}: {len(log['physics'])} frames, model identical {bool(R['model_same'])}; drawn overlaps over 5 mm: " + ("; ".join(hits) or "none"), flush=True)
    sys.stdout.flush(); os._exit(0)


if __name__ == "__main__":
    main()
