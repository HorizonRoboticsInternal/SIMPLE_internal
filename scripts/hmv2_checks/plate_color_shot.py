#!/usr/bin/env python3
"""A picture of a recorded episode's start scene, to look at the plates (--plate-colors solid5): the headset camera and a
view down onto the counter, side by side.

    MUJOCO_GL=egl .venv/bin/python -u scripts/hmv2_checks/plate_color_shot.py <level dir> --episode 0 --out shot.png

The scene is rebuilt from the recording (its setup, the recorded plate colours, the recorded start state). One simulation.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from simple.cli.replay_hmv2 import _build_env, _reset_to             # noqa: E402
from simple.teleop.hmv2 import exact_log as XL                       # noqa: E402
from simple.teleop.hmv2 import plate_colors as PCOL                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("level_dir"); ap.add_argument("--episode", type=int, default=0); ap.add_argument("--out", required=True)
a = ap.parse_args()
log = XL.load(str(Path(a.level_dir) / "replay" / f"episode_{a.episode:06d}.npz"))
env, se, mod = _build_env(log["info"], log["setup"], check_legacy=False)
_reset_to(env, se, mod, log["info"], log["setup"])
m, d = se.mujoco.mjModel, se.mujoco.mjData
XL.set_state(m, d, log["state0"], XL.INTEGRATION); mujoco.mj_forward(m, d)
W, H = min(1280, int(m.vis.global_.offwidth)), min(720, int(m.vis.global_.offheight))
r = mujoco.Renderer(m, H, W)
r.update_scene(d, camera="hbvcam_left_pinhole"); head = r.render().copy()
spots = [d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "k_" + p)] for p in PCOL.PLATES]
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = np.mean(spots, axis=0); cam.distance = 1.3; cam.azimuth = 180; cam.elevation = -55
r.update_scene(d, camera=cam); top = r.render().copy()
import cv2
img = np.concatenate([head, top], axis=1)[:, :, ::-1].copy()
cols = log["setup"].get("plate_colors") or {}
cv2.putText(img, f"headset camera   {PCOL.describe(log['setup'], (log['setup'].get('target_plate') or {}).get('plate')) or 'plates as the plate set makes them'}",
            (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(a.out, img)
for p in PCOL.PLATES:
    g = PCOL.plate_geoms(m, p)
    print(f"SHOT {p}: colour {cols.get(p)}, geoms {len(g)}, matid {[int(m.geom_matid[i]) for i in g]}, rgba {[np.round(m.geom_rgba[i], 4).tolist() for i in g]}", flush=True)
print("SHOT wrote", a.out, img.shape, flush=True)
os._exit(0)
