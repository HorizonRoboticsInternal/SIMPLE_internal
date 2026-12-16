"""HoloMotion V2 (model_10000), the body controller of the sim teleop.

model_10000 is the only network. Everything around it (buttons and modes, the reference window, the heading alignment) is
controller.py; the PICO reference stream, the 50 Hz step feed, the slices' start states, the recorder and the exact log are as
they were. The 29 body joint targets:

    motion tracking on    model_10000 on the reference window, fed like holodeploy feeds it on the robot:
        reference   the window = the current frame and the next five, 20 ms apart: 6 x 65 (WINDOW_ROWS); the newest fed frame
                    is the current one 100 ms later; a recording's reference_actions is this window.
                    (holodeploy: rows 1..6 of its 13-frame window, hd-adapters holomotion.rs CURRENT_INDEX)
        link poses  all 14 links (WholeBody-14) of those five frames, by forward kinematics on the model's robot description
        heading     the reference turned onto the robot's heading as measured when motion tracking was switched on
                    (controller.py, the same rule as holodeploy's capture_alignment)
        state       joint angles and speeds, pelvis orientation and turn rate, the previous output
        memory      the model's key-value cache, cleared when the model starts stepping
    before the operator takes over
                    every start is a held start: the pose the robot was placed in is fed as the reference (joints, pelvis
                    height and lean) and model_10000 keeps it; the operator's motion button starts the 0.5 s hand-over
    motion tracking off (walking mode: there is no walking model)
                    model_10000 on one frozen frame = the pose the robot is in at that moment (`stand`): it stands still

The observation maths is hmv2_policy.py (checked against holodeploy's golden file to 3e-6, scripts
docs/_scan/v2_action_replay/validate_golden.py).
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np

from simple.teleop.hmv2 import REPO_ROOT
from simple.teleop.hmv2 import hmv2_policy as V2

MODEL_NAME = "model_10000"
MODEL_SHA256 = "6bbefd9efb9a84ab52a86d1985c3fcef3cee1d8a40b14bdb43c0566d311dffda"
MODEL_DIR = Path(os.environ.get("HOLOMOTION_V2_MODEL_DIR", REPO_ROOT / "data" / "holomotion" / "v2_models" / MODEL_NAME))
OBS_DIM = 1448
REF_ROWS = 6                        # reference rows the model sees: current + future 1..5
WINDOW_ROWS = REF_ROWS              # the controller's reference window: exactly the rows the model reads
STATE_PREFIX = "v2."                # keys of the controller memory inside the recorder's start state (exact log: holomotion_start.v2.*)

# model_10000's 1448 inputs: [HoloMotion's term name, start, end, what it is]. Names and order are the model's own config
# (holomotion_v2_backpack/config.yaml, obs.obs_groups.unified, the actor's terms); the slices are hmv2_policy.build_obs.
# A recording has each term as its own column holomotion.obs.<name> next to the whole vector holomotion.policy_obs.
OBS_TERMS = [["actor_projected_gravity", 0, 3, "gravity in the robot's body frame"],
             ["actor_rel_robot_root_ang_vel", 3, 6, "pelvis turn rate (gyroscope)"],
             ["actor_dof_pos", 6, 35, "joint angles minus the model's default pose"],
             ["actor_dof_vel", 35, 64, "joint speeds"],
             ["actor_last_action", 64, 93, "the model's previous output"],
             ["actor_link_reference_height", 93, 94, "pelvis height of the current reference frame"],
             ["actor_link_link_mask", 94, 108, "which of the 14 links are commanded"],
             ["actor_link_time_valid", 108, 113, "which of the 5 future frames are valid"],
             ["actor_link_target_pos", 113, 323, "link target positions, 5 future frames x 14 links x 3"],
             ["actor_link_position_error", 323, 533, "link position errors, 5 x 14 x 3"],
             ["actor_link_target_rot6d", 533, 953, "link target orientations, 5 x 14 x 6"],
             ["actor_link_rotation_error6d", 953, 1373, "link orientation errors, 5 x 14 x 6"],
             ["actor_link_effective_mask", 1373, 1443, "link x frame switches, 5 x 14"],
             ["actor_link_time_offsets", 1443, 1448, "time offsets of the 5 future frames"]]
assert OBS_TERMS[-1][2] == OBS_DIM and all(a[2] == b[1] for a, b in zip(OBS_TERMS, OBS_TERMS[1:]))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class V2Body:
    """model_10000 on the controller's inputs.  Joint vectors in and out are in the robot's joint order."""

    def __init__(self, real_names: list[str] | None = None, model_dir: str | Path | None = None, providers=("CPUExecutionProvider",)):
        d = Path(model_dir) if model_dir else MODEL_DIR
        self.onnx, self.urdf = d / f"{MODEL_NAME}.onnx", d / "robot.urdf"
        for p in (self.onnx, self.urdf):
            if not p.is_file():
                raise FileNotFoundError(f"HoloMotion V2: {p} missing (expected {MODEL_NAME}.onnx + robot.urdf in {d}; HOLOMOTION_V2_MODEL_DIR overrides)")
        self.sha256 = file_sha256(self.onnx)
        if self.sha256 != MODEL_SHA256:                      # a different file would be a different controller: never run it under this name
            raise RuntimeError(f"HoloMotion V2: {self.onnx} is not {MODEL_NAME} (sha256 {self.sha256[:16]}..., expected {MODEL_SHA256[:16]}...)")
        self.policy = V2.HMV2Policy(str(self.onnx), str(self.urdf), providers=list(providers))
        if self.policy.obs_dim != OBS_DIM:
            raise RuntimeError(f"HoloMotion V2: {self.onnx} takes {self.policy.obs_dim} inputs, expected {OBS_DIM}")
        self.raw_meta = dict(self.policy.sess.get_modelmeta().custom_metadata_map)   # as in the file
        self.bind_real(list(real_names) if real_names is not None else list(self.policy.joint_names))
        self.active = False                                  # stepped on the previous tick
        self.target_real = None                              # the last targets (held on a tick the controller did not step)
        self.stand = None                                    # the frozen frame (65) the model stands on while motion tracking is off
        self.source = 0                                      # this tick's reference: 0 the model did not run, 1 the frozen stand frame, 2 the window
        self.steps = 0
        self.ms = []

    def bind_real(self, real_names: list[str]) -> None:
        """The robot's joint order: joint vectors go in and out in it."""
        names = list(self.policy.joint_names)
        if sorted(names) != sorted(real_names):
            raise RuntimeError(f"HoloMotion V2: the model's joints differ from the robot's: {sorted(set(names) ^ set(real_names))}")
        self.to_model = np.array([real_names.index(n) for n in names], dtype=np.int64)       # model[i] = real[to_model[i]]
        self.same_order = bool(np.array_equal(self.to_model, np.arange(len(names))))
        self.kp_real, self.kd_real = np.empty(29, np.float32), np.empty(29, np.float32)
        self.kp_real[self.to_model], self.kd_real[self.to_model] = self.policy.kp, self.policy.kd
        self.default_real = np.empty(29, np.float32); self.default_real[self.to_model] = self.policy.default

    # ------------------------------------------------------------------ memory
    def reset(self) -> None:
        self.policy.reset()
        self.active = False
        self.target_real = None
        self.stand = None
        self.source = 0

    def state(self) -> dict[str, np.ndarray]:
        """The controller's memory at this moment (the recorder keeps the one of the tick a recording starts on)."""
        p = self.policy
        return {STATE_PREFIX + "kv": p.kv.copy(), STATE_PREFIX + "last_action": p.last.copy(),
                STATE_PREFIX + "step_idx": np.array([p.step_idx], dtype=np.int64), STATE_PREFIX + "active": np.array([int(self.active)], dtype=np.int64),
                STATE_PREFIX + "target_real": (np.full(29, np.nan, np.float32) if self.target_real is None else np.asarray(self.target_real, np.float32).copy()),
                STATE_PREFIX + "stand": (np.full(65, np.nan, np.float32) if self.stand is None else np.asarray(self.stand, np.float32).copy())}

    def restore(self, snap: dict) -> bool:
        """Set the memory from a start state (keys with or without the prefix).  False when the state holds none."""
        g = lambda k: snap.get(STATE_PREFIX + k, snap.get(k))                        # noqa: E731
        if g("kv") is None:
            return False
        p = self.policy
        p.kv = np.asarray(g("kv"), np.float32).reshape(V2.KV_SHAPE).copy()
        p.last = np.asarray(g("last_action"), np.float32).reshape(29).copy()
        p.step_idx = int(np.asarray(g("step_idx")).reshape(-1)[0])
        self.active = bool(int(np.asarray(g("active")).reshape(-1)[0]))
        t = np.asarray(g("target_real"), np.float32).reshape(29)
        self.target_real = None if np.isnan(t).any() else t.copy()
        st = g("stand")
        self.stand = None if (st is None or np.isnan(np.asarray(st, np.float32)).any()) else np.asarray(st, np.float32).reshape(65).copy()
        return True

    # ------------------------------------------------------------------ one 20 ms step
    @staticmethod
    def ref6(window: np.ndarray) -> np.ndarray:
        """Rows 0..5 of the window (6 x 65: [29 joints, 29 speeds, root xyz, root quat wxyz], robot
        joint order) as the model's reference rows [root xyz, root quat wxyz, 29 joints] (robot joint order)."""
        w = np.asarray(window, np.float64)[:REF_ROWS]
        return np.concatenate([w[:, 58:61], w[:, 61:65], w[:, :29]], axis=1)

    def step(self, lowstate: np.ndarray, window: np.ndarray, alignment) -> dict:
        """lowstate = [29 q, 29 dq, quat wxyz, gyro] as fed to the controller (robot joint order).  The memory is cleared first when the
        previous tick did not step (motion tracking just switched on)."""
        low = np.asarray(lowstate, np.float64)
        q, dq, quat, gyro = low[:29], low[29:58], low[58:62], low[62:65]
        if not self.active:
            self.policy.reset()
            if os.environ.get("HOLOMOTION_V2_WARM", "0") == "1":   # experiment (2026-12-05): the "previous output" = the pose the robot is in, not the default pose
                self.policy.last = ((q[self.to_model] - self.policy.default) / self.policy.scale).astype(np.float32)
        r = self.ref6(window)
        ref = np.concatenate([r[:, :7], r[:, 7:][:, self.to_model]], axis=1)
        t0 = time.perf_counter()
        target, raw, obs, used = self.policy.step(q[self.to_model], dq[self.to_model], quat, gyro, ref, np.asarray(alignment, np.float64))
        ms = (time.perf_counter() - t0) * 1e3
        target_real = np.empty(29, np.float32); target_real[self.to_model] = target
        raw_real = np.empty(29, np.float32); raw_real[self.to_model] = raw
        self.active, self.target_real = True, target_real
        self.source = 2
        self.steps += 1
        self.ms.append(ms)
        if len(self.ms) > 500:
            del self.ms[:250]
        return dict(target_real=target_real, raw_model=np.asarray(raw, np.float32), raw_real=raw_real, obs=obs, step_idx=int(used), ms=ms,
                    alignment=np.asarray(alignment, np.float32).copy())

    def step_stand(self, lowstate: np.ndarray, base_pose) -> dict:
        """One step with motion tracking off: the model stands on ONE frozen frame, made on the first such step from where the
        robot is (its joints, its pelvis height, upright at its heading) and kept until motion tracking comes back.
        base_pose = the pelvis [x y z, quat wxyz] in the world."""
        if self.stand is None:
            low = np.asarray(lowstate, np.float32); b = np.asarray(base_pose, np.float64)
            w, x, y, z = b[3:7]
            yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
            self.stand = np.concatenate([low[:29], np.zeros(29, np.float32), np.asarray(b[:3], np.float32),
                                         np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], np.float32)]).astype(np.float32)
        io = self.step(lowstate, np.tile(self.stand, (REF_ROWS, 1)), np.array([1.0, 0.0, 0.0, 0.0]))
        self.source = 1
        return io

    def idle(self) -> None:
        """A tick the model does not step: the next step starts from a cleared memory."""
        self.active = False
        self.target_real = None
        self.stand = None
        self.source = 0

    def meta(self, window_rows: int = WINDOW_ROWS) -> dict:
        """What the dataset says about its body controller (meta/holomotion_v2.json, episodes.jsonl, the exact log).
        window_rows = the rows of the reference window = of reference_actions in the recording."""
        window_rows = int(window_rows)
        lag_ms = 20 * (window_rows - 1)
        rows_text = (f"reference_actions is {window_rows} x 65 = exactly the model's reference: the current frame and the next five, 20 ms apart"
                     if window_rows == REF_ROWS else
                     f"rows 0..5 of reference_actions ({window_rows} x 65): the current frame and the next five, 20 ms apart; rows 6..{window_rows - 1} are not read by the model")
        return dict(body_policy="holomotion_v2", model=MODEL_NAME, sha256=self.sha256, onnx=str(self.onnx), robot_description=str(self.urdf),
                    obs_dim=OBS_DIM, obs_terms=OBS_TERMS, links=list(V2.LINKS), link_mode="WholeBody-14",
                    reference_rows=rows_text, reference_window_rows=window_rows, reference_window_shape=[window_rows, 65],
                    reference_lag_ms=lag_ms,
                    reference_lag="the newest fed reference frame enters the window's last row and is the current frame "
                                  f"{lag_ms} ms later (one row per 20 ms step)",
                    joint_order_model=list(self.policy.joint_names), same_as_robot_order=self.same_order,
                    kp=self.kp_real.tolist(), kd=self.kd_real.tolist(), action_scale=self.policy.scale.tolist(),
                    default_joint_pos=self.policy.default.tolist(), rope_reset_at=int(self.policy.reset_at),
                    providers=list(self.policy.sess.get_providers()),
                    only_model=True,
                    applies="the only network: it tracks the reference window while motion tracking is on, keeps the placed start pose until the "
                            "operator's motion button, and stands on a frozen frame while motion tracking is off",
                    reference_source="holomotion_v2.reference_source per step: 0 the model did not run, 1 the frozen stand frame, 2 rows 0..5 of reference_actions")
