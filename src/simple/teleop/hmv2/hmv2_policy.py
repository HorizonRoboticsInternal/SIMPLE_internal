"""HoloMotion V2 (link-pose) policy in plain numpy + onnxruntime: observation builder and recurrent inference.

Port of holodeploy's V2 controller maths (third_party/hdeploy rust/crates/hd-controllers/src/holomotion_v2/kernels.cu
hmv2_fk + hmv2_observation, WholeBody-14, obs[1448]) for offline use inside another simulation loop.  Checked against the
golden file the holodeploy session made with the independent B5xx reference (validate_golden.py).

Conventions: quaternions wxyz; joint vectors in the MODEL's joint order (ONNX metadata joint_names);
reference rows = [root xyz (3), root quat wxyz (4), 29 joint angles]; rows passed here = current, future 1..5 (6 rows).
"""
from __future__ import annotations
import math
import xml.etree.ElementTree as ET
import numpy as np

LINKS = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link",
         "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
         "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"]
OBS = 1448                                           # model_7000 / model_10000; the public model_10500 has 1378 (no link x frame switches)
OBS_SIZES = (1448, 1378)
KV_SHAPE = (1, 2, 1, 32, 4, 64)
MODES = {"WholeBody-14": [1] * 14,                   # link switches, in LINKS order (link_command_modes.json of the public model)
         "Keypoint-5": [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1]}     # pelvis, both ankles, both wrists


def q_mul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw], dtype=np.float64)


def q_inv(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def q_norm(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def q_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                     [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                     [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]], dtype=np.float64)


def mat_q(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; q = [0.25*s, (R[2, 1] - R[1, 2])/s, (R[0, 2] - R[2, 0])/s, (R[1, 0] - R[0, 1])/s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; q = [(R[2, 1] - R[1, 2])/s, 0.25*s, (R[0, 1] + R[1, 0])/s, (R[0, 2] + R[2, 0])/s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; q = [(R[0, 2] - R[2, 0])/s, (R[0, 1] + R[1, 0])/s, 0.25*s, (R[1, 2] + R[2, 1])/s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; q = [(R[1, 0] - R[0, 1])/s, (R[0, 2] + R[2, 0])/s, (R[1, 2] + R[2, 1])/s, 0.25*s]
    return q_norm(q)


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


def yaw_quat(yaw):
    return np.array([math.cos(yaw/2), 0.0, 0.0, math.sin(yaw/2)], dtype=np.float64)


def projected_gravity(q):
    w, x, y, z = q                                   # R^T (0, 0, -1), as holodeploy observation.rs
    return np.array([2*(-z*x + w*y), -2*(z*y + w*x), -1 + 2*(x*x + y*y)], dtype=np.float64)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr], [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr], [-sp, cp*sr, cp*cr]])


def _axis_rot(axis, a):
    x, y, z = axis; c, s = math.cos(a), math.sin(a); C = 1 - c
    return np.array([[c + x*x*C, x*y*C - z*s, x*z*C + y*s], [y*x*C + z*s, c + y*y*C, y*z*C - x*s], [z*x*C - y*s, z*y*C + x*s, c + z*z*C]])


class UrdfFK:
    """Pose of each of the 14 command links relative to the pelvis, from the 29 joint angles (model joint order)."""

    def __init__(self, urdf_path: str, joint_names: list[str]):
        root = ET.parse(urdf_path).getroot()
        parent = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis")
            axis = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else None
            parent[j.find("child").get("link")] = (j.find("parent").get("link"), j.get("name"), j.get("type"), np.array(xyz), _rpy(*rpy), axis)
        self.chains = []
        for link in LINKS:
            chain, cur = [], link
            while cur != "pelvis":
                p, name, kind, xyz, R0, axis = parent[cur]
                idx = joint_names.index(name) if kind != "fixed" else -1
                if idx >= 0:
                    axis = axis / np.linalg.norm(axis)
                chain.append((xyz, R0, axis, idx))
                cur = p
            self.chains.append(list(reversed(chain)))
        used = {i for c in self.chains for *_x, i in c if i >= 0}
        assert used == set(range(29)), sorted(set(range(29)) - used)

    def poses(self, q) -> tuple[np.ndarray, np.ndarray]:
        """-> positions (14, 3), rotation matrices (14, 3, 3), pelvis frame."""
        P, Rm = np.zeros((14, 3)), np.zeros((14, 3, 3))
        for k, chain in enumerate(self.chains):
            p, R = np.zeros(3), np.eye(3)
            for xyz, R0, axis, idx in chain:
                p = p + R @ xyz
                R = R @ R0
                if idx >= 0:
                    R = R @ _axis_rot(axis, float(q[idx]))
            P[k], Rm[k] = p, R
        return P, Rm


# Probes for "why does a model fall with links off" (not real modes): name -> (links whose targets are kept, what the switches say)
_K5 = MODES["Keypoint-5"]
PROBES = {"x_legs": ([1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], None),      # hips + knees off
          "x_upper": ([1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1], None),     # torso + shoulders + elbows off
          "x_torso": ([1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1], None),     # torso off
          "x_zero": (_K5, [1] * 14),                                         # 5-point zeros, but the switches still say "all on"
          "x_switch": ([1] * 14, _K5)}                                       # all targets kept, but the switches say "only 5 on"


def build_obs(fk: UrdfFK, q, dq, quat, gyro, last_action, default, ref6, alignment, link_mask=None, obs_dim: int = OBS, switch_mask=None) -> tuple[np.ndarray, np.ndarray]:
    """ref6: (6, 36) = current row, future 1..5.  Returns obs float32 (obs_dim,) and the FK poses (6, 14, 7) for checks.

    link_mask: 14 switches (default all on).  A switched-off link has zeros for its targets and errors in every frame, 0 in the
    link switches (and in the link x frame switches of the 1448 layout); the reference height is hidden when the pelvis is off
    (holomotion link_observation.build_link_observation)."""
    assert obs_dim in OBS_SIZES, obs_dim
    mask = np.ones(14) if link_mask is None else np.asarray(link_mask, dtype=np.float64)
    assert mask.shape == (14,) and set(np.unique(mask)) <= {0.0, 1.0}, mask
    on = mask == 1
    sw = mask if switch_mask is None else np.asarray(switch_mask, dtype=np.float64)     # probes only: switches that disagree with the zeros
    out = np.zeros(obs_dim, dtype=np.float64)
    robot = q_norm(quat)
    out[0:3] = projected_gravity(robot)
    out[3:6] = gyro
    out[6:35] = np.asarray(q, np.float64) - default
    out[35:64] = dq
    out[64:93] = last_action
    out[93] = ref6[0, 2] if on[0] else 0.0
    out[94:108] = sw
    out[108:113] = 1.0
    a = q_norm(alignment)
    Ra, Rinv = q_mat(a), q_mat(robot).T
    mp, mR = fk.poses(q)                                   # measured links, pelvis frame
    poses = np.zeros((6, 14, 7))
    for k in range(14):
        poses[0, k, :3], poses[0, k, 3:] = mp[k], mat_q(mR[k])
    cur = ref6[0, :3].astype(np.float64)
    tp, pe, tr, re = (np.zeros((5, 14, 3)), np.zeros((5, 14, 3)), np.zeros((5, 14, 6)), np.zeros((5, 14, 6)))
    for f in range(5):
        row = ref6[f + 1].astype(np.float64)
        Rr = Ra @ q_mat(q_norm(row[3:7]))                  # aligned reference root orientation
        delta = Ra @ (row[:3] - cur)
        fp, fR = fk.poses(row[7:36])
        for k in range(14):
            poses[f + 1, k, :3], poses[f + 1, k, 3:] = fp[k], mat_q(fR[k])
            target = Rinv @ (delta + Rr @ fp[k])
            Rt = Rinv @ Rr @ fR[k]
            Re = Rt @ mR[k].T
            tp[f, k], pe[f, k] = target, target - mp[k]
            tr[f, k] = np.r_[Rt[:, 0], Rt[:, 2]]           # rotated x axis, rotated z axis
            re[f, k] = np.r_[Re[:, 0], Re[:, 2]]
    for arr in (tp, pe, tr, re):
        arr[:, ~on] = 0.0
    out[113:323], out[323:533] = tp.ravel(), pe.ravel()
    out[533:953], out[953:1373] = tr.ravel(), re.ravel()
    if obs_dim == 1448:
        out[1373:1443] = np.tile(sw, 5)                    # frame-major: 5 frames x 14 links
        out[1443:1448] = [1, 2, 3, 4, 5]
    else:
        out[1373:1378] = [1, 2, 3, 4, 5]
    return out.astype(np.float32), poses


class HMV2Policy:
    def __init__(self, onnx_path: str, urdf_path: str, providers=None, rope_margin: int = 64, link_mask=None):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_path, so, providers=providers or ["CUDAExecutionProvider", "CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.joint_names = [s.strip() for s in meta["joint_names"].split(",")]
        f = lambda k: np.array([float(v) for v in meta[k].split(",")], dtype=np.float32)
        self.default, self.scale, self.kp, self.kd = f("default_joint_pos"), f("action_scale"), f("joint_stiffness"), f("joint_damping")
        self.reset_at = int(meta["rope_max_seq_len"]) - rope_margin
        ins = {i.name: i.shape for i in self.sess.get_inputs()}
        self.obs_dim = int(ins["obs"][1])
        assert self.obs_dim in OBS_SIZES and tuple(ins["past_key_values"]) == KV_SHAPE, ins
        self.link_mask = None if link_mask is None else np.asarray(link_mask, np.float64)
        self.switch_mask = None
        self.fk = UrdfFK(urdf_path, self.joint_names)
        self.reset()

    def reset(self):
        self.kv = np.zeros(KV_SHAPE, np.float32); self.step_idx = 0; self.last = np.zeros(29, np.float32)

    def step(self, q, dq, quat, gyro, ref6, alignment):
        """One 20 ms step.  Returns (joint targets in model order, raw action, obs)."""
        obs, _ = build_obs(self.fk, q, dq, quat, gyro, self.last, self.default.astype(np.float64), np.asarray(ref6), alignment,
                           link_mask=self.link_mask, obs_dim=self.obs_dim, switch_mask=self.switch_mask)
        return self.infer(obs)

    def infer(self, obs):
        if self.step_idx >= self.reset_at:                 # RoPE window: memory and position restart, the last action stays
            self.kv[:] = 0; self.step_idx = 0
        used = self.step_idx
        raw, kv = self.sess.run(["actions", "present_key_values"], {"obs": obs[None].astype(np.float32), "past_key_values": self.kv,
                                                                     "step_idx": np.array([used], np.int64)})
        raw = raw.reshape(29).astype(np.float32)
        if not (np.isfinite(raw).all() and np.isfinite(kv).all()):
            raise FloatingPointError("nonfinite V2 output")
        self.kv, self.last, self.step_idx = kv, raw.copy(), used + 1
        return raw * self.scale + self.default, raw, obs, used
