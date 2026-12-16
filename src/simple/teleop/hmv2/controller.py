"""The controller plumbing around HoloMotion V2 model_10000 in the sim teleop (2026-12-11, replaces the vendored policy node).

model_10000 (v2_body.py) computes the 29 body joint targets. This module does everything around it that the robot's policy
node did, with no network of its own:

    buttons and modes   the controller's A (walking mode = "policy on, motion tracking off") and Y (fed here as the right
                        controller's B: motion tracking) with edge detection; both need the main state MOVE_TO_DEFAULT seen
                        (robot_state_ready); motion tracking also needs the policy on and a filled reference window
    reference window    6 frames of 65 values (29 joint angles, 29 joint speeds, root xyz, root quat wxyz): the current frame
                        and the next five, 20 ms apart. Every fed frame enters as the last row; the newest frame is the
                        current one 5 frames (100 ms) later. No frame for 0.6 s while motion tracking: the window is frozen on
                        its current frame (a still copy) until frames come again
    heading alignment   captured once when motion tracking switches on: yaw(robot) - yaw(reference), the turn that puts the
                        reference on the robot's heading
    stick commands      the left / right stick through the same filter as on the robot, recorded as teleop.navigate_command
                        while walking mode is on (model_10000 has no walking: the sticks move nothing)

Per control tick the agent calls feed_lowstate, feed_pico, feed_reference (one call per frame), then run(). ``stepped`` after
run() says whether the controller stepped in motion tracking this tick ('motion'), in walking mode ('velocity'), or not (None).

The rules are those of HoloMotion's robot policy node for buttons, reference window and alignment, kept bit for bit (checked
tick by tick against it on 90,000 random ticks before it was removed, docs/hmv2_teleop.md). Time is read through this module's
``time`` (sim_clock.ControllerClock replaces it in replays).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

ROWS = 6                      # the window: current frame + 5 future frames
N_FUT = ROWS - 1
FRAME = 65
MAX_DATA_AGE_S = 0.6          # no frame for longer than this while motion tracking: freeze the window
PICO_TIMEOUT_S = 0.5          # a controller sample older than this: no buttons, no sticks
STATE_VERSION = 2             # holomotion_start.* of a recording made with this controller (version 1 = the robot policy node's own, before 2026-12-11)
PREFIX = "holomotion_start."


# ---------------------------------------------------------------------------------------------------------- the window
class ReferenceWindow:
    """The current frame and the next N_FUT frames.  ``prev_*`` = the current frame, ``*_queue`` = the future frames."""

    def __init__(self, n_fut: int = N_FUT, num_actions: int = 29) -> None:
        self.n_fut_frames, self.num_actions = int(n_fut), int(num_actions)
        self.latest_obs: np.ndarray | None = None
        self.received = False
        self.last_obs_time: float | None = None
        self.seen_frames = 0
        self.latest_frame_idx = -1
        self.latest_source_stamp_sec: float | None = None
        self.prev_dof_pos = self.prev_dof_vel = self.prev_root_pos = self.prev_root_rot = None
        self.prev_frame_idx: int | None = None
        self.prev_source_stamp_sec: float | None = None
        n, a = self.n_fut_frames, self.num_actions
        self.dof_pos_queue = np.zeros((n, a), np.float32)
        self.dof_vel_queue = np.zeros((n, a), np.float32)
        self.root_pos_queue = np.zeros((n, 3), np.float32)
        self.root_rot_queue = np.zeros((n, 4), np.float32)
        self.frame_idx_queue = np.full((n,), -1, np.int64)
        self.source_stamp_queue = np.full((n,), np.nan, np.float64)

    @property
    def has_latest_obs(self) -> bool:
        return self.received and self.latest_obs is not None

    def ready_for_motion(self) -> bool:
        return self.has_latest_obs and int(self.seen_frames) >= self.n_fut_frames + 1

    def data_age(self, now: float) -> float:
        return float("inf") if self.last_obs_time is None else float(now) - self.last_obs_time

    @staticmethod
    def _stamp(stamp_sec):
        try:
            s = float(stamp_sec) if stamp_sec is not None else float("nan")
        except Exception:
            return None
        return s if np.isfinite(s) and s > 0.0 else None

    def store(self, obs65: np.ndarray, now: float, frame_index: int, source_stamp_sec) -> None:
        a = self.num_actions
        clipped = np.asarray(obs65, np.float32).reshape(1, -1)[:, :FRAME].astype(np.float32, copy=False)
        idx = int(frame_index) if frame_index is not None else -1
        stamp = self._stamp(source_stamp_sec)
        self.latest_obs, self.received, self.last_obs_time = clipped, True, float(now)
        self.latest_frame_idx, self.latest_source_stamp_sec = idx, stamp
        self.seen_frames += 1
        if self.prev_dof_pos is None:
            self.prev_dof_pos = np.empty_like(self.dof_pos_queue[0]); self.prev_dof_vel = np.empty_like(self.dof_vel_queue[0])
            self.prev_root_pos = np.empty_like(self.root_pos_queue[0]); self.prev_root_rot = np.empty_like(self.root_rot_queue[0])
        np.copyto(self.prev_dof_pos, self.dof_pos_queue[0]); np.copyto(self.prev_dof_vel, self.dof_vel_queue[0])
        np.copyto(self.prev_root_pos, self.root_pos_queue[0]); np.copyto(self.prev_root_rot, self.root_rot_queue[0])
        self.prev_frame_idx = int(self.frame_idx_queue[0])
        self.prev_source_stamp_sec = self._stamp(float(self.source_stamp_queue[0]))
        for q, v in ((self.dof_pos_queue, clipped[0, :a]), (self.dof_vel_queue, clipped[0, a:2 * a]),
                     (self.root_pos_queue, clipped[0, 58:61]), (self.root_rot_queue, clipped[0, 61:65])):
            q[:-1] = q[1:]; q[-1] = v
        self.frame_idx_queue[:-1] = self.frame_idx_queue[1:]; self.frame_idx_queue[-1] = idx
        self.source_stamp_queue[:-1] = self.source_stamp_queue[1:]
        self.source_stamp_queue[-1] = stamp if stamp is not None else np.nan

    def current_root_rot(self) -> np.ndarray:
        return self.prev_root_rot if self.prev_root_rot is not None else self.root_rot_queue[0].astype(np.float32)

    def latest_root_rot(self) -> np.ndarray | None:
        return None if self.latest_obs is None else self.latest_obs[0, 61:65].astype(np.float32)

    def freeze(self) -> bool:
        """The window becomes a still copy of its current frame (joint speeds 0)."""
        if not self.has_latest_obs:
            return False
        a = self.num_actions
        dof = np.asarray(self.prev_dof_pos if self.prev_dof_pos is not None else self.dof_pos_queue[0], np.float32).copy()
        pos = (self.prev_root_pos if self.prev_root_pos is not None else self.root_pos_queue[0]).astype(np.float32).copy()
        rot = np.asarray(self.current_root_rot(), np.float32).copy()
        idx = int(self.prev_frame_idx) if self.prev_frame_idx is not None else int(self.frame_idx_queue[0])
        stamp = (float(self.prev_source_stamp_sec) if self.prev_source_stamp_sec is not None
                 else self._stamp(float(self.source_stamp_queue[0])))
        self.latest_obs[0, :a] = dof; self.latest_obs[0, a:2 * a] = 0.0
        self.latest_obs[0, 2 * a:2 * a + 3] = pos; self.latest_obs[0, 2 * a + 3:2 * a + 7] = rot
        self.latest_frame_idx, self.latest_source_stamp_sec = idx, stamp
        self.prev_dof_pos, self.prev_dof_vel = dof.copy(), np.zeros(a, np.float32)
        self.prev_root_pos, self.prev_root_rot = pos.copy(), rot.copy()
        self.prev_frame_idx, self.prev_source_stamp_sec = idx, stamp
        self.dof_pos_queue[:] = dof; self.dof_vel_queue.fill(0.0)
        self.root_pos_queue[:] = pos; self.root_rot_queue[:] = rot
        self.frame_idx_queue.fill(idx)
        self.source_stamp_queue.fill(np.nan if stamp is None else stamp)
        return True

    def rows(self) -> tuple[np.ndarray, np.ndarray]:
        """(ROWS x 65 float32, ROWS frame numbers): the current frame, then the future ones; zeros / -1 before the first frame."""
        if self.prev_dof_pos is None:
            return np.zeros((self.n_fut_frames + 1, FRAME), np.float32), np.full(self.n_fut_frames + 1, -1, np.int64)
        cur = np.concatenate([self.prev_dof_pos, self.prev_dof_vel, self.prev_root_pos, self.prev_root_rot]).astype(np.float32)
        fut = np.concatenate([self.dof_pos_queue, self.dof_vel_queue, self.root_pos_queue, self.root_rot_queue], axis=1).astype(np.float32)
        idx = np.concatenate([[-1 if self.prev_frame_idx is None else int(self.prev_frame_idx)], self.frame_idx_queue]).astype(np.int64)
        return np.vstack([cur[None, :], fut]), idx


# ---------------------------------------------------------------------------------------------------------- sticks
class Sticks:
    """The robot's stick filter (dead zone 0.01, smoothing 0.1) and stick -> walking command map (0.5 / 0.2 m/s, 0.7 rad/s)."""

    def __init__(self) -> None:
        self.lx = self.ly = self.rx = self.ry = 0
        self.lx_prev = self.ly_prev = self.rx_prev = self.ry_prev = 0
        self.smooth, self.dead_zone = 0.1, 0.01

    def _f(self, v, prev):
        if abs(v) < self.dead_zone:
            v = 0.0
        return prev * (1 - self.smooth) + v * self.smooth

    def set_axes(self, lx, ly, rx, ry=0.0) -> None:
        self.lx, self.ly = self._f(lx, self.lx_prev), self._f(ly, self.ly_prev)
        self.rx, self.ry = self._f(rx, self.rx_prev), self._f(ry, self.ry_prev)
        self.lx_prev, self.ly_prev, self.rx_prev, self.ry_prev = self.lx, self.ly, self.rx, self.ry

    def commands(self) -> tuple[float, float, float]:
        vx = self.ly * 0.5
        if vx < -0.5:
            vx = -0.5
        vy, vyaw = -self.lx * 0.2, -self.rx * 0.7
        vx = 0.0 if abs(vx) < 0.1 else vx
        vy = 0.0 if abs(vy) < 0.1 else vy
        vyaw = 0.0 if abs(vyaw) < 0.1 else vyaw
        return vx, vy, vyaw


# ---------------------------------------------------------------------------------------------------------- heading maths
def _std(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    return np.where(q[..., 0:1] < 0.0, -q, q)


def _yaw(q_wxyz) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float32)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _yaw_quat(yaw: float) -> np.ndarray:
    h = 0.5 * np.float32(yaw)
    return np.asarray([np.cos(h), 0.0, 0.0, np.sin(h)], dtype=np.float32)


@dataclass
class LowState:
    q: list
    dq: list
    quat: list
    gyro: list


# ---------------------------------------------------------------------------------------------------------- controller
class V2Controller:
    """Modes, window and alignment for model_10000.  ``real_names`` = the robot's joint order (the 29 body joints);
    ``default_real`` = model_10000's default pose in that order (the target the robot's node published while no network
    output was applied); ``kp_real`` / ``kd_real`` = model_10000's gains in that order."""

    def __init__(self, real_names, default_real, kp_real, kd_real) -> None:
        self.real_dof_names = list(real_names)
        self.num_actions = len(self.real_dof_names)
        self.n_fut_frames = N_FUT
        self.default_real = np.asarray(default_real, np.float32).copy()
        self.kp_real = np.asarray(kp_real, np.float32).copy()
        self.kd_real = np.asarray(kd_real, np.float32).copy()
        self.window = ReferenceWindow(N_FUT, self.num_actions)
        self.lowstate: LowState | None = None
        self.stepped: str | None = None
        self.fresh_start()

    # ---- state ----------------------------------------------------------------------------------------------------
    def fresh_start(self) -> None:
        """As after re-launching the robot stack (the agent does it at every scene reset): an empty window, modes off, no
        alignment. The last low state stays, as it did in the robot's node."""
        self.window = ReferenceWindow(self.n_fut_frames, self.num_actions)
        self.policy_enabled = False
        self.robot_state_ready = False
        self.current_policy_mode = "velocity"      # "velocity" = walking mode (policy on, motion tracking off), "motion", "hold"
        self.uses_reference = False
        self.frozen = False
        self.vx = self.vy = self.vyaw = 0.0
        self.last_buttons = {"enable_velocity": 0, "switch_to_motion": 0}
        self.target_real = np.zeros(self.num_actions, np.float32)
        self.alignment = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
        self.alignment_ready = False
        self.fk_used = False                       # a motion step has cached the current frame's root rotation (fk_root_rot0)
        self.fk_root_rot0 = np.zeros(4, np.float32)
        self.robot_quat = np.zeros(4, np.float32)  # the IMU quaternion as last cached (the previous step's, see run())
        self.robot_quat_warm = False               # False: the next read takes the current low state
        self.sticks = Sticks()
        self.pico_velocity = self.pico_motion = False
        self.pico_last_receive: float | None = None

    @property
    def action_target(self) -> np.ndarray:
        return self.target_real.copy()

    @property
    def action_kps(self) -> np.ndarray:
        return self.kp_real.copy()

    @property
    def action_kds(self) -> np.ndarray:
        return self.kd_real.copy()

    @property
    def actions_onnx(self) -> np.ndarray:
        return np.zeros(self.num_actions, np.float32)

    # ---- inputs ---------------------------------------------------------------------------------------------------
    def set_robot_state(self, state: str) -> None:
        if state == "MOVE_TO_DEFAULT":
            self.robot_state_ready = True
        elif state in ("ZERO_TORQUE", "EMERGENCY_STOP"):
            self.robot_state_ready = False

    def feed_lowstate(self, q_real, dq_real, quat_wxyz, gyro) -> None:
        self.lowstate = LowState([float(v) for v in q_real[:self.num_actions]], [float(v) for v in dq_real[:self.num_actions]],
                                 [float(v) for v in quat_wxyz], [float(v) for v in gyro])

    def feed_pico(self, sample: dict | None) -> None:
        if not sample:
            return
        self.pico_last_receive = time.time()
        la, ra = int(sample.get("l_active", 1)) != 0, int(sample.get("r_active", 1)) != 0
        self.pico_velocity = bool(ra and bool(sample.get("A", 0)))
        self.pico_motion = bool(ra and bool(sample.get("B", 0)))
        lax, rax = sample.get("left_axis", (0.0, 0.0)), sample.get("right_axis", (0.0, 0.0))
        self.sticks.set_axes(lx=float(lax[0]) if la else 0.0, ly=float(lax[1]) if la else 0.0,
                             rx=float(rax[0]) if ra else 0.0, ry=0.0)

    def feed_reference(self, latest_obs, frame_index: int, stamp_ns: int = 0) -> None:
        obs = np.asarray(latest_obs, dtype=np.float32).reshape(-1)
        a = self.num_actions
        o = np.empty(FRAME, np.float32)
        o[:a], o[a:2 * a], o[58:61], o[61:65] = obs[:a], obs[a:2 * a], obs[58:61], obs[61:65]
        now = time.time()
        sec, nsec = int(stamp_ns // 1_000_000_000), int(stamp_ns % 1_000_000_000)
        stamp = float(sec) + float(nsec) * 1e-9
        if self.window is None:
            self.window = ReferenceWindow(self.n_fut_frames, a)
        self.window.store(o, now, int(frame_index), stamp if stamp > 0.0 else None)

    # ---- one tick ---------------------------------------------------------------------------------------------------
    def _edge(self, name: str, on: bool) -> bool:
        cur, last = (1 if on else 0), self.last_buttons.get(name, 0)
        self.last_buttons[name] = cur
        return cur == 1 and last == 0

    def _robot_quat(self) -> np.ndarray:
        if not self.robot_quat_warm and self.lowstate is not None:
            self._cache_lowstate()
        return self.robot_quat

    def _cache_lowstate(self) -> None:
        self.robot_quat[:] = self.lowstate.quat
        self.robot_quat_warm = True

    def _clear_alignment(self) -> None:
        self.alignment[:] = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.alignment_ready = False

    def _begin_alignment(self) -> None:
        if self.fk_used:
            q_ref = _std(self.fk_root_rot0)
        elif self.uses_reference and self.window is not None and self.window.has_latest_obs:
            q_ref = _std(self.window.latest_root_rot())
        else:
            q_ref = np.zeros(4, np.float32)
        q_ref = _std(q_ref)
        q_robot = _std(self._robot_quat())
        if np.linalg.norm(q_ref) < 1.0e-6 or np.linalg.norm(q_robot) < 1.0e-6:
            self._clear_alignment()
            return
        offset = float(_yaw(q_robot)) - float(_yaw(q_ref))
        self.alignment[:] = _yaw_quat(offset)
        self.alignment_ready = True

    def _handle_buttons(self) -> None:
        live = self.pico_last_receive is not None and time.time() - self.pico_last_receive <= PICO_TIMEOUT_S
        en_vel, to_motion = (self.pico_velocity, self.pico_motion) if live else (False, False)
        vx, vy, vyaw = self.sticks.commands() if live else (0.0, 0.0, 0.0)
        if self._edge("enable_velocity", en_vel) and self.robot_state_ready:        # A: walking mode (policy on)
            self.policy_enabled, self.current_policy_mode = True, "velocity"
            self.uses_reference = self.frozen = False
            self._clear_alignment()
        if (self._edge("switch_to_motion", to_motion) and self.robot_state_ready and self.policy_enabled
                and self.current_policy_mode in ("velocity", "hold")):              # Y: motion tracking, once the window is full
            if self.window is not None and self.window.ready_for_motion():
                self.current_policy_mode = "motion"
                self.uses_reference = bool(self.window.has_latest_obs)
                self.frozen = False
                self._begin_alignment()
        if self.current_policy_mode == "velocity":
            self.vx, self.vy, self.vyaw = vx, vy, vyaw
        else:
            self.vx, self.vy, self.vyaw = 0.0, 0.0, 0.0

    def _enter_hold(self) -> None:
        self.current_policy_mode = "hold"
        self.uses_reference = self.frozen = False
        self.vx, self.vy, self.vyaw = 0.0, 0.0, 0.0
        self.target_real = np.asarray(self.lowstate.q, dtype=np.float32)

    def run(self) -> None:
        """The 50 Hz controller tick. Sets ``stepped`` ('motion', 'velocity' or None)."""
        self.stepped = None
        self._handle_buttons()
        if self.lowstate is None or not self.policy_enabled:
            return
        if self.current_policy_mode == "hold":
            return
        if self.current_policy_mode == "motion":
            if not self.uses_reference:
                return
            if self.window.data_age(time.time()) > MAX_DATA_AGE_S:
                if not self.frozen:
                    if not self.window.freeze():
                        self._enter_hold()
                        return
                    self.frozen = True
            elif self.frozen:
                self.frozen = False
            self.fk_root_rot0[:] = self.window.current_root_rot()
            self.fk_root_rot0[:] = _std(self.fk_root_rot0)
            self.fk_used = True
        self._cache_lowstate()                     # every step: the alignment at the next motion switch reads this one
        self.target_real = self.default_real.copy()
        self.stepped = self.current_policy_mode

    # ---- save / restore (the exact log's holomotion_start.*) --------------------------------------------------------
    def snapshot(self) -> dict[str, np.ndarray]:
        w = self.window
        meta: dict[str, Any] = dict(version=STATE_VERSION, controller="hmv2", clock_now=float(time.time()),
                                    policy_enabled=bool(self.policy_enabled), robot_state_ready=bool(self.robot_state_ready),
                                    current_policy_mode=self.current_policy_mode, uses_reference=bool(self.uses_reference),
                                    frozen=bool(self.frozen), vx=float(self.vx), vy=float(self.vy), vyaw=float(self.vyaw),
                                    last_buttons={k: int(v) for k, v in self.last_buttons.items()},
                                    alignment_ready=bool(self.alignment_ready), fk_used=bool(self.fk_used),
                                    robot_quat_warm=bool(self.robot_quat_warm),
                                    sticks={k: float(getattr(self.sticks, k)) for k in ("lx", "ly", "rx", "ry", "lx_prev", "ly_prev", "rx_prev", "ry_prev")},
                                    pico=dict(velocity=bool(self.pico_velocity), motion=bool(self.pico_motion), last_receive=self.pico_last_receive),
                                    window=None)
        arrays = {"ctrl.target_real": self.target_real.copy(), "ctrl.alignment": self.alignment.copy(),
                  "ctrl.fk_root_rot0": self.fk_root_rot0.copy(), "ctrl.robot_quat": self.robot_quat.copy()}
        if w is not None:
            meta["window"] = dict(received=bool(w.received), last_obs_time=w.last_obs_time, seen_frames=int(w.seen_frames),
                                  latest_frame_idx=int(w.latest_frame_idx), latest_source_stamp_sec=w.latest_source_stamp_sec,
                                  prev_frame_idx=w.prev_frame_idx, prev_source_stamp_sec=w.prev_source_stamp_sec)
            for k in ("latest_obs", "prev_dof_pos", "prev_dof_vel", "prev_root_pos", "prev_root_rot", "dof_pos_queue",
                      "dof_vel_queue", "root_pos_queue", "root_rot_queue", "frame_idx_queue", "source_stamp_queue"):
                v = getattr(w, k)
                if v is not None:
                    arrays["win." + k] = np.array(v, copy=True)
        if self.lowstate is not None:
            arrays["ctrl.lowstate_q"] = np.asarray(self.lowstate.q, np.float64)
            arrays["ctrl.lowstate_quat"] = np.asarray(self.lowstate.quat, np.float64)
        arrays["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
        arrays["clock_now"] = np.float64(meta["clock_now"])
        return arrays

    def restore(self, snap: dict[str, np.ndarray]) -> None:
        meta = json.loads(str(snap["meta_json"]))
        if int(meta.get("version", 0)) == 1:
            snap = from_node_snapshot(snap)
            meta = json.loads(str(snap["meta_json"]))
        if int(meta.get("version", 0)) != STATE_VERSION:
            raise RuntimeError(f"controller state version {meta.get('version')} != {STATE_VERSION}")
        self.fresh_start()
        self.policy_enabled, self.robot_state_ready = bool(meta["policy_enabled"]), bool(meta["robot_state_ready"])
        self.current_policy_mode, self.uses_reference, self.frozen = meta["current_policy_mode"], bool(meta["uses_reference"]), bool(meta["frozen"])
        self.vx, self.vy, self.vyaw = meta["vx"], meta["vy"], meta["vyaw"]
        self.last_buttons = {k: int(v) for k, v in meta["last_buttons"].items()}
        self.alignment_ready, self.fk_used, self.robot_quat_warm = bool(meta["alignment_ready"]), bool(meta["fk_used"]), bool(meta["robot_quat_warm"])
        self.target_real = np.asarray(snap["ctrl.target_real"], np.float32).copy()
        self.alignment[:] = snap["ctrl.alignment"]; self.fk_root_rot0[:] = snap["ctrl.fk_root_rot0"]; self.robot_quat[:] = snap["ctrl.robot_quat"]
        for k, v in meta["sticks"].items():
            setattr(self.sticks, k, v)
        P = meta["pico"]
        self.pico_velocity, self.pico_motion, self.pico_last_receive = bool(P["velocity"]), bool(P["motion"]), P["last_receive"]
        W = meta["window"]
        if W is None:
            self.window = None
        else:
            w = self.window = ReferenceWindow(self.n_fut_frames, self.num_actions)
            for k, v in W.items():
                setattr(w, k, v)
            for k in ("latest_obs", "prev_dof_pos", "prev_dof_vel", "prev_root_pos", "prev_root_rot", "dof_pos_queue",
                      "dof_vel_queue", "root_pos_queue", "root_rot_queue", "frame_idx_queue", "source_stamp_queue"):
                setattr(w, k, snap["win." + k].copy() if "win." + k in snap else None)
        if "ctrl.lowstate_q" in snap:
            q = snap["ctrl.lowstate_q"].tolist()
            self.lowstate = LowState(q, [0.0] * len(q), snap["ctrl.lowstate_quat"].tolist(), [0.0, 0.0, 0.0])


def clock_now(snap: dict[str, np.ndarray]) -> float:
    return float(snap["clock_now"])


def from_node_snapshot(snap: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """A recording made before 2026-12-11 keeps the robot policy node's own state (holomotion_start.*, version 1): the same
    quantities under the node's names. Returns them in this controller's format (only what it uses)."""
    m = json.loads(str(snap["meta_json"]))
    R, V, E, N, Pc = m["runtime"], m["vr"], m["evaluator"], m["node"], m["pico_controller"]
    alias = R.get("target_dof_pos_real_alias")
    target = (snap[f"rt.target_dof_pos_real_buffers.{int(alias)}"] if alias is not None
              else snap.get("rt.target_dof_pos_real", np.zeros(29, np.float32)))
    meta = dict(version=STATE_VERSION, controller="hmv2 (from the robot policy node's snapshot)", clock_now=float(m["clock_now"]),
                policy_enabled=bool(R["policy_enabled"]), robot_state_ready=bool(R["robot_state_ready"]),
                current_policy_mode=R["current_policy_mode"], uses_reference=bool(R["motion_uses_vr_reference"]),
                frozen=bool(R["motion_reference_frozen"]), vx=R["vx"], vy=R["vy"], vyaw=R["vyaw"],
                last_buttons={k: int(v) for k, v in R["last_button_states"].items()},
                alignment_ready=bool(E.get("_motion_ref_yaw_alignment_ready")), fk_used=bool(E.get("_use_fk_vr")),
                robot_quat_warm=bool(E.get("lowstate_cache_warm")),
                sticks={k: Pc[k] for k in ("lx", "ly", "rx", "ry", "lx_prev", "ly_prev", "rx_prev", "ry_prev")},
                pico=dict(velocity=bool(N["_pico_enable_velocity"]), motion=bool(N["_pico_switch_to_motion"]), last_receive=N["_pico_last_receive_time"]),
                window=None if V is None else {k: V[k] for k in ("received", "last_obs_time", "seen_frames", "latest_frame_idx",
                                                                 "latest_source_stamp_sec", "prev_frame_idx", "prev_source_stamp_sec")})
    rot0 = snap["ev._fk_root_rot_seq_np"][0, 0] if "ev._fk_root_rot_seq_np" in snap else np.zeros(4, np.float32)
    out = {"ctrl.target_real": np.asarray(target, np.float32).copy(),
           "ctrl.alignment": np.asarray(snap["ev._motion_ref_yaw_alignment_quat_wxyz"], np.float32).copy(),
           "ctrl.fk_root_rot0": np.asarray(rot0, np.float32).copy(),
           "ctrl.robot_quat": np.asarray(snap["ev._robot_root_quat_wxyz_buffer"], np.float32).copy()}
    for k, v in snap.items():
        if k.startswith("vr."):
            out["win." + k[3:]] = np.asarray(v).copy()
    out["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    out["clock_now"] = np.float64(meta["clock_now"])
    return out


def summary(snap: dict[str, np.ndarray], ran_motion_on_frame0: bool | None = None) -> dict[str, Any]:
    """What frame 0 started from (episodes.jsonl / exact-log info)."""
    meta = json.loads(str(snap["meta_json"]))
    if int(meta.get("version", 0)) == 1:
        meta = json.loads(str(from_node_snapshot(snap)["meta_json"]))
    W = meta["window"] or {}
    out = dict(version=meta["version"], controller="hmv2", clock_now=meta["clock_now"], policy_mode=meta["current_policy_mode"],
               policy_enabled=bool(meta["policy_enabled"]), seen_frames=W.get("seen_frames"), current_frame_index=W.get("prev_frame_idx"),
               queue_frame_index=snap["win.frame_idx_queue"].astype(int).tolist() if "win.frame_idx_queue" in snap else None)
    if ran_motion_on_frame0 is not None:
        out["cold_start"] = bool(ran_motion_on_frame0) and not (meta["current_policy_mode"] == "motion" and meta["policy_enabled"])
    return out


def pack(snap: dict[str, np.ndarray] | None, prefix: str = PREFIX) -> dict[str, np.ndarray]:
    return {} if snap is None else {prefix + k: v for k, v in snap.items()}


def unpack(arrays: dict[str, Any], prefix: str = PREFIX) -> dict[str, np.ndarray] | None:
    out = {k[len(prefix):]: np.asarray(v) for k, v in arrays.items() if isinstance(k, str) and k.startswith(prefix)}
    return out or None


# ---------------------------------------------------------------------------------------------------------- recorded VRState
class _Controller:
    """One controller of robo_orchard_pico_msg_ros2/VRState as the robot's node read it (recorded as holomotion.VRState.*)."""

    def __init__(self, s: dict, side: str) -> None:
        p = side[0]
        self.status = int(s.get(f"{p}_active", 1))
        self.a_button = bool(s.get("A", 0)) if side == "right" else False
        self.b_button = bool(s.get("B", 0)) if side == "right" else False
        self.x_button = bool(s.get("X", 0)) if side == "left" else False
        self.y_button = bool(s.get("Y", 0)) if side == "left" else False
        axis = s.get(f"{side}_axis", (0.0, 0.0))
        self.axis_x, self.axis_y = float(axis[0]), float(axis[1])
        self.trigger = float(s.get(f"{side}_trigger", 0.0))
        self.grip = float(s.get(f"{side}_grip", 0.0))
        self.axis_click = bool(s.get(f"{'L3' if side == 'left' else 'R3'}", 0))
        self.menu_button = bool(s.get(f"{side}_menu", 0))


class VRState:
    def __init__(self, sample: dict) -> None:
        self.left_controller = _Controller(sample, "left")
        self.right_controller = _Controller(sample, "right")
