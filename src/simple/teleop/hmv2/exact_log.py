"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Bit-exact episode log for sim teleop: everything MuJoCo integrates from, so an episode can be replayed to the last bit.

MuJoCo's documented contract: ``mj_step`` is a deterministic function of the model and the *integration state*
(``mjSTATE_INTEGRATION``: time, qpos, qvel, act, warm start, and the user inputs ctrl, qfrc_applied, xfrc_applied,
eq_active, mocap, userdata). So the log keeps

    state0      the full integration state right before the episode's first env.step
    ctrl        ctrl before every physics call (env.step makes 4 calls at 50 Hz, each mj_step at 200 Hz)
    rest        the other user inputs (applied forces: the object pseudo-gravity, the safety band; mocap, ...),
                stored only when they change
    nstep       mj_step count of each call
    physics     qpos/qvel/act after every env.step (mjSTATE_PHYSICS), the reference a replay is compared against
    action      the ActionCmd fields of every frame (target_q, kp, kd, hand targets, band) plus the band state before
                it, for replaying through env.step (the PD torques recomputed) instead of the raw ctrl
    model hash  sha256 of the compiled model (mj_saveModel bytes); a replay first checks it rebuilt the same model

Replay (simple.cli.replay_hmv2): rebuild the scene from the saved setup, check the model hash, mj_setState
state0, then set ctrl/rest and mj_step for every call and compare physics bit for bit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

S = mujoco.mjtState
INTEGRATION = int(S.mjSTATE_INTEGRATION)
PHYSICS = int(S.mjSTATE_PHYSICS)
REST = int(S.mjSTATE_USER) & ~int(S.mjSTATE_CTRL)        # qfrc/xfrc_applied, eq_active, mocap, userdata

LOG_VERSION = 1


def get_state(m, d, spec: int) -> np.ndarray:
    out = np.empty(mujoco.mj_stateSize(m, spec), dtype=np.float64)
    mujoco.mj_getState(m, d, out, spec)
    return out


def set_state(m, d, state: np.ndarray, spec: int) -> None:
    mujoco.mj_setState(m, d, np.ascontiguousarray(state, dtype=np.float64), spec)


def model_bytes(m) -> bytes:
    buf = np.empty(mujoco.mj_sizeModel(m), dtype=np.uint8)
    mujoco.mj_saveModel(m, None, buf)
    return buf.tobytes()


def model_sha256(m) -> str:
    return hashlib.sha256(model_bytes(m)).hexdigest()


def band_state(robot) -> np.ndarray:
    b = getattr(robot, "elastic_band", None)
    if b is None:
        return np.zeros(5)
    return np.array([float(b.length), float(bool(b.enable)), *np.asarray(b.point, dtype=np.float64)[:3]])


def restore_band(robot, v: np.ndarray) -> None:
    b = getattr(robot, "elastic_band", None)
    if b is not None:
        b.length, b.enable = float(v[0]), bool(v[1] > 0.5)
        b.point = np.asarray(v[2:5], dtype=np.float64).copy()


class ExactLog:
    """Hooks the env's MuJoCo engine and records the current episode."""

    def __init__(self, sonic_env) -> None:
        self.env = sonic_env
        self.eng = sonic_env.mujoco
        self._orig_step = self.eng.step
        self.eng.step = self._step                        # instance attribute: env.step's 4 calls land here
        self._calls: list[tuple[np.ndarray, np.ndarray, int]] = []
        self._pre: dict[str, Any] | None = None
        self.recording = False
        self._prepared: tuple[Any, str] | None = None     # (the model object, its hash) taken by prepare(), off the control loop
        self._clear()

    # ------------------------------------------------------------------ hooks
    def _step(self, *args, **kwargs):
        m, d = self.eng.mjModel, self.eng.mjData
        t0 = float(d.time)
        ctrl, rest = d.ctrl.copy(), get_state(m, d, REST)
        out = self._orig_step(*args, **kwargs)
        self._calls.append((ctrl, rest, int(round((float(d.time) - t0) / m.opt.timestep))))
        return out

    def before_step(self) -> None:
        """Call right before env.step: the state an episode starting at this step starts from."""
        m, d = self.eng.mjModel, self.eng.mjData
        self._calls = []
        self._pre = dict(state=get_state(m, d, INTEGRATION), render_step=int(self.eng.render_step),
                         band=band_state(self.env.task.robot))

    # ------------------------------------------------------------------ episode
    def _clear(self) -> None:
        self.recording = False
        self.state0 = None
        self.render_step0 = 0
        self.ctrl, self.nstep, self.frame_calls = [], [], []
        self.rest_idx, self.rest_val = [], []
        self.reset_idx, self.reset_val = [], []                  # 2026-10-23: frames whose start state was set from outside (chunked replays)
        self.physics, self.time = [], []
        self.act = {k: [] for k in ("target_q", "kp", "kd", "left_hand_q", "right_hand_q", "band", "band_state")}
        self._last_rest = None
        self.model_sha = ""
        self.model_sha_at = ""

    def prepare(self) -> str:
        """Hash the compiled model NOW, away from the control loop: call it whenever the scene has been (re)built and the robot
        placed, before a recording can start. start() then only takes the stored hash.

        2026-11-15: start() used to serialize and hash the model itself, on the control thread, in the tick that records frame 0.
        The kitchen model is 254 MB: 158 ms every time, so the step after frame 0 came 174-861 ms late in all 107 episodes of the
        50 Hz A1 and A2 sets, while the headset kept streaming -- the next reference frame was 0.18-0.86 s of operator motion
        further on but sat one 20 ms slot after the first. save() hashes again and compares, so a model that changed in between
        is still caught (and then the hash of the model as saved is the one recorded)."""
        m = self.eng.mjModel
        self._prepared = (m, model_sha256(m))             # the object itself is kept: `is` cannot be fooled by a recycled id
        return self._prepared[1]

    def start(self) -> None:
        """The frame being added next is the episode's first: its pre-step state is the start state."""
        assert self._pre is not None, "before_step() was not called"
        self._clear()
        self.recording = True
        self.state0 = self._pre["state"].copy()
        self.render_step0 = self._pre["render_step"]
        m = self.eng.mjModel
        if self._prepared is not None and self._prepared[0] is m:
            self.model_sha, self.model_sha_at = self._prepared[1], "setup"     # nothing to compute here (prepare())
        else:                                               # no prepare() for this model: as before, 158 ms of the kitchen model on this tick
            self.model_sha, self.model_sha_at = model_sha256(m), "record start"

    def add_frame(self, action) -> None:
        if not self.recording:
            return
        m, d = self.eng.mjModel, self.eng.mjData
        n_before = len(self.ctrl)
        for ctrl, rest, n in self._calls:
            if self._last_rest is None or not np.array_equal(rest, self._last_rest):
                self.rest_idx.append(len(self.ctrl))
                self.rest_val.append(rest)
                self._last_rest = rest
            self.ctrl.append(ctrl)
            self.nstep.append(n)
        self.frame_calls.append(len(self.ctrl) - n_before)
        self.physics.append(get_state(m, d, PHYSICS))
        self.time.append(float(d.time))
        for k in ("target_q", "kp", "kd", "left_hand_q", "right_hand_q"):
            self.act[k].append(np.asarray(action[k], dtype=np.float64))
        self.act["band"].append(bool(action["apply_elastic_band"]))
        self.act["band_state"].append(self._pre["band"])

    def note_reset(self) -> None:
        """Call after setting the simulator state by hand, right before the next frame's before_step(): the replay restores
        this PHYSICS state at the start of that frame (reset_idx / reset_val), so chunked re-records replay bit for bit."""
        if not self.recording:
            return
        m, d = self.eng.mjModel, self.eng.mjData
        self.reset_idx.append(len(self.physics)); self.reset_val.append(get_state(m, d, PHYSICS))

    def discard(self) -> None:
        self._clear()

    def save(self, path: Path, setup: dict[str, Any], meta: dict[str, Any], save_model: bool = True,
             extra: dict[str, np.ndarray] | None = None) -> Path:
        """Write episode_XXXXXX.npz (and the compiled model, .mjb) next to the dataset. ``extra``: more named arrays to
        store with it (the controller's start-of-frame-0 state, controller.pack)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        m = self.eng.mjModel
        sha_note = dict(model_sha256_taken=self.model_sha_at or "record start")
        if self.model_sha_at == "setup":                    # hashed when the scene was set up: confirm now, away from the control loop, that
            now = model_sha256(m)                           # the model the frames ran on is still that one
            if now == self.model_sha:
                sha_note["model_sha256_taken"] = "scene setup, confirmed at save"
            else:
                print(f"[ExactLog] WARNING: the compiled model changed between the scene setup and the end of this recording "
                      f"({self.model_sha[:12]} -> {now[:12]}); the hash of the model as saved is recorded", flush=True)
                sha_note = dict(model_sha256_taken="save (differs from the scene setup's)", model_sha256_at_setup=self.model_sha)
                self.model_sha = now
        info = dict(version=LOG_VERSION, mujoco=mujoco.__version__, model_sha256=self.model_sha, **sha_note, timestep=float(m.opt.timestep),
                    frames=len(self.physics), calls=len(self.ctrl), sizes=dict(nq=m.nq, nv=m.nv, nu=m.nu, na=m.na, nbody=m.nbody),
                    **meta)
        arrays = dict(
            state0=self.state0, render_step0=np.int64(self.render_step0),
            ctrl=np.asarray(self.ctrl, dtype=np.float64), nstep=np.asarray(self.nstep, dtype=np.int32),
            frame_calls=np.asarray(self.frame_calls, dtype=np.int32),
            rest_idx=np.asarray(self.rest_idx, dtype=np.int64), rest_val=np.asarray(self.rest_val, dtype=np.float64),
            reset_idx=np.asarray(self.reset_idx, dtype=np.int64),
            reset_val=(np.asarray(self.reset_val, dtype=np.float64).reshape(len(self.reset_idx), -1) if self.reset_idx else np.zeros((0, 0))),   # an episode without object resets (2026-10-26, kitchen)
            physics=np.asarray(self.physics, dtype=np.float64), time=np.asarray(self.time, dtype=np.float64),
            setup_json=np.array(json.dumps(setup, sort_keys=True)), info_json=np.array(json.dumps(info, sort_keys=True)),
            **{f"action_{k}": np.asarray(v) for k, v in self.act.items()},
        )
        for k, v in (extra or {}).items():
            arrays[k] = np.asarray(v)
        np.savez_compressed(path, **arrays)
        if save_model:
            mujoco.mj_saveModel(m, str(path.with_suffix(".mjb")), None)
        self._clear()
        return path


def load(path: Path) -> dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files}
    out["setup"] = json.loads(str(out.pop("setup_json")))
    out["info"] = json.loads(str(out.pop("info_json")))
    return out


def replay_physics(m, d, log: dict[str, Any], on_frame=None, on_frame_start=None) -> dict[str, Any]:
    """Replay the raw inputs from state0; compare every frame's physics state bit for bit.
    on_frame_start(t) runs before frame t's physics calls, on the state the recording's frame t was sampled from
    (observation.state, the images, the tactile pads); on_frame(t) after them."""
    set_state(m, d, log["state0"], INTEGRATION)
    mujoco.mj_forward(m, d)                                # derived quantities only; the integration state is untouched
    rest_at = {int(i): v for i, v in zip(log["rest_idx"], log["rest_val"])}
    reset_at = {int(i): v for i, v in zip(log["reset_idx"], log["reset_val"])} if "reset_idx" in log and len(log["reset_idx"]) else {}
    ctrl, nstep, phys = log["ctrl"], log["nstep"], log["physics"]
    call, first_bad, max_diff = 0, None, 0.0
    for t, n_calls in enumerate(log["frame_calls"]):
        if t in reset_at:                                      # chunked re-record: the frame started from a state set by hand
            set_state(m, d, reset_at[t], PHYSICS)
            mujoco.mj_forward(m, d)
        if on_frame_start is not None:
            on_frame_start(t)
        for _ in range(int(n_calls)):
            if call in rest_at:
                set_state(m, d, rest_at[call], REST)
            d.ctrl[:] = ctrl[call]
            mujoco.mj_step(m, d, nstep=int(nstep[call]))
            call += 1
        got = get_state(m, d, PHYSICS)
        if got.tobytes() != phys[t].tobytes():
            max_diff = max(max_diff, float(np.max(np.abs(got - phys[t]))))
            if first_bad is None:
                first_bad = t
        if on_frame is not None:
            on_frame(t)
    frames = len(log["frame_calls"])
    return dict(frames=frames, exact=first_bad is None, first_mismatch=first_bad, max_abs_diff=max_diff)
