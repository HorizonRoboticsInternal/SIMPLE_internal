"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

HoloMotion V2 model_10000 teleoperation agent (run in MuJoCo).

    PICO headset + controllers
      -> reference publisher (hmv2/publisher.py, holomotion_teleop env): body -> SMPL -> GMR -> obs65,
         controller sample -> pico_ctrl                                              [ZMQ, tcp://*:6001]
      -> HMV2Agent
           main states (as the robot's main node): WAIT -> MOVE_TO_DEFAULT -> POLICY, ZERO_TORQUE, E-STOP
           controller (hmv2/controller.py): buttons and modes, the 6-frame reference window, the heading alignment
           model_10000 (hmv2/v2_body.py): the 29 body joint targets
           hands: the grip / trigger poses (Revo 2: grip_poses.json; Dex3: the HoloMotion grip table)
      -> ActionCmd("holomotion") -> G1Sonic PD torques with model_10000's own kps / kds

Buttons: A = walking mode (the controller on, model_10000 standing), Y = motion tracking, B = nothing (free for the PICO
app's view toggle). Sim-only actions (recording, reset) are read by the CLI and use combos the controller never sees: while
the left menu button is held, no button reaches it.
"""

from __future__ import annotations

import os
import math
import time

import numpy as np

from simple.core.action import ActionCmd
from simple.robots.g1_sonic import G1Sonic
from simple.teleop.hmv2 import DEFAULT_REFERENCE_URI, DEX3_NATURAL_TO_MJCF, ROBOT_CONFIG, ensure_vendor_path, robot_yaml  # noqa: F401
from simple.teleop.hmv2 import controller as CT
from simple.teleop.hmv2.wire import ReferenceSubscriber

from .sonic_wbc_agent import SonicWbcAgent

MOVE_TO_DEFAULT_SEC = 3.0          # main_node.cpp duration_
QUICK_SETTLE_SEC = 0.5             # quick start: walking policy on for this long before switching to motion tracking
QUICK_HOLD_ARM_KP = 150.0          # quick_start(hold_pose): the arms kept at the placed pose under this PD stiffness in place of the walking
                                   # policy's arm actions during the ~0.3 s of walking mode before motion tracking takes the pose (sim only, 2026-11-03)
QUICK_HOLD_FILL = 12               # reference frames carrying the held pose fed before motion tracking is switched on (the window is 6)
QUICK_HOLD_LIVE_S = 0.5            # a held start hands over to the operator only while the headset's body frames are this fresh
QUICK_HOLD_FADE_S = 0.5            # the hand-over from the held pose to the operator's own pose after their motion button
# quick start before the PICO is connected: a controller sample with nothing pressed, to switch the walking policy on
NEUTRAL_PICO_SAMPLE = dict(A=0, B=0, X=0, Y=0, L3=0, R3=0, left_menu=0, right_menu=0, button_bits=0,
                           left_axis=[0.0, 0.0], right_axis=[0.0, 0.0], left_trigger=0.0, right_trigger=0.0,
                           left_grip=0.0, right_grip=0.0)
ESTOP_DAMPING_SEC = 2.0            # main_node.cpp emergency_damping_duration_
PICO_TIMEOUT_SEC = 0.5             # the adapter's control_timeout_sec


RAW_PICO_NAMES = ["left_x", "left_y", "right_x", "right_y", "left_grip", "right_grip", "left_trigger", "right_trigger",
                  "button_bits", "l_active", "r_active", "left_menu"]          # holomotion.pico column layout


VRSTATE_FIELDS = ["status", "a_button", "b_button", "x_button", "y_button", "axis_x", "axis_y", "trigger", "grip", "axis_click", "menu_button"]


def vrstate_vectors(fed: dict | None) -> dict:
    """robo_orchard_pico_msg_ros2/VRState as the controller receives it: left_controller / right_controller fields
    (VRSTATE_FIELDS order); NaN when nothing was fed this tick."""
    if fed is None:
        return {k: np.full(len(VRSTATE_FIELDS), np.nan, dtype=np.float32) for k in ("left_controller", "right_controller")}
    vr = CT.VRState(fed)
    return {k: np.array([float(getattr(getattr(vr, k), f)) for f in VRSTATE_FIELDS], dtype=np.float32) for k in ("left_controller", "right_controller")}


def raw_pico_vector(s: dict | None) -> np.ndarray:
    """The controller sample of a tick as a fixed 12-vector (NaN when no sample was available)."""
    if not s:
        return np.full(len(RAW_PICO_NAMES), np.nan, dtype=np.float32)
    la, ra = s.get("left_axis", (0.0, 0.0)), s.get("right_axis", (0.0, 0.0))
    return np.array([la[0], la[1], ra[0], ra[1], s.get("left_grip", 0.0), s.get("right_grip", 0.0), s.get("left_trigger", 0.0),
                     s.get("right_trigger", 0.0), int(s.get("button_bits", 0)), int(bool(s.get("l_active", 0))),
                     int(bool(s.get("r_active", 0))), int(bool(s.get("left_menu", 0)))], dtype=np.float32)



def _quat_yaw(q) -> float:
    """Yaw of a wxyz quaternion."""
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_mul(a, b) -> np.ndarray:
    """wxyz quaternion product a * b."""
    aw, ax, ay, az = (float(v) for v in a); bw, bx, by, bz = (float(v) for v in b)
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], dtype=np.float32)


class HMV2Agent(SonicWbcAgent):
    def __init__(
        self,
        robot: G1Sonic,
        *,
        reference_uri: str = DEFAULT_REFERENCE_URI,
        auto_stand: bool = False,
        enable_pico_stream: bool = True,
        stream_view: str = "single",
        stream_port: int = 13579,
        quiet: bool = False,
        hand_source: str = "grip",
        hand_sides=("left", "right"),
        hand_calib_dir: str = "",
        hand_min_conf: float = 0.0,
        hand_smooth_hz: float = 10.0,
        hand_pinch_blend: bool = True,
        hand_calib: dict | None = None,
        reference_feed: str = "stream",
        reference_delay_ms: float = 30.0,
        reference_clock: str = "arrival",
        v2_model_dir: str = "",
    ) -> None:
        super().__init__(robot)
        # HoloMotion V2 model_10000 drives the 29 body joints (teleop/hmv2/v2_body.py); the controller (teleop/hmv2/controller.py)
        # keeps its reference window: the current frame + 5 future = 6 x 65, so the robot follows a fed frame 100 ms later.
        self.body_policy = "v2"
        self.ref_rows = CT.ROWS
        self._v2 = None
        self._v2_model_dir = v2_model_dir
        self._v2_io = None
        self.v2_hold = None
        # 2026-11-13: --reference-feed step = ONE reference frame per policy step, sampled from the publisher's ~70 Hz stream by
        # holodeploy's rule (teleop/hmv2/ref_resample.py), so the 6 x 65 window holds 6 consecutive 20 ms steps.
        # "stream" (default here: replays and the campaign runners feed recorded frames as they were fed) = every received frame
        # shifts the window, as all recordings before this date.
        if reference_feed not in ("stream", "step"):
            raise ValueError(f"reference_feed is 'stream' or 'step', got {reference_feed!r}")
        self.reference_feed = reference_feed
        self.reference_delay_ms = float(reference_delay_ms)
        self.reference_clock = reference_clock                 # step feed: arrival (holodeploy: frame number against arrival time) | stamp (the poses' own time stamps)
        self._resampler = None
        self._resample_info = None
        self.step_time = None                                  # --pace even: the loop sets this step's scheduled time; None = sample at the poll time
        if reference_feed == "step":
            from simple.teleop.hmv2.ref_resample import StepResampler
            self._resampler = StepResampler(delay_ms=self.reference_delay_ms, clock=reference_clock)
        # 2026-11-03: --hand-source skeleton = the headset's hand tracking drives the Revo 2 fingers (hand_skeleton.py) instead of
        # the grip / trigger poses; the controllers may sleep, so pico() serves a neutral sample while hands arrive, and
        # pico_overlay (pico_keys.PicoKeys) lays the keyboard's buttons / the auto cycle's presses over it
        if hand_source not in ("grip", "skeleton"):
            raise ValueError(f"hand_source is 'grip' or 'skeleton', got {hand_source!r}")
        self.hand_source = hand_source
        self.pico_overlay = None
        self._skel = {}
        self.hand_meta = None
        if hand_source == "skeleton":
            from simple.teleop.hmv2.hand_skeleton import build_hands
            self._skel = build_hands(tuple(hand_sides), hand_calib_dir, hand_min_conf, hand_smooth_hz, hand_pinch_blend, calib=hand_calib)
            from simple.teleop.hmv2.hand_skeleton import hands_meta
            self.hand_meta = hands_meta(self._skel, hand_min_conf, hand_smooth_hz, hand_pinch_blend)
        ensure_vendor_path()
        from holomotion_teleop_ros2.pico_dex3_gripper import target_q_for_grip
        self._grip_q = target_q_for_grip

        self.episodes_saved = 0
        self.num_episodes = 100
        self.image_publish_process = None
        self.sim_dt = float(self.robot.sonic_config["SIMULATE_DT"])
        self._control_dt = 4 * self.sim_dt
        self.auto_stand = bool(auto_stand)
        self.button_map = "sim"
        self.motion_button = "Y"                                  # the button that switches to motion tracking

        from simple.teleop.hmv2.v2_body import V2Body
        self._v2 = V2Body(None, self._v2_model_dir or None)
        self.sub = ReferenceSubscriber(reference_uri)
        self.reference_uri = reference_uri

        # robot (real / motor) order <-> SIMPLE MJCF order, by name
        y = robot_yaml()
        real = list(y["complete_dof_order"])                    # the robot's (motor) joint order
        mjcf = list(self.robot.joint_names[:len(real)])
        missing = sorted(set(real) - set(mjcf))
        assert not missing, f"G1 model lacks joints the policy drives: {missing}"
        self.real_to_mjcf = np.array([real.index(n) for n in mjcf], dtype=np.int64)       # mjcf[i] = real[map[i]]
        self.mjcf_to_real = np.array([mjcf.index(n) for n in real], dtype=np.int64)       # real[i] = mjcf[map[i]]
        self.default_real = np.array([float(y["default_joint_angles"][n]) for n in real], dtype=np.float32)
        order = list(y.get("complete_dof_order", real))
        self.mtd_kp_real = np.array([float(y["kp"][order.index(n)]) for n in real], dtype=np.float32)
        self.mtd_kd_real = np.array([float(y["kd"][order.index(n)]) for n in real], dtype=np.float32)
        self._arm_real_idx = np.array([i for i, n in enumerate(real) if any(k in n for k in ("shoulder", "elbow", "wrist"))], dtype=np.int64)
        self._real_names = list(real)
        self._v2.bind_real(list(real))
        t0 = time.monotonic()
        self.ctrl = CT.V2Controller(real, self._v2.default_real, self._v2.kp_real, self._v2.kd_real)
        print(f"[HoloMotion V2] controller ready: buttons, reference window {self.ref_rows} x 65 (the robot follows the fed reference "
              f"{20 * (self.ref_rows - 1)} ms later) and heading alignment", flush=True)
        if True:
            for _ in range(3):                                 # the session's first runs are slow: not inside a control step
                self._v2.step(np.r_[self._v2.default_real, np.zeros(29), [1.0, 0.0, 0.0, 0.0], np.zeros(3)],
                              np.tile(np.r_[self._v2.default_real, np.zeros(29), [0.0, 0.0, 0.79], [1.0, 0.0, 0.0, 0.0]], (self.ref_rows, 1)), [1.0, 0.0, 0.0, 0.0])
            self._v2.reset(); self._v2.ms.clear(); self._v2.steps = 0
            print(f"[HoloMotion V2] body controller {self._v2.onnx.name} (sha256 {self._v2.sha256[:12]}...) warmed up in {time.monotonic() - t0:.1f} s: "
                  f"the ONLY model -- it keeps the start pose, then tracks you after {self.motion_button} ({', '.join(self._v2.policy.sess.get_providers())})", flush=True)
        self._arm_pin = None                                   # quick_start(pin_real_idx): joints kept pinned through the held start (A3's holding arm)
        ref_names = list(y.get("complete_dof_order", real))                                # the reference frames' joint order (publisher)
        self._real_to_ref = np.array([real.index(n) for n in ref_names], dtype=np.int64)  # ref[i] = real[map[i]]

        # Elastic band / reset (same conventions as the other SIMPLE teleop agents)
        self._dropping = False
        self._drop_rate = 0.15
        self._reset_requested = False

        self._streaming = None
        self._frame_buffer = None
        self.stream_view = stream_view                   # single | mono | stereo, see compose_stream_frame
        self.stream_status: list[tuple[str, tuple[int, int, int]]] = []   # overlay lines (text, BGR), set by the CLI
        if enable_pico_stream:
            from simple.teleop.pico.streaming import FrameBuffer
            self._frame_buffer = FrameBuffer()
            self._init_pico_streamer(stream_port)
        self.reset_policy()

    # ------------------------------------------------------------------ headset stream
    def _init_pico_streamer(self, port: int) -> None:
        """The XRoboToolkit video channel (as HoloMotionPicoAgent's, with the port as a parameter): the app sends
        OPEN_CAMERA to this port with where to send the H.264 stream; frames come from update_render_caches."""
        from simple.teleop.pico.streaming import StreamingThread
        from simple.teleop.pico.tcp_server import TCPControlServer
        from simple.teleop.pico.tcp_video_sender import TCPVideoSender
        tcp_server = TCPControlServer(f"0.0.0.0:{int(port)}")

        def on_open_camera(req):
            print(f"[HoloMotion V2] OPEN_CAMERA: {req}")
            if self._streaming and self._streaming.is_running():
                return
            ip, cport = req.get("ip"), req.get("port")
            if not ip or not cport:
                print("[HoloMotion V2] OPEN_CAMERA without ip/port: cannot stream")
                return
            fps = req.get("fps") or 60
            try:
                sender = TCPVideoSender(ip=ip, port=cport, width=req.get("width") or 2560, height=req.get("height") or 720,
                                        fps=fps, bitrate=int(os.environ.get("HOLOMOTION_STREAM_BITRATE", req.get("bitrate") or 4_000_000)),   # the app asks for 4 Mbps; the env overrides (Wi-Fi)
                                        hevc=bool(req.get("enableMvHevc")))
            except ConnectionRefusedError:
                print(f"[HoloMotion V2] connection refused by {ip}:{cport}")
                return
            self._streaming = StreamingThread(frame_buffer=self._frame_buffer, fps=fps, publishers=[sender],
                                              on_ended=lambda: tcp_server.close_client())
            self._streaming.start()

        def on_close_camera():
            print("[HoloMotion V2] CLOSE_CAMERA")
            if self._streaming:
                self._streaming.stop()
                self._streaming = None
            tcp_server.close_client()

        tcp_server.on_open_camera = on_open_camera
        tcp_server.on_close_camera = on_close_camera
        tcp_server.start()
        self._tcp_server = tcp_server

    @property
    def streaming(self) -> bool:
        """The headset is connected and receiving the camera stream."""
        return self._streaming is not None and self._streaming.is_running()

    def update_render_caches(self, observation: dict):
        if self._streaming is not None and self._streaming.is_running():
            frame = compose_stream_frame(observation.get("head_stereo_left"), observation.get("head_stereo_right"),
                                         self.stream_status, self.stream_view)
            if frame is not None:
                self._frame_buffer.put(frame)
        return observation

    # ------------------------------------------------------------------ hands
    def _is_revo2(self) -> bool:
        """G1SonicRevo2 (11 hand joints): the same PICO grip bit picks the Revo 2 open / closed pose
        (simple.robots.g1_sonic_revo2, data/robots/g1_rot0_teleop_revo2/grip_poses.json) instead of the Dex3 poses."""
        return int(getattr(self.robot, "num_hand_dof", 7)) == 11

    def _hand_open(self) -> np.ndarray:
        if self._is_revo2():
            from simple.robots.g1_sonic_revo2 import OPEN_Q
            return np.asarray(OPEN_Q, dtype=np.float32).copy()
        return np.zeros(7, dtype=np.float32)

    def _hand_target(self, side: str, grip: float, trigger: float = 0.0) -> np.ndarray:
        if self._is_revo2():                                   # each button's pose is BUTTON_POSE (grip_poses.json "buttons"); 2026-11-11 kitchen set: side (grip) -> thumb-only close, trigger -> closed
            from simple.robots.g1_sonic_revo2 import revo2_targets
            return revo2_targets(grip, trigger=trigger)
        return np.asarray(self._grip_q(side=side, status=1, grip=grip), dtype=np.float32)[DEX3_NATURAL_TO_MJCF]

    # ------------------------------------------------------------------ state
    def reset_policy(self) -> None:
        """A fresh start, as after re-launching the robot stack: runtime state, obs history, VR queue, KV cache
        (controller.fresh_start; the replay's restore starts from it too)."""
        n = self.ctrl
        n.fresh_start()
        n.set_robot_state("ZERO_TORQUE")
        self.main_state = "WAIT"
        self._state_t0 = time.monotonic()
        self._mtd_from = None
        self._hold_real = None
        self._arm_hold = None
        self._arm_pin = None
        self._pose_hold = None
        self._leg_hold = None
        self.hold_legs = False
        self._ref_shift = None
        self._handover_started = False
        self._handover_blocked_t = 0.0
        self._last_bits = 0
        self._dropping = False
        self._reset_time = time.monotonic()
        self._left_hand = self._hand_open()
        self._right_hand = self._hand_open()
        self._last = {}
        self._quick = None
        self._quick_ready = False
        self._quick_engaged = False
        self.quick_engaged_at = 0
        if getattr(self, "_v2", None) is not None:
            self._v2.reset()
        self._v2_io = None

    # ------------------------------------------------------------------ quick start
    def arm_real_idx(self, side: str) -> np.ndarray:
        """The seven arm joints of one side as indices into the real joint order (quick_start's pin_real_idx)."""
        return np.array([i for i, n in enumerate(self._real_names) if n.startswith(f"{side}_") and any(k in n for k in ("shoulder", "elbow", "wrist"))], dtype=np.int64)

    def ref_from_real(self, q_real: np.ndarray) -> np.ndarray:
        """29 joints from the real joint order into the reference frames' order."""
        return np.asarray(q_real)[self._real_to_ref]

    def quick_start(self, hold_real: np.ndarray | None = None, auto_motion: bool = False, hold_pose: bool = False, pin_real_idx=None,
                    hold_ref: np.ndarray | None = None, pin_ff_real: np.ndarray | None = None, hold_legs: bool = False,
                    v2_hold: str = "placed") -> None:
        """Skip the leash and the stand-up: the robot is already standing on the floor (the CLI placed it, band off).
        Enters MOVE_TO_DEFAULT at the default pose and presses A (walking policy) for the operator, through the same path
        as the real button; the operator switches to motion tracking (Y) when ready. auto_motion: also press the
        motion-tracking button QUICK_SETTLE_SEC later. quick_ready turns True when the quick start is done (walking on
        and the controllers there; with auto_motion, motion tracking on). hold_real: the (randomized) pose the robot was
        placed in, held until A (default: the policy's default pose).
        hold_pose (2026-11-03, the A2 start -- the robot must not touch anything at the beginning): the placed pose is kept
        until the operator takes over. The walking policy would pull the arms to its own default and sink the stance (arms
        reaching over the worktop went through it within 0.1 s), and neither a PD hold nor the walking policy with the arms
        pinned stands up (both fell within 2-6 s). So: the walking policy for QUICK_HOLD_FILL frames with the arms pinned at
        the placed targets (QUICK_HOLD_ARM_KP), while the reference frames fed to the controller carry the placed joints (root as
        received); then motion tracking is switched on by the quick start itself and the motion policy holds the pose on its
        own balance. The operator's motion button (or the auto cycle's) starts a QUICK_HOLD_FADE_S hand-over from the held
        joints to the received ones; then the operator is in control. The frames are logged as fed and the arm pin is in
        agent_state (arm_hold), so a replay reproduces the hold from a frame 0 inside it. No body frame from the headset
        in a tick: the hold feeds its own (held joints, frozen root), so the robot stands whether or not the headset streams
        (11-04 12:22 live: body tracking at 0 Hz; the hold used to give up after 1 s into walking mode at the counter, and the
        robot toppled); the hand-over waits until body frames are QUICK_HOLD_LIVE_S fresh.
        pin_real_idx (2026-11-05, A3's level hold: the plate carried as in A2 ep41 with the arm raised ahead): these joints stay
        pinned at the placed targets (QUICK_HOLD_ARM_KP) THROUGH the motion-tracking hold -- the teleop's arm PD is 14 N m/rad and
        the motion policy holds a loaded arm 5-10 deg below its reference, which tips the held plate --, then fade to the policy's
        own targets and gains over the QUICK_HOLD_FADE_S hand-over. In agent_state as arm_pin.
        pin_ff_real (2026-11-15, A3 from the 50 Hz A2 ends): what to add to the pinned joints' targets (real order) so that the pin's
        spring carries the arm and the plate at the placed pose: load torque / QUICK_HOLD_ARM_KP. Without it the pinned arm sagged
        0.06 rad at the shoulder and the plate hung 6 cm lower than recorded (10 of 51 starts within 1 cm of the worktop). Part of
        arm_hold from then on (agent_state), so a replay needs nothing more.
        hold_ref (2026-11-13, A2 from the 50 Hz A1 ends): the joints the held frames carry, in the reference frames' order, when
        they are not the placed ones. The placed pose is where the robot STOOD in the recording; told to hold exactly that, the
        motion policy stands lower again (knees ~0.25 rad more bent than their reference, as in every recording), sinks 1 cm and
        creeps 2-3 cm forward: 2 of 56 held starts touched the worktop at the hand-over and 26 were within 1 cm. Fed the
        reference of that recorded frame instead, the policy reproduces the stance the robot was placed in.
        hold_legs (2026-11-16, A5: the right foot on the bin pedal; opt-in, KITCHEN_HOLD_LEGS=1): the hand-over gives the operator
        the waist and the arms only. The twelve leg joints and the root of every fed frame stay the held start's, during the
        hand-over and after it. In the 50 episodes of a5_50hz_v2 the operator's own feet stood 3-18 cm from where the held stance
        had the robot's (nobody can see their feet against the robot's), so the hand-over dragged the foot across the pedal: the
        heel lifted, the policy started stepping on the spot (right knee 3-5 deg rms at 3 Hz in 13 of 50) or the toes slipped
        past the plate's edge and the plate went through the shoe (25 of 50)."""
        v2_root = None
        if self._v2 is not None:                               # only model_10000: there is no walking model to stand on, so EVERY quick start
            if hold_real is None:                              # keeps the pose the robot was placed in (the default pose when none is given)
                hold_real = self.default_real.copy()           # under model_10000 until the operator's motion button
            hold_pose = True
        if self._v2 is not None and hold_pose and hold_real is not None:
            # 2026-12-05: what the held frames tell model_10000 to keep (v2_hold; HOLOMOTION_V2_HOLD overrides):
            #   placed  the joints the robot was placed in, with the pelvis height and lean it was placed with
            #   ref     the recorded reference of that frame (hold_ref); upright root at the placed height
            #   mix     ref, but the pinned (plate-holding) arm as placed, so the model sees no arm error it cannot correct
            mode = os.environ.get("HOLOMOTION_V2_HOLD") or v2_hold
            if mode not in ("placed", "ref", "mix"):
                raise ValueError(f"v2_hold is placed, ref or mix, got {mode!r}")
            if mode == "placed" or hold_ref is None:
                hold_ref, v2_root, mode = None, "placed", "placed"
            else:
                v2_root = "upright"
                if mode == "mix" and pin_real_idx is not None and len(pin_real_idx):
                    in_real = np.zeros(len(self._real_names), dtype=bool); in_real[np.asarray(pin_real_idx, dtype=np.int64)] = True
                    hold_ref = np.asarray(hold_ref, dtype=np.float32).copy()
                    hold_ref[in_real[self._real_to_ref]] = np.asarray(hold_real, dtype=np.float32)[self._real_to_ref][in_real[self._real_to_ref]]
            self.v2_hold = mode
        self._quick = dict(phase="stand", ticks=0, calls=0, warned=False, engaged=False, auto_motion=bool(auto_motion),
                           hold=None if hold_real is None else np.asarray(hold_real, dtype=np.float32).copy(),
                           hold_pose=bool(hold_pose and hold_real is not None), last_motion=0, ready_told=False)
        self._arm_hold = np.asarray(hold_real, dtype=np.float32).copy() if (hold_pose and hold_real is not None) else None
        self._arm_pin = np.asarray(pin_real_idx, dtype=np.int64).copy() if (self._arm_hold is not None and pin_real_idx is not None and len(pin_real_idx)) else None
        if self._arm_pin is not None and pin_ff_real is not None:  # the pinned joints' targets raised by load / stiffness, so the pin holds the placed pose itself
            self._arm_hold[self._arm_pin] += np.asarray(pin_ff_real, dtype=np.float32)[self._arm_pin]
        self._pose_hold = (dict(q=(np.asarray(hold_real, dtype=np.float32)[self._real_to_ref] if hold_ref is None else np.asarray(hold_ref, dtype=np.float32)).copy(),
                                fed=0, fade_t0=None, root=None, synth=0, legs=bool(hold_legs), v2_mode=v2_root)
                           if (hold_pose and hold_real is not None) else None)
        self._leg_hold = None
        self.hold_legs = bool(hold_legs and self._pose_hold is not None)
        self._ref_shift = None
        self._quick_ready = False
        self._quick_engaged = False
        self.quick_engaged_at = 0

    @property
    def quick_ready(self) -> bool:
        """True once per quick start, when motion tracking has taken over."""
        if self._quick_ready:
            self._quick_ready = False
            return True
        return False

    @property
    def quick_engaged(self) -> bool:
        """True once per quick start, on the first step the PICO controllers are there (the robot still in its start
        pose): the moment an episode that must begin from the start pose starts recording."""
        if self._quick_engaged:
            self._quick_engaged = False
            return True
        return False

    @property
    def quick_active(self) -> bool:
        return self._quick is not None

    @property
    def handover_started(self) -> bool:
        """True once, on the tick a held start's hand-over to the operator begins (the recording's cue in place of the raw button)."""
        if self._handover_started:
            self._handover_started = False
            return True
        return False

    @property
    def handover_blocked(self) -> bool:
        """The operator's motion button was refused within the last 2 s because the headset streams no body frames."""
        return time.monotonic() - self._handover_blocked_t < 2.0

    @property
    def quick_holding(self) -> bool:
        """The placed start pose is still held (quick_start hold_pose: arms pinned, or motion tracking on the held frames)."""
        return self._arm_hold is not None or self._pose_hold is not None

    def _v2_hold_root(self, H: dict, base) -> None:
        """The held frames' root carries the pelvis height and lean the robot was placed with (its heading stays the
        received one). model_10000 is given the reference height and all 14 link poses against the reference root: an upright root
        at the operator's own height over the placed joints would describe another posture than the one to keep."""
        b = np.asarray(base, dtype=np.float32)
        H["root"][2] = b[2]
        if H.get("v2_mode") == "placed":
            yr = _quat_yaw(b[3:7])
            tilt = _quat_mul(np.array([math.cos(yr / 2), 0.0, 0.0, -math.sin(yr / 2)], dtype=np.float32), b[3:7])   # the pelvis orientation without its heading
            H["root"][3:7] = _quat_mul(H["root"][3:7], tilt)
        H["v2_root"] = True

    def _held_frames(self, frames: list, base=None) -> list:
        """quick_start(hold_pose): this tick's reference frames with the held pose as their joints and the root frozen at the first
        received root, upright (its heading only; index and stamp as received), so the robot neither moves nor leans after the
        operator before the hand-over.
        After the operator's motion button a QUICK_HOLD_FADE_S blend from the held joints to the received ones, and from then on
        the received root is re-based onto the frozen one (position and heading offset at the hand-over removed: _ref_shift), so
        the controller sees a continuous root and keeps its yaw alignment; then the hold ends and the frames pass through the shift."""
        H = self._pose_hold
        k = len(H["q"])
        if not frames and H["fade_t0"] is None:                # no body frame from the headset this tick: the hold makes its own, so the
            if H["root"] is None:                              # robot stands whether or not the headset streams (11-04 12:22 live: body
                H["root"] = np.array([0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)   # tracking at 0 Hz -> the hold gave up -> walking
                if self._v2 is not None and base is not None:
                    self._v2_hold_root(H, base)
            H["synth"] += 1                                    # mode at the counter -> the robot toppled)
            obs = np.concatenate([H["q"], np.zeros(k, dtype=np.float32), H["root"]]).astype(np.float32)
            frames = [dict(latest_obs=obs, frame_index=np.array([self.sub_last_index() + H["synth"]], dtype=np.int64),
                           timestamp_ns=np.array([time.time_ns()], dtype=np.int64))]
        a = 0.0 if H["fade_t0"] is None else min(1.0, (time.monotonic() - H["fade_t0"]) / QUICK_HOLD_FADE_S)
        out = []
        for f in frames:
            obs = np.asarray(f["latest_obs"], dtype=np.float32).reshape(-1).copy()
            if H["root"] is None:                              # frozen root: the first received position, its heading alone (an operator
                H["root"] = obs[58:65].copy()                  # leaning over the keyboard would pitch the robot into the worktop, 11-04 live)
                yaw = _quat_yaw(H["root"][3:7])
                H["root"][3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
                if self._v2 is not None and base is not None:
                    self._v2_hold_root(H, base)
            obs[:k] = (1.0 - a) * H["q"] + a * obs[:k]
            if H.get("legs"):                                                 # hold_legs: the operator takes the waist and the arms, the legs stay
                obs[:12] = H["q"][:12]
            if self._resampler is not None and H.get("prev_q") is not None:   # --reference-feed step: the slot difference of the joints as
                obs[k:2 * k] = (obs[:k] - H["prev_q"]) / np.float32(self._resampler.step_s)   # FED, like every other row (2026-11-16: the velocities were only
            else:                                                             # scaled by `a`, so the 25 hand-over steps of every A2-A5 episode
                obs[k:2 * k] *= a                                             # carried velocities that did not belong to their joints; not a
            if self._resampler is not None:                                   # model input, labels only)
                H["prev_q"] = obs[:k].copy()
            if H["fade_t0"] is None or H.get("legs"):                         # (hold_legs: the root stays the frozen one for good)
                obs[58:65] = H["root"]
            else:
                if self._ref_shift is None:                    # the hand-over: re-base the live root onto the frozen one from here on
                    self._ref_shift = dict(p0=obs[58:61].copy(), base=H["root"][:3].copy(),
                                           dyaw=_quat_yaw(H["root"][3:7]) - _quat_yaw(obs[61:65]))
                    if H.get("v2_root"):                       # the held height is the robot's, not the operator's: heights are not re-based,
                        self._ref_shift["base"][2] = obs[60]   # the reference's own height from the hand-over on
                obs = self._shift_frame(obs)
                if H.get("v2_root") and a < 1.0:               # ... and the held height and lean fade to the received ones with the joints
                    obs[60] = (1.0 - a) * H["root"][2] + a * obs[60]
                    qh, qo = H["root"][3:7], obs[61:65]
                    qo = qo if float(np.dot(qh, qo)) >= 0.0 else -qo
                    qb = (1.0 - a) * qh + a * qo
                    obs[61:65] = qb / np.linalg.norm(qb)
            out.append({**f, "latest_obs": obs})
        H["fed"] += len(out)
        if a >= 1.0:
            if H.get("legs"):
                self._leg_hold = dict(q=H["q"][:12].copy(), root=H["root"].copy())
            self._pose_hold = None
            print("[HoloMotion V2] quick start: hand-over done, the operator is in control" + (" of the waist and the arms; the legs and the root stay on the held start (hold_legs)" if H.get("legs") else ""))
        return out

    def _legs_held(self, frames: list) -> list:
        """hold_legs after the hand-over: every fed frame keeps the held start's leg joints (their velocities zero) and its frozen root."""
        L = self._leg_hold; out = []
        for f in frames:
            obs = np.asarray(f["latest_obs"], dtype=np.float32).reshape(-1).copy()
            obs[:12] = L["q"]; obs[29:41] = 0.0; obs[58:65] = L["root"]
            out.append({**f, "latest_obs": obs})
        return out

    def sub_last_index(self) -> int:
        """The last body frame index received from the headset (0 before any)."""
        v = getattr(self.sub, "last_frame_index", None)
        return int(v) if v is not None else 0

    def _shift_frame(self, obs: np.ndarray) -> np.ndarray:
        """The received root re-based onto the held start's frozen root (see _held_frames): position deltas since the hand-over
        turned by the heading offset and added to the frozen position, the rotation turned by the same offset."""
        S = self._ref_shift
        c, s_ = math.cos(S["dyaw"]), math.sin(S["dyaw"])
        d = obs[58:61] - S["p0"]
        obs[58:61] = S["base"] + np.array([c * d[0] - s_ * d[1], s_ * d[0] + c * d[1], d[2]], dtype=np.float32)
        obs[61:65] = _quat_mul(np.array([math.cos(S["dyaw"] / 2), 0.0, 0.0, math.sin(S["dyaw"] / 2)], dtype=np.float32), obs[61:65])
        return obs

    def _release_hold(self, why: str) -> None:
        self._arm_hold = self._arm_pin = self._pose_hold = self._ref_shift = self._leg_hold = None
        if self._quick is not None:
            self._quick["hold_pose"] = False
        print(f"[HoloMotion V2] quick start: start pose released ({why}); walking mode as usual")

    def _quick_step(self, s: dict | None, q_real: np.ndarray) -> dict | None:
        """One tick of the quick start. The walking policy goes on at the first tick whether or not the PICO is
        connected yet (a neutral controller sample stands in for it), so the robot balances without the leash from the
        start. It is done once the operator's controllers are there (with auto_motion: once motion tracking is on)."""
        from simple.teleop.hmv2.wire import BUTTONS
        Q, n = self._quick, self.ctrl
        Q["calls"] += 1
        if Q["phase"] == "stand":
            self._set_main_state("MOVE_TO_DEFAULT", q_real)
            self._mtd_from = self.default_real.copy() if Q["hold"] is None else Q["hold"]   # already there: hold it
            Q["phase"], Q["ticks"] = "A", 0
        if self.main_state in ("ZERO_TORQUE", "EMERGENCY_STOP"):   # the operator pressed X / R3: stop helping
            self._quick = None
            return s
        real = s is not None
        if real and not Q["engaged"]:                          # the operator's controllers are there
            Q["engaged"] = self._quick_engaged = True
            self.quick_engaged_at = Q["calls"]
        operator = real and not s.get("left_menu")             # a held sim combo keeps the operator's buttons out
        Q["ticks"] += 1
        press = None
        if Q["hold_pose"] and Q["phase"] == "B" and Q["ticks"] == int(5.0 / self._control_dt):
            print("[HoloMotion V2] quick start: motion tracking has not taken the held pose after 5 s; still trying (the hold feeds its own frames)")
        if Q["phase"] == "A":
            if self.main_state == "POLICY" and n.policy_enabled:
                Q["phase"], Q["ticks"] = ("fill" if Q["hold_pose"] else "settle" if Q["auto_motion"] else "walk"), 0
            else:
                s = dict(s) if operator else dict(NEUTRAL_PICO_SAMPLE)
                press = "A" if Q["ticks"] % 4 else None        # 3 ticks pressed, 1 released: a fresh edge each time
        if Q["phase"] == "fill":                               # held frames into the window, then motion tracking
            if self._pose_hold is not None and self._pose_hold["fed"] >= QUICK_HOLD_FILL:
                Q["phase"], Q["ticks"] = "B", 0
            else:
                return s
        if Q["phase"] == "motion_hold":                        # motion tracking holds the placed pose; the operator's button hands over
            if n.current_policy_mode != "motion" or not n.policy_enabled:
                self._release_hold("motion tracking went off")
                Q["phase"], Q["ticks"] = "walk", 0
            else:
                if real and not Q["ready_told"]:
                    Q["ready_told"] = self._quick_ready = True
                    print(f"[HoloMotion V2] quick start: standing, start pose held by {'model_10000' if self._v2 is not None else 'motion tracking'} ({self.motion_button}: take over)")
                pressed = int(bool(operator and s.get(self.motion_button)))
                if operator:
                    s = dict(s); s[self.motion_button] = 0    # the button is ours here (the controller does not see it)
                    s["button_bits"] = int(s.get("button_bits", 0)) & ~BUTTONS[self.motion_button]
                take = (pressed and not Q["last_motion"]) or (Q["auto_motion"] and Q["ticks"] * self._control_dt >= QUICK_SETTLE_SEC)
                Q["last_motion"] = pressed
                if take and self.sub.obs_age() > QUICK_HOLD_LIVE_S:   # no body frames from the headset: nothing to hand over to
                    take = False
                    self._handover_blocked_t = time.monotonic()
                    if time.monotonic() - Q.get("nolive_told", 0.0) > 2.0:
                        Q["nolive_told"] = time.monotonic()
                        print("[HoloMotion V2] quick start: the headset's body tracking is not streaming -- the hand-over waits for it (the robot keeps the start pose)")
                if take and self._pose_hold is not None:
                    self._pose_hold["fade_t0"] = time.monotonic()
                    self._handover_started = True
                    self._quick = None
                    print(f"[HoloMotion V2] quick start: the operator takes over ({QUICK_HOLD_FADE_S:g} s hand-over from the start pose)")
                return s
        if Q["phase"] == "walk":                               # walking mode; the operator presses Y for motion
            if not real:
                if not Q["warned"]:
                    print("[HoloMotion V2] quick start: standing on the walking policy, waiting for the PICO controllers")
                    Q["warned"] = True
                return s
            self._quick = None
            self._quick_ready = True
            print(f"[HoloMotion V2] quick start: standing, walking mode{' (arms held at the start pose)' if self._arm_hold is not None else ''} "
                  f"({self.motion_button}: motion tracking)")
            return s
        if Q["phase"] == "settle" and Q["ticks"] * self._control_dt >= QUICK_SETTLE_SEC:
            Q["phase"], Q["ticks"] = "B", 0
        if Q["phase"] == "B":
            if not operator and not Q["hold_pose"]:
                if not real and not Q["warned"]:
                    print("[HoloMotion V2] quick start: standing on the walking policy, waiting for the PICO controllers")
                    Q["warned"] = True
                return s
            if n.current_policy_mode == "motion" and n.policy_enabled:
                if Q["hold_pose"]:                             # the motion policy has the held frames: it keeps the pose from here
                    Q["phase"], Q["ticks"] = "motion_hold", 0
                    return s
                self._quick = None
                self._quick_ready = True
                print("[HoloMotion V2] quick start: standing, motion tracking on")
                return s
            if not operator:
                s = dict(NEUTRAL_PICO_SAMPLE)                  # (hold_pose: the held frames fill the window; no operator needed)
            press = self.motion_button if Q["ticks"] % 4 else None
            if Q["ticks"] == int(5.0 / self._control_dt):
                print("[HoloMotion V2] quick start: motion tracking not ready yet -- is the body reference streaming?")
        if press:
            s = dict(s)
            s[press] = 1
            s["button_bits"] = int(s.get("button_bits", 0)) | BUTTONS[press]
        return s

    @property
    def reset_requested(self) -> bool:
        if self._reset_requested:
            self._reset_requested = False
            return True
        return False

    @property
    def policy_mode(self) -> str:
        return f"{self.ctrl.current_policy_mode}{'' if self.ctrl.policy_enabled else '(off)'}"

    @property
    def tracking_active(self) -> bool:
        return self.main_state == "POLICY" and bool(self.ctrl.policy_enabled)

    def pico(self) -> dict | None:
        """The newest controller sample, or None if older than the adapter's 0.5 s timeout. With the skeleton hand source a
        neutral sample stands in while the controllers sleep and hand frames arrive (the quick start waits for an operator);
        pico_overlay (keyboard / auto cycle) presses its buttons on top either way."""
        s = self.sub.last_pico
        s = s if s is not None and self.sub.pico_age() <= PICO_TIMEOUT_SEC else None
        if s is None and self.hand_source == "skeleton" and self.sub.hands_age() <= PICO_TIMEOUT_SEC:
            from simple.teleop.hmv2.wire import BUTTONS
            now = time.monotonic()
            s = dict({n: 0 for n in BUTTONS}, button_bits=0, left_axis=(0.0, 0.0), right_axis=(0.0, 0.0), left_trigger=0.0, right_trigger=0.0,
                     left_grip=0.0, right_grip=0.0, l_active=1, r_active=1, timestamp_ns=time.time_ns(), received_monotonic=now)
        if self.pico_overlay is not None:
            s = self.pico_overlay.apply(s)
        return s

    # ------------------------------------------------------------------ main state machine
    def _set_main_state(self, state: str, q_real: np.ndarray) -> None:
        self.main_state = state
        self._state_t0 = time.monotonic()
        if state == "MOVE_TO_DEFAULT":
            self._mtd_from = q_real.copy()
            self.ctrl.set_robot_state("MOVE_TO_DEFAULT")
        elif state in ("ZERO_TORQUE", "EMERGENCY_STOP"):
            self.ctrl.set_robot_state(state)
        print(f"[HoloMotion V2] main state -> {state}")

    def _handle_main_buttons(self, s: dict | None, q_real: np.ndarray) -> None:
        bits = 0 if s is None or s.get("left_menu") else int(s.get("button_bits", 0))
        edge = bits & ~self._last_bits
        self._last_bits = bits
        from simple.teleop.hmv2.wire import BUTTONS
        if edge & BUTTONS["R3"]:
            self._set_main_state("EMERGENCY_STOP", q_real)
        elif edge & BUTTONS["X"]:
            self._set_main_state("ZERO_TORQUE", q_real)
        elif edge & BUTTONS["L3"] and self.main_state in ("WAIT", "ZERO_TORQUE", "EMERGENCY_STOP"):
            self._set_main_state("MOVE_TO_DEFAULT", q_real)
        elif edge & BUTTONS["A"] and self.main_state == "MOVE_TO_DEFAULT":
            self._set_main_state("POLICY", q_real)
            if self._band_active():
                self._dropping = True                 # lower the sim band as the policy takes the weight

    def _band_active(self) -> bool:
        return bool(self.robot.elastic_band and self.robot.elastic_band.enable and self.robot.use_floating_root_link)

    # ------------------------------------------------------------------ step
    def agent_state(self) -> dict:
        """The agent's own state outside the controller (main state, button-edge memory, hand targets, band drop): what
        a replay must set besides the controller's restore to continue from this tick (2026-10-18)."""
        arr = lambda v: None if v is None else np.asarray(v, dtype=np.float64).tolist()  # noqa: E731
        return dict(main_state=self.main_state, last_bits=int(self._last_bits), dropping=bool(self._dropping),
                    quick_active=self._quick is not None, left_hand=arr(self._left_hand), right_hand=arr(self._right_hand),
                    hold_real=arr(self._hold_real), mtd_from=arr(self._mtd_from), arm_hold=arr(self._arm_hold),
                    arm_pin=None if self._arm_pin is None else [int(i) for i in self._arm_pin],
                    state_age=float(time.monotonic() - self._state_t0))

    def get_action(self, observation, instruction=None, **kwargs) -> ActionCmd:
        self.tick_agent_state = self.agent_state()             # before this tick's buttons are handled
        proprio = kwargs["privileged_info"]["proprio"]
        body_q = np.asarray(proprio["body_q"], dtype=np.float32)
        body_dq = np.asarray(proprio["body_dq"], dtype=np.float32)
        base = np.asarray(proprio["floating_base_pose"], dtype=np.float32)
        base_vel = np.asarray(proprio["floating_base_vel"], dtype=np.float32)
        q_real, dq_real = body_q[self.mjcf_to_real], body_dq[self.mjcf_to_real]

        frames = self.sub.poll()
        self._resample_info = None
        if self._resampler is not None:                        # --reference-feed step: this step's one frame (the blend at now - 30 ms)
            frames, self._resample_info = self._resampler.step(frames, time.monotonic(), sample_now=self.step_time)
        if self._pose_hold is not None:
            frames = self._held_frames(frames, base)           # the held start pose as the reference's joints (quick_start hold_pose)
        elif self._leg_hold is not None:
            frames = self._legs_held(frames)                   # hold_legs: the legs and the root of the held start for the rest of the episode
        elif self._ref_shift is not None:
            frames = [{**f, "latest_obs": self._shift_frame(np.asarray(f["latest_obs"], dtype=np.float32).reshape(-1).copy())} for f in frames]
        s = self.pico()
        if self._quick is not None:
            s = self._quick_step(s, q_real)
        if self.auto_stand and self.main_state == "WAIT" and (self.robot.stabilized or time.monotonic() - self._reset_time > 1.0):
            self._set_main_state("MOVE_TO_DEFAULT", q_real)
        self._handle_main_buttons(s, q_real)

        # the controller: low state, controller sample, reference frames, then its 50 Hz tick
        n = self.ctrl
        # the controller's state at the start of this tick, before any of its inputs (2026-10-16): the recorder keeps
        # the one of the tick a recording starts on, so the controller can be restored and replayed from frame 0
        self.tick_state = n.snapshot()
        if self._v2 is not None:                               # model_10000's memory before this tick's step, next to the controller's
            self.tick_state.update(self._v2.state())
        tick_time = CT.clock_now(self.tick_state)
        n.feed_lowstate(q_real, dq_real, base[3:7], base_vel[3:6])
        fed = None                                 # the controller sample the controller receives this tick (recorded as VRState)
        if s is not None and not s.get("left_menu"):
            s_fwd = dict(s)
            s_fwd["A"], s_fwd["B"] = int(bool(s.get("A"))), int(bool(s.get("Y")))   # A walking, Y motion tracking (the controller's B), B free
            fed = s_fwd
        elif s is not None:
            fed = {**s, "A": 0, "B": 0, "X": 0, "Y": 0}                 # left menu held: buttons belong to the CLI
        if fed is not None:
            n.feed_pico(fed)
        for f in frames:
            n.feed_reference(f["latest_obs"], int(f["frame_index"][0]), int(f.get("timestamp_ns", [0])[0]))
        # raw inputs of this tick, for the recorder (2026-10-16): every reference frame received since the last tick,
        # the low state and the controller sample as fed, then model_10000's exact ONNX input / output
        raw_frames = [(np.asarray(f["latest_obs"], dtype=np.float32).reshape(-1)[:65].copy(), int(f["frame_index"][0]),
                       int(f.get("timestamp_ns", [0])[0])) for f in frames]
        raw_lowstate = np.concatenate([q_real, dq_real, base[3:7], base_vel[3:6]]).astype(np.float32)
        raw_pico = raw_pico_vector(s if s is not None else None)
        raw_vr = vrstate_vectors(fed)                                  # robo_orchard_pico_msg_ros2/VRState fields, as the controller reads them
        t_run = time.perf_counter()
        n.run()
        run_ms = (time.perf_counter() - t_run) * 1e3
        pio = None if n.stepped is None else dict(mode=n.stepped)     # the controller stepped this tick (in motion tracking / walking mode)
        # the reference window after this step's frames: the current frame + future 1..5, 65 each; fed whole every 20 ms it reproduces
        # model_10000's reference input (zeros / -1 before the first frame)
        raw_window, raw_window_idx = n.window.rows()

        # band
        band = self._band_active()
        if self._dropping and band:
            self.robot.elastic_band.length -= self._drop_rate * self._control_dt
            if self.robot.elastic_band.length <= -0.25 and abs(self.robot.pelvis_vz) < 0.05:
                self.robot.elastic_band.enable = False
                self._dropping = False
                band = False
                print(f"[HoloMotion V2] robot on its feet (pelvis z {self.robot.pelvis_z:.3f} m)")

        # joint targets and gains, as the robot's main node applies them
        t = time.monotonic() - self._state_t0
        v2_io = None
        if self.main_state == "WAIT":
            if self._hold_real is None:
                self._hold_real = q_real.copy()
            target, kp, kd = self._hold_real, self.mtd_kp_real, self.mtd_kd_real
        elif self.main_state == "MOVE_TO_DEFAULT" or (self.main_state == "POLICY" and not n.policy_enabled):
            a = min(1.0, t / MOVE_TO_DEFAULT_SEC) if self._mtd_from is not None else 1.0
            src = self._mtd_from if self._mtd_from is not None else q_real
            target = (1 - a) * src + a * self.default_real
            kp, kd = self.mtd_kp_real, self.mtd_kd_real
        elif self.main_state == "POLICY":
            target = n.action_target if n.action_target is not None else self.default_real
            kp, kd = n.action_kps, n.action_kds
            if self._v2 is not None:                           # model_10000 is the only model
                self._v2.source = 0
                if n.current_policy_mode == "motion" and n.policy_enabled:
                    if pio is not None and pio.get("mode") == "motion":      # the controller stepped: same tick, same inputs
                        self._v2.stand = None                  # (a later stand starts from where the robot is then)
                        align = np.asarray(n.alignment, np.float64) if n.alignment_ready else np.array([1.0, 0.0, 0.0, 0.0])
                        v2_io = self._v2.step(raw_lowstate, raw_window, align)
                    elif self._v2.target_real is None and self._arm_hold is None:
                        v2_io = self._v2.step_stand(raw_lowstate, base)      # motion tracking on but the controller has not stepped yet: stand where it is
                    if self._v2.target_real is not None:       # (a tick the controller did not step: the last targets stay)
                        target, kp, kd = self._v2.target_real, self._v2.kp_real, self._v2.kd_real
                elif self._arm_hold is not None:
                    self._v2.idle()                            # a start being placed: the whole placed pose under the PD below, ~0.3 s
                else:                                          # motion tracking off (walking mode, no walking model): model_10000 stands
                    v2_io = self._v2.step_stand(raw_lowstate, base)   # on one frozen frame, the pose the robot is in when it gets here
                    target, kp, kd = self._v2.target_real, self._v2.kp_real, self._v2.kd_real
            if self._arm_hold is not None:                     # quick_start(hold_pose): the arms pinned at the placed pose until motion tracking;
                motion_on = n.current_policy_mode == "motion" and n.policy_enabled   # pin_real_idx through the hold, fading out over the hand-over
                if self._v2 is not None and self._v2.target_real is None:
                    motion_on = False                          # model_10000 has not stepped yet: the placed pose stays pinned as a whole
                w = 1.0
                if motion_on and self._arm_pin is None:
                    self._arm_hold = None                      # the operator's arms from here
                elif motion_on:
                    H = self._pose_hold
                    w = 1.0 if (H is not None and H["fade_t0"] is None) else (max(0.0, 1.0 - (time.monotonic() - H["fade_t0"]) / QUICK_HOLD_FADE_S) if H is not None else 0.0)
                    if w <= 0.0:
                        self._arm_hold = self._arm_pin = None  # hand-over done: the operator's arm from here
                if self._arm_hold is not None:
                    a = self._arm_real_idx if not motion_on else self._arm_pin
                    if self._v2 is not None and not motion_on and os.environ.get("HOLOMOTION_V2_HOLD_PIN_ALL", "1") != "0":
                        a = np.arange(len(target))             # the ~0.3 s before motion tracking keeps the whole placed pose (the
                                                               # legs would otherwise move to a stance), then model_10000 takes it
                    target, kp, kd = target.copy(), kp.copy(), kd.copy()
                    target[a] = w * self._arm_hold[a] + (1.0 - w) * target[a]
                    kp[a] = w * np.maximum(kp[a], QUICK_HOLD_ARM_KP) + (1.0 - w) * kp[a]
                    kd[a] = w * np.maximum(kd[a], self.mtd_kd_real[a]) + (1.0 - w) * kd[a]
        elif self.main_state == "EMERGENCY_STOP" and t < ESTOP_DAMPING_SEC:
            target, kp, kd = q_real, np.zeros_like(q_real), self.mtd_kd_real
        else:                                              # ZERO_TORQUE, or E-stop after its damping phase
            target, kp, kd = q_real, np.zeros_like(q_real), np.zeros_like(q_real)
        if self._v2 is not None and self.main_state != "POLICY":
            self._v2.idle()
        self._v2_io = v2_io
        v2_on = self._v2 is not None and self._v2.active and self.main_state == "POLICY"    # this tick's body targets are model_10000's

        # hands: the grip poses (Revo 2 grip_poses.json; Dex3: the HoloMotion grip table), independent of the body state
        if s is not None:
            self._left_hand = self._hand_target("left", s["left_grip"], s.get("left_trigger", 0.0))
            self._right_hand = self._hand_target("right", s["right_grip"], s.get("right_trigger", 0.0))
        hands = self.sub.last_hands if self.hand_source == "skeleton" else None
        if self._skel and self._is_revo2():                                  # the headset's hand skeleton overrides the grip poses (hold policy inside)
            now_h = time.monotonic()
            for side, hand in self._skel.items():
                i = 0 if side == "left" else 1
                q = hand.update(None if hands is None else hands["hands"][i], 0 if hands is None else int(hands["active"][i]), now_h)
                if q is not None:
                    setattr(self, f"_{side}_hand", q.copy())
        from simple.teleop.hmv2.hand_skeleton import hands_vector
        raw_pico_hands = hands_vector(hands) if self.hand_source == "skeleton" else None

        self._last = dict(run_ms=run_ms, frames=len(frames))
        return ActionCmd(
            "holomotion",
            target_q=np.asarray(target, dtype=np.float64)[self.real_to_mjcf],
            kp=np.asarray(kp, dtype=np.float64)[self.real_to_mjcf],
            kd=np.asarray(kd, dtype=np.float64)[self.real_to_mjcf],
            left_hand_q=self._left_hand.copy(),
            right_hand_q=self._right_hand.copy(),
            apply_elastic_band=band,
            dropping=self._dropping,
            # recording extras
            main_state=self.main_state,
            policy_mode=n.current_policy_mode,
            policy_enabled=bool(n.policy_enabled),
            navigate_cmd=np.array([n.vx, n.vy, n.vyaw, 0.0], dtype=np.float64),
            latest_obs=(np.zeros(65, np.float32) if n.window.latest_obs is None
                        else np.asarray(n.window.latest_obs, dtype=np.float32).reshape(-1)[:65].copy()),
            raw_action=(n.actions_onnx if v2_io is None else v2_io["raw_model"].copy()),
            target_real=np.asarray(target, dtype=np.float32).copy(),
            # raw HoloMotion inputs (2026-10-16)
            raw_ref_frames=raw_frames,
            raw_ref_resample=self._resample_info,              # --reference-feed step: the frames received this step and how the fed one was made
            raw_lowstate=raw_lowstate,
            raw_pico=raw_pico,
            raw_pico_hands=raw_pico_hands,
            raw_vrstate=raw_vr,
            # the exact I/O of model_10000 while its targets are applied
            # model_10000's exact input / output on a tick its targets are applied; None otherwise (no other network exists)
            raw_policy_obs=None if not v2_on or v2_io is None else v2_io["obs"],
            raw_policy_out=None if not v2_on or v2_io is None else v2_io["raw_model"],
            raw_policy_mode=None if not v2_on or v2_io is None else "motion",
            raw_action_real=((None if n.action_target is None else np.asarray(n.action_target, dtype=np.float32).copy()) if not v2_on
                             else np.asarray(self._v2.target_real, dtype=np.float32).copy()),
            raw_kps=np.asarray(n.action_kps if not v2_on else self._v2.kp_real, dtype=np.float32).copy(),
            raw_kds=np.asarray(n.action_kds if not v2_on else self._v2.kd_real, dtype=np.float32).copy(),
            raw_v2=(None if self._v2 is None else dict(ran=v2_io is not None, step_idx=-1 if v2_io is None else v2_io["step_idx"],
                                                        source=0 if v2_io is None else int(self._v2.source),
                                                        alignment=(np.zeros(4, np.float32) if v2_io is None else v2_io["alignment"]),
                                                        ms=0.0 if v2_io is None else v2_io["ms"])),
            raw_tick_time=tick_time,
            raw_ref_window=raw_window,
            raw_ref_window_index=raw_window_idx,
        )

    def publish_low_state(self, proprio):
        pass

    def close(self) -> None:
        try:
            self.sub.close()
        except Exception:
            pass
        if self._streaming:
            self._streaming.stop()


def compose_stream_frame(left, right, status, view: str = "single"):
    """The headset frame (BGR), 2 x 16:9 wide as the XRoboToolkit app expects from a stereo camera. The app shows it
    as two pictures side by side by default; its right B toggles a single view that shows only the left half.

        single  the left head camera once, centred on a black frame: one picture in the app's default view
        mono    the left camera in both halves: one picture in the app's single view (two identical ones by default)
        stereo  left | right

    The status lines are drawn on the camera image (in both halves for mono/stereo). Built in one preallocated frame
    with cv2 colour conversion (~1 ms at 2560 x 720; numpy channel reversal took 6)."""
    import cv2

    if left is None:
        return None
    left = np.ascontiguousarray(np.asarray(left)[..., :3])
    h, w = left.shape[:2]
    frame = np.zeros((h, 2 * w, 3), dtype=np.uint8)
    if view == "single":
        frame[:, w // 2:w // 2 + w] = cv2.cvtColor(left, cv2.COLOR_RGB2BGR)
        offsets = [w // 2]
    else:
        frame[:, :w] = cv2.cvtColor(left, cv2.COLOR_RGB2BGR)
        second = right if (view == "stereo" and right is not None) else left
        frame[:, w:] = cv2.cvtColor(np.ascontiguousarray(np.asarray(second)[..., :3]), cv2.COLOR_RGB2BGR)
        offsets = [0, w]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.4, h / 720.0)
    x0, y = int(0.12 * w), int(0.12 * h)                          # inset: the headset crops the image edges
    panels = []
    for line in status:
        text, color = line[0], line[1]
        if isinstance(text, dict):                                        # ({"plates": state}, None): the plate coverage panel, drawn under the text lines
            panels.append(text)
            continue
        k = float(line[2]) if len(line) > 2 else 1.0                      # (text, colour, scale): the auto cycle's countdown digit is 4x
        if len(text) > 8:                                                 # a line of words is never wider than the picture (the plate instruction can be
            tw = cv2.getTextSize(text, font, scale * k, max(1, int(k)))[0][0]   # long): shrunk to fit, down to 0.55 of the normal size
            k = max(0.55, k * min(1.0, (w - x0 - 0.10 * w) / max(tw, 1)))
        sc = scale * k
        for off in offsets:
            cv2.putText(frame, text, (off + x0, y + int((k - 1) * 22 * scale / 0.5)), font, sc, (0, 0, 0), max(3, int(3 * k)), cv2.LINE_AA)
            cv2.putText(frame, text, (off + x0, y + int((k - 1) * 22 * scale / 0.5)), font, sc, color, max(1, int(k)), cv2.LINE_AA)
        y += int(22 * scale * k / 0.5)
    for pnl in panels:
        if "plates" in pnl:
            from simple.teleop.hmv2.plate_cover import draw_panel
            for off in offsets:
                draw_panel(frame, off + x0, y - int(18 * scale), h, pnl["plates"])
        if pnl.get("mark"):                                               # the ring on the target plate (plate_cover.mark_state)
            from simple.teleop.hmv2.plate_cover import draw_mark
            for off in offsets:
                draw_mark(frame, off, w, h, pnl["mark"])
    return frame
