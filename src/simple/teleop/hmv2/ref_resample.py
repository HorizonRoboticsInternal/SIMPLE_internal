"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

One reference frame per policy step from the publisher's ~70 Hz stream (2026-11-13; user: "refer the holodeploy 70hz to 50hz
method and implement into our current a1-a5 teleop. i dont want 11*65 be 70 hz in each future frame, i want them to be 50hz").

Without it every frame the publisher sent (about 70 a second) would shift the window, so its rows would hold consecutive
~14 ms frames while the model reads neighbouring rows as 20 ms apart.

Now (``--reference-feed step``): the rule of holodeploy's retargeter (third_party/hdeploy, commit f09b5e5,
rust/crates/hd-retarget-sidecar/src/core.rs ``FrameClock`` + ``tick``), run on the policy's own step:

    push     keep the last 144 (frame number, arrival time) pairs and the last 16 frames
    seq_at   least-squares line "arrival time = b + period x frame number", lowered to the earliest arrival; a time read off
             that line is a fractional frame number (this removes the delivery jitter)
    sample   blend the two frames around that number: joints and root position in a straight line, the root rotation as a
             normalised quaternion
    step     once per policy step: the blend at now - 30 ms; the newest frame when the later one has not arrived or fewer
             than 16 frames are known; nothing when no frame came for 200 ms (the controller's own stale handling takes over)

So the controller receives exactly ONE frame per 20 ms step and its window is 6 consecutive steps.  Differences from holodeploy,
all forced by where the rule runs:
  * holodeploy blends the headset's body poses and runs the IK once per step; here the publisher has already retargeted, so the
    65-value reference frames are blended (joints instead of body poses);
  * holodeploy's retargeter has its own 20 ms wall clock next to a 20 ms policy; here the sampler runs inside the policy step,
    so one slot is one STEP.  A slot covers 20 ms of the operator's motion only while the sim loop keeps real time (the
    status line's tick=); a loop at 30 ms per step puts 30 ms of motion into each slot;
  * a gap of more than 200 ms between arrivals restarts the clock (holodeploy keeps the old arrivals, which bends its fit
    for 2 s after a tracking loss).
The joint velocities of a fed frame (values 29:58; not a model input) are the slot difference / 20 ms.

``step(frames, now, sample_now)`` (2026-12-09): the sample time can differ from the poll time.  The first headset session with
model_10000 (10 composed episodes) had every fifth step 2-8 ms late (the desktop viewer's redraw), and "now - 30 ms" at a late
step puts 25-28 ms of motion into that slot.  The loop's ``--pace even`` keeps a 20 ms schedule and passes each step's
scheduled time as ``sample_now``: with the stamp clock 99.5 % of the slots then hold 20 +- 2 ms (those 10 episodes re-fed
offline; 21 % as recorded with the arrival clock, 88 % with the stamp clock alone).

Arrival time of a frame = the publisher's send time (wire field timestamp_monotonic) plus the smallest recent
"poll time - send time" (same host: under a millisecond; another host: its clock offset), because the subscriber is only
polled once per step and would otherwise stamp every frame of a step with the same time.

``clock="stamp"`` (2026-11-13 evening, after the first live A1 session): the same step, but the sample time is looked up on
the poses' OWN time stamps instead of on frame numbers.  The publisher's 70 Hz loop takes the newest headset pose, and the
headset samples about every 11.4 ms, so consecutive frames hold poses 11.4 or 22.7 ms apart while they arrive 14.3 ms apart.
Blending by frame number (holodeploy's rule; there a pose is forwarded the moment it is sampled, so arrival time IS pose
time) therefore gives slots 15-27 ms of motion apart around the 20 ms mean (30 live A1 episodes: 22 % of the gaps within
2 ms of 20).  With the stamps, the headset clock's offset is the smallest recent "arrival - stamp", the sample time is
step time - delay on that clock, and the two frames whose stamps are around it are blended: every gap is the step time
(simulated on the same 30 episodes: 98 % within 2 ms of 20).
"""

from __future__ import annotations

from collections import deque

import numpy as np

CLOCK_WINDOW, CLOCK_MIN, FRAME_KEEP = 144, 16, 16      # core.rs
DELAY_MS = 30.0                                        # config.rs interp_delay_ms
STALE_S = 0.2                                          # config.rs stale_timeout_s
STEP_S = 0.02                                          # the policy step
RX_MAX = 16                                            # received frames a recording keeps per step (the newest)
# 2026-11-15: the live health of the feed. In the A3 session of that evening the headset's poses reached the PC in bursts (61.6
# instead of 69 frames/s all session): 71 % of the steps were fed the newest frame instead of a blend, slots 0-34 ms of motion
# apart, and nothing told the operator. recent_blend() = the share of blended steps over the last RECENT_STEPS; below
# WARN_BLEND the headset overlay says so. (Windows of 5 s under 60 %: none in the 100 A1/A2 episodes of that evening, all of A3.)
RECENT_STEPS, WARN_BLEND = 250, 0.60
RESAMPLE_NAMES = ["kind", "source_a", "source_b", "weight", "sample_time", "step_time", "period_ms", "received"]
KIND_NONE, KIND_NEWEST, KIND_BLEND = -1.0, 0.0, 1.0


class FrameClock:
    """Port of hd-retarget-sidecar/src/core.rs FrameClock. A frame is (frame number, 65 values, source stamp ns)."""

    def __init__(self) -> None:
        self.arrivals: deque = deque(maxlen=CLOCK_WINDOW)
        self.frames: deque = deque(maxlen=FRAME_KEEP)

    def clear(self) -> None:
        self.arrivals.clear(); self.frames.clear()

    def push(self, seq: int, arrival: float, obs: np.ndarray, stamp_ns: int) -> None:
        if self.frames:
            last = self.frames[-1][0]
            if seq == last:
                return
            if seq < last:
                self.clear()                                   # the publisher restarted
        self.arrivals.append((seq, arrival))
        self.frames.append((seq, obs, stamp_ns))

    def seq_at(self, t: float):
        if len(self.arrivals) < CLOCK_MIN:
            return None
        s0, t0 = self.arrivals[0]
        s = np.fromiter((a[0] - s0 for a in self.arrivals), float, len(self.arrivals))
        tt = np.fromiter((a[1] - t0 for a in self.arrivals), float, len(self.arrivals))
        ds = s - s.mean()
        var = float((ds * ds).sum())
        if var <= 0.0:
            return None
        period = float((ds * (tt - tt.mean())).sum()) / var
        if not (np.isfinite(period) and period > 0.0):
            return None
        b = float((tt - period * s).min())
        return s0 + ((t - t0) - b) / period, period

    def sample(self, seq: float):
        fr = self.frames
        if seq <= fr[0][0]:
            return fr[0], fr[0], 0.0
        for i in range(len(fr) - 1):
            a, b = fr[i], fr[i + 1]
            if a[0] <= seq < b[0]:
                return a, b, (seq - a[0]) / float(b[0] - a[0])
        return None


def blend(fa: np.ndarray, fb: np.ndarray, w: float) -> np.ndarray:
    """core.rs sample() on a 65-value frame: joints, joint velocities and root position mixed in a straight line, the root
    rotation (w x y z) as a normalised quaternion."""
    w = np.float32(w)
    out = (fa + w * (fb - fa)).astype(np.float32)
    qa, qb = fa[61:65], fb[61:65]
    sgn = np.float32(-1.0 if float(np.dot(qa, qb)) < 0.0 else 1.0)
    q = qa + w * (sgn * qb - qa)
    n = float(np.linalg.norm(q))
    out[61:65] = q / np.float32(n) if n > 1e-6 else qa
    return out


def _scalar(v, default=None):
    if v is None:
        return default
    return np.asarray(v).reshape(-1)[0]


class StepResampler:
    """``step(frames, now)``: this step's received frames in, at most one frame out (the same dict layout the agent feeds),
    plus what was done (``info``: the received frames with their arrival times, the two source frames and the weight)."""

    def __init__(self, delay_ms: float = DELAY_MS, stale_s: float = STALE_S, step_s: float = STEP_S, clock: str = "arrival") -> None:
        if clock not in ("arrival", "stamp"):
            raise ValueError(f"clock is 'arrival' or 'stamp', got {clock!r}")
        self.delay_s, self.stale_s, self.step_s = float(delay_ms) * 1e-3, float(stale_s), float(step_s)
        self.time_base = clock                      # arrival: frame number against arrival time (holodeploy); stamp: the poses' own time stamps
        self._age = deque(maxlen=256)               # stamp clock: (arrival - stamp) of the last frames; the minimum is the headset clock's offset
        self._seen = 0
        self.clock = FrameClock()
        self._wait = deque(maxlen=256)             # per poll: the smallest (poll time - send time); the window's minimum places arrivals
        self._last_poll: float | None = None
        self._last_arrival: float | None = None
        self._last_rx: float | None = None         # poll time of the last step that received a frame
        self._index: int | None = None             # frame number of the frames fed (one per step)
        self._prev_q: np.ndarray | None = None     # joints of the frame fed in the previous step
        self.counts = dict(steps=0, blend=0, newest=0, none=0, received=0, restarts=0)
        self._recent = deque(maxlen=RECENT_STEPS)   # 1 = this step was fed a blend (display only: recent_blend)

    def recent_blend(self):
        """Share of the last RECENT_STEPS steps that were fed a blend; None until that many steps have run."""
        return float(sum(self._recent)) / len(self._recent) if len(self._recent) == self._recent.maxlen else None

    def _arrivals(self, frames: list, now: float) -> list:
        sent = [_scalar(f.get("timestamp_monotonic")) for f in frames]
        if frames and all(t is not None and np.isfinite(t) for t in sent):
            self._wait.append(min(now - float(t) for t in sent))
            off = min(self._wait)
            arr = [min(float(t) + off, now) for t in sent]
        else:                                      # no send time on the wire: spread the step's frames evenly over the step
            t0 = self._last_poll if self._last_poll is not None else now - self.step_s
            n = len(frames)
            arr = [t0 + (i + 0.5) / n * (now - t0) for i in range(n)]
        out = []
        for a in arr:                              # arrival order is the order received
            if self._last_arrival is not None and a < self._last_arrival:
                a = self._last_arrival
            self._last_arrival = a
            out.append(a)
        return out

    def _sample_by_stamp(self, now: float):
        """The two frames whose own time stamps are around step time - delay on the headset's clock, and the weight of the
        later one; None (-> the newest frame) while fewer than 16 frames are known, when a frame has no stamp, or when the
        later pose has not arrived."""
        fr = self.clock.frames
        if self._seen < CLOCK_MIN or len(self._age) < CLOCK_MIN or len(fr) < 2 or any(f[2] <= 0 for f in fr):
            return None
        t = (now - self.delay_s - min(self._age)) * 1e9          # ns on the headset clock
        if t <= fr[0][2]:
            return fr[0], fr[0], 0.0
        for i in range(len(fr) - 1):
            a, b = fr[i], fr[i + 1]
            if a[2] <= t < b[2]:
                return a, b, (t - a[2]) / float(b[2] - a[2])
        return None

    def step(self, frames: list, now: float, sample_now: float | None = None) -> tuple[list, dict]:
        """now = the time of this poll (places the arrivals, decides "stale"). sample_now = the time the sample refers to; None =
        now (every recording before 2026-12-09). The loop's --pace even passes the step's SCHEDULED time here, so a step that
        starts a few ms late still samples its own 20 ms slot (the frames it needs have arrived all the more)."""
        C = self.counts
        C["steps"] += 1; C["received"] += len(frames)
        arr = self._arrivals(frames, now)
        t_s = now if sample_now is None else float(sample_now)
        received = []
        for f, a in zip(frames, arr):
            obs = np.asarray(f["latest_obs"], dtype=np.float32).reshape(-1)[:65].copy()
            seq = int(_scalar(f["frame_index"])); stamp = int(_scalar(f.get("timestamp_ns"), 0))
            if self.clock.arrivals and a - self.clock.arrivals[-1][1] > self.stale_s:
                self.clock.clear(); self._age.clear(); self._seen = 0; C["restarts"] += 1   # the stream stopped and came back: start afresh
            self.clock.push(seq, a, obs, stamp)
            if stamp > 0:
                self._age.append(a - stamp * 1e-9)
            self._seen += 1
            received.append((obs, seq, stamp, a))
        self._last_poll = now
        if frames:
            self._last_rx = now
        info = dict(kind=KIND_NONE, source_a=-1, source_b=-1, weight=0.0, sample_time=t_s - self.delay_s, step_time=t_s,
                    period_ms=float("nan"), received=received)
        if not self.clock.frames or self._last_rx is None or now - self._last_rx > self.stale_s:
            C["none"] += 1
            self._recent.append(0)
            self._prev_q = None                    # the next fed frame starts a new run: no slot difference across the gap
            return [], info
        if self.time_base == "stamp":
            got, smp = None, self._sample_by_stamp(t_s)
        else:
            got = self.clock.seq_at(t_s - self.delay_s)
            smp = self.clock.sample(got[0]) if got else None
        if smp is not None:
            a, b, w = smp
            obs = blend(a[1], b[1], w) if w > 0.0 else a[1].copy()
            stamp = int(round(a[2] + w * (b[2] - a[2])))
            info.update(kind=KIND_BLEND, source_a=a[0], source_b=b[0], weight=float(w))
            C["blend"] += 1
            self._recent.append(1)
        else:
            a = self.clock.frames[-1]
            obs, stamp = a[1].copy(), a[2]
            info.update(kind=KIND_NEWEST, source_a=a[0], source_b=a[0], weight=0.0)
            C["newest"] += 1
            self._recent.append(0)
        if got:
            info["period_ms"] = got[1] * 1e3
        if self._prev_q is not None:
            obs[29:58] = (obs[:29] - self._prev_q) / np.float32(self.step_s)
        self._prev_q = obs[:29].copy()
        self._index = int(self.clock.frames[-1][0]) if self._index is None else self._index + 1
        return [dict(latest_obs=obs, frame_index=np.array([self._index], dtype=np.int64),
                     timestamp_ns=np.array([stamp], dtype=np.int64))], info


def info_vector(info: dict | None) -> np.ndarray:
    """The ``holomotion.MotionReference.resample`` column of a step (RESAMPLE_NAMES)."""
    if info is None:
        return np.full(len(RESAMPLE_NAMES), np.nan, dtype=np.float64)
    return np.array([info["kind"], info["source_a"], info["source_b"], info["weight"], info["sample_time"], info["step_time"],
                     info["period_ms"], len(info["received"])], dtype=np.float64)


def received_arrays(info: dict | None) -> tuple[np.ndarray, np.ndarray, int]:
    """The received frames of a step for the recording: (RX_MAX x 65 values, RX_MAX x (frame number, stamp s, arrival s), count);
    the newest RX_MAX are kept, unused rows are 0 / -1."""
    ref = np.zeros((RX_MAX, 65), dtype=np.float32); meta = np.full((RX_MAX, 3), -1.0, dtype=np.float64)
    rx = [] if info is None else info["received"]
    for i, (obs, seq, stamp, arrival) in enumerate(rx[-RX_MAX:]):
        ref[i] = obs; meta[i] = (seq, stamp / 1e9, arrival)
    return ref, meta, len(rx)
