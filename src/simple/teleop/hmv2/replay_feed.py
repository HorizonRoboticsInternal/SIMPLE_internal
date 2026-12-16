"""Feeding recorded inputs back to the agent (replays and checks): a stand-in for the ZMQ reference subscriber and the recorded
PICO sample as the dict the agent read live."""
from __future__ import annotations

import numpy as np


class ReplaySubscriber:
    """Stands in for the ZMQ ReferenceSubscriber: this tick's recorded reference frames and controller sample."""

    def __init__(self) -> None:
        self.frames: list[dict] = []
        self.last_pico: dict | None = None
        self.last_hands: dict | None = None
        self.n_obs = 0
        self.last_obs_time = None

    def set_tick(self, frames: list[dict], pico: dict | None, hands: dict | None = None) -> None:
        self.frames, self.last_pico, self.last_hands = frames, pico, hands

    def hands_age(self) -> float:
        return 0.0 if getattr(self, "last_hands", None) is not None else float("inf")

    def poll(self, max_msgs: int = 512) -> list[dict]:
        f, self.frames = self.frames, []
        return f

    def pico_age(self) -> float:
        return 0.0 if self.last_pico is not None else float("inf")

    def close(self) -> None:
        pass


def pico_sample(v: np.ndarray) -> dict | None:
    """holomotion.pico (12 float32: sticks, grips, triggers, button bits, active flags, left menu) -> the sample dict the
    agent read live (wire.pico_sample's fields; the wire carries float32, so the stored values are exact)."""
    from simple.teleop.hmv2.wire import BUTTONS
    if not np.isfinite(v[0]):
        return None
    bits = int(v[8])
    s = {name: int(bool(bits & bit)) for name, bit in BUTTONS.items()}
    f = lambda x: float(np.float32(x))  # noqa: E731
    s.update(button_bits=bits, left_axis=(f(v[0]), f(v[1])), right_axis=(f(v[2]), f(v[3])), left_grip=f(v[4]),
             right_grip=f(v[5]), left_trigger=f(v[6]), right_trigger=f(v[7]), l_active=int(v[9]), r_active=int(v[10]),
             received_monotonic=0.0, timestamp_ns=0)
    return s
