"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Sim teleoperation and recording with HoloMotion V2 model_10000 as the only body controller.

* ``v2_body`` / ``hmv2_policy``  model_10000: its 1448 inputs from the robot state and the reference window, its 29 outputs
* ``controller``  the plumbing around it: buttons and modes, the 6-frame reference window, the heading alignment
* ``wire``        the ZMQ channel from the reference publisher (``obs65`` frames + the PICO controller sample)
* ``publisher``   the reference publisher: PICO body tracking -> SMPL -> GMR -> ``obs65`` (runs in the ``holomotion_teleop``
                  conda env, which has SMPL / GMR)

The model-free teleop pieces taken from HoloMotion (retargeter, ZMQ codec, PICO control map, Dex3 grip poses, robot config)
are in ``third_party/holomotion_teleop`` (see its SOURCE.md).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
VENDOR_DIR = Path(os.environ.get("HOLOMOTION_TELEOP_VENDOR_DIR", REPO_ROOT / "third_party" / "holomotion_teleop"))
ROBOT_CONFIG = VENDOR_DIR / "config" / "g1_29dof_holomotion.yaml"     # robot joint orders, default pose, stand-up gains

DEFAULT_REFERENCE_URI = "tcp://127.0.0.1:6001"
OBS65_TOPIC = b"obs65"
PICO_TOPIC = b"pico_ctrl"

#: Dex3 finger joints: natural order (thumb 0-2, index 0-1, middle 0-1) -> the MJCF order (thumb, middle, index)
DEX3_NATURAL_TO_MJCF = np.array([0, 1, 2, 5, 6, 3, 4], dtype=np.int64)


def ensure_vendor_path() -> None:
    """Make the model-free HoloMotion teleop pieces importable (holomotion_teleop_ros2)."""
    path = str(VENDOR_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)


def robot_yaml() -> dict:
    """The robot config (joint orders, default pose, stand-up gains)."""
    import yaml
    with open(ROBOT_CONFIG) as f:
        return yaml.safe_load(f)
