#!/usr/bin/env python3
"""Which of the kitchen's plate types have been operated in an atomic-slice dataset (A1: stood in front of, A2: lifted,
A3-A5: in the hand), and which are left.

    .venv/bin/python scripts/hmv2_checks/plate_coverage.py <level dir> [--plates 50]

The same count the teleop keeps (simple.teleop.hmv2.plate_cover): its new setups load the least-operated types and
the headset shows this as a panel.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from simple.teleop.hmv2 import plate_cover as PC  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("level_dir"); ap.add_argument("--plates", type=int, default=50)
a = ap.parse_args()
cov = PC.coverage(a.level_dir, a.plates)
print(PC.summary(cov))
for ep, name, t, how in cov["episodes"]:
    print(f"  episode {ep:3d}: {name} = type {t:2d}  ({how})")
if cov["unknown"]:
    print("  no operated plate:", ", ".join(map(str, cov["unknown"])))
