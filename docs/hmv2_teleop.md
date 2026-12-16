# HoloMotion V2 kitchen teleoperation

Use the G1 with Revo 2 hands for the kitchen A1–A5 sequence. The V2 agent uses
`model_10000` for both holding the start pose and tracking the operator.
The [v1.4 workflow](holomotion_v14_teleop.md) remains available for older sessions.

## Setup

1. Follow the [SIMPLE setup](../README.md) with Python 3.10, Git LFS, the SONIC and LeRobot
   dependencies, and the [decoupled WBC patch](../third_party/patches/README.md).
   Run from the checkout root with an editable install. Run `git lfs pull` to materialize
   the kitchen meshes and plate assets. Prepare SIMPLE's standard data, including
   `data/robots/g1/curobo/g1_29dof_with_dex3.yml`, the HSSD room and vMaterials.
   The G1 Revo 2 model and its wrist kinematics use the bundled
   `data/robots/g1_rot0_teleop_revo2/g1_rot0_teleop_revo2_v3.xml`.
2. [Get the V2 controller from NAS28](#v2-controller-on-nas28).
   The controller verifies the ONNX SHA-256 before inference. The tested simulation environment
   used MuJoCo 3.3.6, ONNX Runtime 1.23.2 on CPU, PyArrow 23.0.1 and pyzmq 27.1.0.
3. The publisher runs in a separate Python environment. The default is
   `~/miniconda3/envs/holomotion_teleop/bin/python`. Set `HOLOMOTION_TELEOP_PY` to override
   it and `SIMPLE_PY` to override the simulator's `.venv/bin/python`. Live tracking requires
   XRoboToolkit SDK and PC service, torch, SMPL-X, SMPLSim, GMR, mink and pyzmq.
   Set `HOLOMOTION_SMPL_DIR` to the directory containing `SMPL_NEUTRAL.pkl`.
   Connect the PICO headset and turn on body tracking.

### V2 controller on NAS28

The shared `model_10000` bundle is at `/mnt/nas28/alan.jiang/holomotion_models/v2/model_10000/`.
With NAS28 mounted, run these commands from the SIMPLE checkout root to copy the
bundle to the controller's default directory and verify it against the included checksums.

```bash
src=/mnt/nas28/alan.jiang/holomotion_models/v2/model_10000
dst=data/holomotion/v2_models/model_10000
mkdir -p "$dst" &&
  rsync -a "$src/" "$dst/" &&
  (cd "$dst" && sha256sum -c SHA256SUMS)
```

To use an existing copy, set `HOLOMOTION_V2_MODEL_DIR` to the absolute path of
the directory containing both files below. Use the bundled URDF for tracking.

| File | Expected SHA-256 |
| --- | --- |
| model_10000.onnx | `6bbefd9efb9a84ab52a86d1985c3fcef3cee1d8a40b14bdb43c0566d311dffda` |
| robot.urdf | `e8d94fc886fcaf76dd070008ed0617371c9a88b49e3d01c50bda54a7dc53ee05` |

## Record a session

```bash
scripts/teleop_hmv2.sh --scene kitchen --robot revo2 --record --slice A1-A5 \
    --setup-ranges lv3 --lean-record --viewer-hz 10 --no-fpv-window \
    --plate-colors solid5 --counter-solid --reference-clock stamp --pace even \
    --save-dir data/teleop_hmv2_solid5_kitchen_a1_a5_v2
```

The launcher starts a local ZMQ publisher on port 6001 and the simulation. Set
`REFERENCE_PORT` to change the port. Check for `reference window: 6 x 65` at startup.
One 65-value reference enters every 20 ms. Tracking follows the newest input by 100 ms.
Use `PIN_PCORES=0` or `PERF_PROFILE=0` to disable optional CPU affinity or power profile changes.

Other jobs keep running by default. On a dedicated machine, `--free-cpu-dry-run` lists
processes selected for cleanup. **Only use `--free-cpu` after reviewing the list.** It
can terminate unrelated CPU and GPU work owned by the same user, including unsaved jobs.
The cleanup helper requires psutil. Run one simulation at a time on a shared workstation.

| Input | Action |
| --- | --- |
| Y | Hand over from the held pose to motion tracking and start recording |
| Side grip | Close the thumb |
| Trigger | Close the full hand |
| Left menu + A | Save |
| Left menu + B | Discard the episode |
| Left menu + Y | Draw another setup |
| Left menu + both triggers | Retry the same setup |

The sequence covers approach, pickup, carry, pedal press and two wipe gestures.
The default pickup criterion requires holding the plate clear of other objects for 0.5 s.
The wipe criterion measures fingertip approaches and retreats over the open bin.
Use contact measurements separately when training on physical wiping.
The composed sequence starts at A1. Individual A2–A5 starts use pose banks derived
from earlier recordings with the v1.4 controller.

## Check a recording

```bash
L=data/teleop_hmv2_solid5_kitchen_a1_a5_v2/simple/G1WholebodyKitchenSinkTeleop-v0/level-3_pinhole
export MUJOCO_GL=egl
.venv/bin/python scripts/hmv2_checks/session_report.py "$L"
.venv/bin/python scripts/hmv2_checks/model_io_check.py "$L"
.venv/bin/python -m simple.cli.replay_hmv2 "$L" --all --no-gates
.venv/bin/python scripts/hmv2_checks/controller_replay_check.py "$L"
.venv/bin/python scripts/hmv2_checks/relabel_stages.py "$L"
```

The commands above leave labels unchanged. Review stage differences before using
`relabel_stages.py --apply`. Physics replay uses the recorded commands.
The controller check restores the recorded memory and compares physics states,
policy inputs and outputs at each step. Run inference checks on the recording
machine because CPU instruction sets can affect the last bits. A different asset
path can change the MuJoCo model hash even when all states match exactly.

The lean dataset contains actions, observations, metadata and replay logs.
`reference_actions` holds six rows of 65 values. `holomotion.policy_obs` contains
1,448 values. See `meta/holomotion_v2.json` for the model and observation terms.
Use `HOLOBRAIN_SIM_DIR` to select a different scene kit. The bundled kitchen is
the recording default. Replay can reuse the recorded scene path when it exists.

## Headless recording check

```bash
DUR=40 GATE_S=3 scripts/hmv2_checks/smoke.sh A1-A5 smoke_v2 13 \
    --plate-colors solid5 --counter-solid --reference-clock stamp --pace even
```

Use a fresh tag for each check. This script supplies synthetic operator input and
forces stage transitions on a timer. Keep its output under `data/teleop_v2_smoke/`
out of training and success metrics. Never set `KITCHEN_SLICE_GATE_TEST_S` for real collection.
