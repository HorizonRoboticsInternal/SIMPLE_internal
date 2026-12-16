# HoloMotion teleop pieces used by the model_10000 sim teleop (model-free)

Taken unchanged from HoloMotion (robot-lab-internal/open-source/holomotion, branch `feat/v14-teleop-collection`, commit
`a465fd83`, 2026-09-22) on 2026-12-11. The V2 entry points use this subset. Legacy entry points still use third_party/holomotion_v14. None of these files loads or runs a network.

| file | from | used for |
|---|---|---|
| `holomotion_teleop_ros2/converter.py` | `holomotion_teleop_ros2/converter.py` | PICO body -> SMPL -> GMR retargeter (the publisher) |
| `holomotion_teleop_ros2/latest_obs_zmq.py` | same | the ZMQ `obs65` wire format |
| `holomotion_teleop_ros2/pico_control.py` | `humanoid_policy/v141_pico_control.py` | PICO controller sample, button bits |
| `holomotion_teleop_ros2/pico_dex3_gripper.py` | `holomotion_peripherals_ros2/pico_dex3_gripper.py` | Dex3 grip open / close poses |
| `config/g1_29dof_holomotion.yaml` | `config/g1_29dof_holomotion.yaml` | robot joint orders, default pose, stand-up gains |
| `backpack/backpack_link.STL` | branch `feat/g1-payload-multi-urdf-dual-mujoco-eval`, `assets/robots/unitree/G1/g1_with_hand_0715_backpack/meshes/` | the backpack body on the robot |

The controller logic model_10000 needs (buttons and modes, reference window, heading alignment) is
`src/simple/teleop/hmv2/controller.py`.
