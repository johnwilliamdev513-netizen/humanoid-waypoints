# Humanoid Whole-Body Motion Control

[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.1.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/license/mit)

## Overview

This repository is an Isaac Lab extension for full-body humanoid control. It provides four reinforcement-learning tasks of increasing sophistication — from pure motion imitation to command-conditioned locomotion, hierarchical AMP locomotion, and waypoint-path racing.

**Four RL tasks are provided:**

| Task | Env ID | Backend | Summary |
|---|---|---|---|
| Motion Tracking | `Tracking-Flat-G1-v0` | RSL-RL PPO | DeepMimic-style reference-motion tracking on G1 / SMPL |
| Velocity Locomotion | `Velocity-Flat-G1-v0` | RSL-RL PPO | Command-conditioned walking / turning / strafing with heuristic rewards |
| Hierarchical AMP Locomotion | `Velocity-AMP-Flat-G1-v0` | skrl AMP | Frozen tracker + trained AMP actor with human motion prior |
| **Waypoint Running Race** | `Race-Waypoint-G1-v0` | RSL-RL PPO | Frozen 2-level policy stack + trained race policy on procedural waypoint paths |

### Motion Tracking

Full-body reference-motion tracking on the Unitree G1 and SMPL humanoid. A DeepMimic-style reward tracks per-frame joint positions, velocities, body poses, and end-effector positions from curated `.npz` motion clips.

### Velocity-Command Locomotion

Command-conditioned walking, turning, and strafing on the full-body G1. The policy receives an `(vx, vy, ω_z)` velocity command and is rewarded for tracking it while maintaining a natural upright posture. No motion reference is required.

### Hierarchical AMP Velocity Locomotion

A **two-level hierarchical controller** combines a frozen pre-trained tracking policy (low level) with a trained high-level AMP actor (high level):

- The **high-level actor** (64-dim output, trained with skrl AMP) receives the 99-dim locomotion observation and emits a reference frame: anchor pose offset, anchor orientation, joint-position residuals, and reference joint velocities.
- A **frozen rsl_rl tracking policy** (low level) receives the decoded 160-dim reference and outputs 29 joint-position targets.
- A **conditional AMP discriminator** scores on-policy motion transitions against curated human walk/run/stop clips, conditioned on the commanded velocity `(vx, vy, ω_z)`.

### Waypoint Running Race

A **three-level hierarchical controller** for sequential waypoint navigation on flat ground:

```
Race policy (3-dim: vx, vy, ω_z)          ← trained with RSL-RL PPO @ 10 Hz
  → Frozen AMP loco actor (skrl checkpoint)   ← 50 Hz (matches AMP training)
  → Frozen tracking policy                ← 50 Hz (matches tracking training)
  → G1 physics @ 200 Hz
```

The trainable race policy outputs velocity commands. Two frozen policies (AMP locomotion + tracking) are chained inside `FrozenLocoChainAction`. Each episode uses a procedurally generated path of waypoints (2–5 m spacing). **Success** requires visiting all waypoints in order (10 during training; more at play time).

For sim-to-sim and sim-to-real deployment of the tracking task, refer to [motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller).

---

## Installation

**1. Install Isaac Lab v2.1.0** following the [official installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html). Conda installation is recommended.

**2. Clone this repository** (outside the `IsaacLab` source tree, or as an extension under `IsaacLab/source/`):

```bash
git clone <your-repo-url> task_humanoid_running
cd task_humanoid_running
```

**3. Download robot description files:**

```bash
curl -L -o unitree_description.tar.gz \
  https://storage.googleapis.com/qiayuanl_robot_descriptions/unitree_description.tar.gz && \
tar -xzf unitree_description.tar.gz \
  -C source/whole_body_tracking/whole_body_tracking/assets/ && \
rm unitree_description.tar.gz
```

**4. Install the package:**

```bash
python -m pip install -e source/whole_body_tracking
```

**5. Install skrl** (required only for the AMP locomotion task):

```bash
pip install "skrl>=1.4.3"
```

**6. Verify frozen policy assets** (required for AMP locomotion and the race task):

```
assets/policy/tracking/walk_run_sprint.pt          # frozen tracking policy
assets/policy/ll_policy/agent_38500.pt             # skrl AMP locomotion checkpoint (race task)
assets/running_track.usd                           # oval track scene (race task)
```

---

## Assets

```
assets/
├── running_track.usd          # Oval track USD (20 m × 10 m outer, ~2.5 m running surface)
├── running_track.png          # Track layout reference
├── rule.png                   # Race rules (counterclockwise, start position)
├── motions/                   # Motions (.npz) for tracking / AMP
└── policy/
    ├── tracking/
    │   └── walk_run_sprint.pt # Frozen low-level tracker (29-dim joint targets)
    └── ll_policy/
        └── agent_38500.pt       # skrl AMP locomotion actor (99-dim → 64-dim)
```

---

## Motion Datasets

### Tracking task

Reference motions must be retargeted to the G1 or SMPL skeleton and stored in generalised coordinates (`.csv` format). Supported sources:

| Dataset | Source |
|---|---|
| LAFAN1 (Unitree-retargeted) | [HuggingFace](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) |

Convert retargeted `.csv` files with `scripts/csv_to_npz.py`. Required NPZ keys:

```
dof_names, body_names
dof_positions, dof_velocities
body_positions, body_rotations          # wxyz quaternions
body_linear_velocities, body_angular_velocities
fps
```

---

## Workflow — Motion Tracking

### Step 1 — Convert CSV to NPZ

```bash
python scripts/csv_to_npz.py \
  --input_file path/to/motion.csv \
  --input_fps 30 \
  --output_name my_motion \
  --headless
```

### Step 2 — Replay Motion

```bash
python scripts/replay_npz.py \
  --motion_file path/to/motion.npz
```

### Step 3 — Train

```bash
python scripts/rsl_rl/train.py \
  --task Tracking-Flat-G1-v0 \
  --motion_file path/to/motion.npz \
  --headless
```

### Step 4 — Evaluate

```bash
python scripts/rsl_rl/play.py \
  --task Tracking-Flat-G1-v0 \
  --motion_file path/to/motion.npz \
  --num_envs 2
```

Checkpoints are saved under `logs/rsl_rl/<experiment_name>/<timestamp>/`.

---

## Workflow — Velocity-Command Locomotion

```bash
# Train
python scripts/rsl_rl/train.py \
  --task Velocity-Flat-G1-v0 \
  --headless

# Evaluate
python scripts/rsl_rl/play.py \
  --task Velocity-Flat-G1-v0 \
  --num_envs 16
```

---

## Workflow — Hierarchical AMP Velocity Locomotion

The `Velocity-AMP-Flat-G1-v0` task trains a high-level AMP actor on top of a frozen tracking policy.

**Prerequisites:**

1. Frozen tracker at `assets/policy/tracking/walk_run_sprint.pt` (train via Motion Tracking workflow).
2. Curated AMP clips under `assets/amp_locomotion/`.

**Simulation:** physics dt 0.005 s, decimation 4 → **50 Hz control**, episode 20 s, 4096 envs.

### Staged training

| Stage | `vx` (m/s) | `vy` (m/s) | `ω_z` (rad/s) | Purpose |
|---|---|---|---|---|
| 0 | [−0.5, 0.5] | [−0.3, 0.3] | [−0.5, 0.5] | Bootstrap at low speed |
| 1 | [−1.0, 2.0] | [−0.5, 0.5] | [−1.5, 1.5] | Full command envelope |
| 2 | [−1.0, 2.0] | [−0.3, 0.3] | [−1.5, 1.5] | Domain randomisation ramp |
| 3 | [−1.0, 2.0] | [−0.5, 0.5] | [−1.5, 1.5] | Full run regime |

**Stage 0:**

```bash
python scripts/skrl/train.py \
  --task Velocity-AMP-Flat-G1-v0 \
  --stage 0 \
  --motion_manifest assets/amp_locomotion/ \
  --tracking_checkpoint assets/policy/tracking/walk_run_sprint.pt \
  --headless
```

**Stage 1+** (resume from previous checkpoint):

```bash
python scripts/skrl/train.py \
  --task Velocity-AMP-Flat-G1-v0 \
  --stage 1 \
  --motion_manifest assets/amp_locomotion/ \
  --tracking_checkpoint assets/policy/tracking/walk_run_sprint.pt \
  --checkpoint logs/skrl/g1_amp_velocity/<stage0_run>/checkpoints/best_agent.pt \
  --headless
```

### Evaluate

```bash
python scripts/skrl/play.py \
  --task Velocity-AMP-Flat-G1-Play-v0 \
  --tracking_checkpoint assets/policy/tracking/walk_run_sprint.pt \
  --num_envs 16
```

Checkpoints: `logs/skrl/g1_amp_velocity/<timestamp>_amp_stage<N>/`.

Monitor with:

```bash
tensorboard.main --logdir logs/skrl/g1_amp_velocity
```

---

## Workflow — Waypoint Running Race

The `Race-Waypoint-G1-v0` task trains a compact race policy that follows procedurally generated waypoint paths on flat ground.

**Prerequisites** (both frozen; weights are never updated during race training):

| Asset | Path |
|---|---|
| Frozen AMP locomotion actor (skrl) | `assets/policy/ll_policy/agent_38500.pt` |
| Frozen tracking policy | `assets/policy/tracking/walk_run_sprint.pt` |

**Simulation:** physics dt 0.005 s (200 Hz), env decimation 20 → **10 Hz race policy**; frozen AMP + tracker at **50 Hz**; episode **60 s** training (10 waypoints), default **256 envs**.

**Navigation rules:**

| Rule | Value |
|---|---|
| Waypoints per episode (train) | 10 |
| Waypoint spacing | 2–5 m (random) |
| Reach radius | 1.0 m |
| Corridor half-width (segment deviation) | 1.0 m |
| Policy observes | Next 3 waypoint XY offsets (body frame) |

### Train

```bash
python scripts/rsl_rl/train.py \
  --task Race-Waypoint-G1-v0 \
  --headless
```

Checkpoints: `logs/rsl_rl/g1_race_waypoint/<timestamp>/`.

### Evaluate

```bash
python scripts/rsl_rl/play.py \
  --task Race-Waypoint-G1-Play-v0 \
  --num_envs 16 \
  --num_waypoints 40
```

**Smoke test** (constant velocity command):

```bash
python scripts/rsl_rl/play.py \
  --task Race-Waypoint-G1-Play-v0 \
  --fixed_cmd 1.0,0.0,0.0 \
  --num_envs 4
```

Monitor with:

```bash
tensorboard.main --logdir logs/rsl_rl/g1_race_waypoint
```

Legacy env IDs `Race-Oval-G1-v0` / `Race-Oval-G1-Play-v0` are aliases for the same waypoint task.

---

## Registered Environments

| Task ID | Robot | RL Backend | Description |
|---|---|---|---|
| `Tracking-Flat-G1-v0` | Unitree G1 | RSL-RL PPO | Full-state motion tracking |
| `Tracking-Flat-G1-Wo-State-Estimation-v0` | Unitree G1 | RSL-RL PPO | Motion tracking without state estimation |
| `Tracking-Flat-G1-Low-Freq-v0` | Unitree G1 | RSL-RL PPO | Motion tracking at 25 Hz |
| `Tracking-Flat-Walk-Humanoid-v0` | SMPL Humanoid | RSL-RL PPO | Walk-forward tracking |
| `Tracking-Flat-WalkBack-Humanoid-v0` | SMPL Humanoid | RSL-RL PPO | Walk-backward tracking |
| `Tracking-Flat-WalkBox-Humanoid-v0` | SMPL Humanoid | RSL-RL PPO | Walk with box carry |
| `Velocity-Flat-G1-v0` | Unitree G1 | RSL-RL PPO | Velocity-command locomotion |
| `Velocity-AMP-Flat-G1-v0` | Unitree G1 | skrl AMP | Hierarchical AMP locomotion (training) |
| `Velocity-AMP-Flat-G1-Play-v0` | Unitree G1 | skrl AMP | Hierarchical AMP locomotion (evaluation) |
| **`Race-Waypoint-G1-v0`** | Unitree G1 | RSL-RL PPO | **Waypoint race (training)** |
| **`Race-Waypoint-G1-Play-v0`** | Unitree G1 | RSL-RL PPO | **Waypoint race (evaluation)** |

---

## Code Structure

```
task_humanoid_running/
├── assets/
│   ├── running_track.usd              # Oval track scene
│   ├── running_track.png              # Track layout reference
│   ├── rule.png                       # Race rules
│   ├── motions/                       # Motions (.npz)
│   └── policy/
│       ├── tracking/walk_run_sprint.pt
│       └── ll_policy/agent_38500.pt
│
├── scripts/
│   ├── csv_to_npz.py                  # CSV → NPZ preprocessing
│   ├── replay_npz.py                  # Visualise motion in Isaac Sim
│   ├── rsl_rl/
│   │   ├── train.py                   # RSL-RL PPO training (tracking, velocity, race)
│   │   └── play.py                    # RSL-RL evaluation & ONNX export
│   └── skrl/
│       ├── train.py                   # skrl AMP training (4-stage curriculum)
│       └── play.py                    # skrl AMP evaluation
│
└── source/whole_body_tracking/whole_body_tracking/
    ├── robots/
    │   ├── g1.py                      # G1 ArticulationCfg, PD gains, action scales
    │   └── smpl.py                    # SMPL humanoid config
    ├── tasks/
    │   ├── tracking/                  # Motion-tracking task (DeepMimic-style)
    │   ├── locomotion/                # Velocity + hierarchical AMP locomotion
    │   │   ├── amp_env.py             # LocomotionAmpEnv (2-level hierarchy)
    │   │   ├── frozen_tracker.py      # FrozenTracker wrapper
    │   │   └── config/g1/             # G1 env + skrl/rsl_rl agent configs
    │   └── race/                      # Waypoint running race task
    │       ├── race_env_cfg.py        # Base RaceEnvCfg (scene, obs, rewards, terminations)
    │       ├── mdp/
    │       │   ├── actions.py         # FrozenLocoChainAction (3-level frozen stack)
    │       │   ├── waypoints.py       # WaypointManager + procedural paths
    │       │   ├── events.py          # Path sampling + spawn at wp0
    │       │   ├── observations.py    # next_waypoints_b (body frame)
    │       │   ├── rewards.py         # progress, corridor, waypoint bonuses
    │       │   └── terminations.py    # mission_complete, path_deviation
    │       └── config/g1/
    │           ├── race_env_cfg.py    # G1RaceEnvCfg + policy paths
    │           ├── __init__.py        # Gym registration
    │           └── agents/
    │               └── rsl_rl_ppo_cfg.py  # G1RacePPORunnerCfg [256,128,64]
    └── utils/
        ├── exporter.py                # ONNX export
        ├── skrl_runner.py             # skrl AMP runner
        └── amp_agent.py                 # AMP reward logging
```

---

## Technical Reference — Waypoint Running Race

### Architecture

```
Race policy (trained, RSL-RL PPO)
  Input : 18-dim race obs
  Output: 3-dim velocity command (vx, vy, ω_z)
        │
        ▼
Frozen AMP loco actor (skrl agent_*.pt, frozen)
  Input : 99-dim locomotion obs (includes velocity cmd + last joint action)
  Output: 64-dim HL reference frame  →  clamped to [−2.5, 2.5]
        │
        ▼  decode reference
  anchor_pos_b (3)  ← action[0:3]  × 0.2 m
  anchor_ori_6d (6) ← rotvec_to_6d(action[3:6] × 0.5 rad)
  ref_joint_pos(29) ← default_pose + action[6:35] × 0.2 rad
  ref_joint_vel(29) ← action[35:64] × 0.5 rad/s
        │
        ▼
Frozen tracking policy (rsl_rl .pt, frozen)
  Input : 160-dim tracker obs
  Output: 29-dim joint position targets
        │
        ▼
G1 physics @ 200 Hz (race policy @ 10 Hz, frozen stack @ 50 Hz)
```

Both frozen policies are loaded and chained inside `FrozenLocoChainAction` (`tasks/race/mdp/actions.py`). The race policy only sees the standard manager-based observation/reward interface.

### Race Policy Observation — 18-dim

| Component | Dim | Notes |
|---|---|---|
| `next_waypoints_b` | 6 | Body-frame XY to current + next 2 waypoints |
| `base_lin_vel` | 3 | Body-frame linear velocity |
| `base_ang_vel` | 3 | Body-frame angular velocity |
| `projected_gravity` | 3 | Gravity direction in body frame |
| `last_action` | 3 | Previous velocity command |
| **Total** | **18** | Critic receives the same obs without noise |

### Reward Structure

| Term | Weight | Role |
|---|---|---|
| `waypoint_distance_progress` | +5.0 | Dense progress toward current waypoint |
| `segment_forward_velocity` | +2.0 | Velocity along segment / toward target |
| `corridor_alignment` | −0.5 | Stay near segment centerline |
| `corridor_margin_penalty` | −1.0 | Penalty near 1 m corridor edge |
| `waypoint_reached_bonus` | +10.0 | Sparse bonus per waypoint captured |
| `mission_complete_bonus` | +50.0 | All waypoints reached |
| `velocity_smoothness` | −0.002 | Action smoothness (10 Hz scaled) |
| `flat_orientation_l2` | −0.5 | Stay upright |
| `time_penalty` | −0.05 | Episode urgency |
| `fall_penalty` | −10.0 | On `robot_fallen` |
| `timeout_penalty` | −5.0 | On `time_out` |
| `deviation_penalty` | −5.0 | On `path_deviation` |

### Terminations

| Term | Condition |
|---|---|
| `mission_complete` | All waypoints reached in order (success) |
| `path_deviation` | `\|lateral_offset\| > 1.0 m` from active segment |
| `robot_fallen` | Base height / tilt limits |
| `time_out` | Episode length exceeded |

### PPO Hyperparameters (`G1RacePPORunnerCfg`)

| Parameter | Value |
|---|---|
| Network | Actor/critic MLP `[256, 128, 64]` ELU |
| Rollouts | 24 steps / env / update |
| Max iterations | 5,000 |
| Learning rate | 1×10⁻⁴ (KL-adaptive) |
| Init action noise std | 0.5 |
| Experiment name | `g1_race_waypoint` |

---

## Technical Reference — Hierarchical AMP Locomotion

### Architecture

```
Velocity command (vx, vy, ω_z)
        │
        ▼
High-Level AMP Actor (trained, skrl)
  MLP [512, 256, 128] ELU
  Input : 99-dim policy obs
  Output: 64-dim reference frame
        │
        ▼  decode
Frozen Tracking Policy (weights fixed)
  MLP [512, 256, 128] ELU + obs normalizer
  Input : 160-dim tracker obs
  Output: 29-dim joint position targets
        │
        ▼
Physics @ 200 Hz (policy step @ 50 Hz, G1 robot)
```

### Policy Observation — 99-dim

| Component | Dim |
|---|---|
| `base_lin_vel` | 3 |
| `base_ang_vel` | 3 |
| `projected_gravity` | 3 |
| `velocity_commands` | 3 |
| `joint_pos` | 29 |
| `joint_vel` | 29 |
| `last_tracker_action` | 29 |
| **Total** | **99** |

### AMP Observation — 172-dim (2 frames × 86-dim)

Per frame: 29 dof pos + 29 dof vel + 1 height + 6 root orientation + 3 lin vel + 3 ang vel + 12 key-body positions + 3 context vel = **86-dim**.

### Task Rewards (AMP)

| Term | Weight |
|---|---|
| `track_lin_vel_xy` | +3.0 |
| `track_ang_vel_z` | +1.0 |
| `lin_vel_z_l2` | −3.0 |
| `ang_vel_xy_l2` | −0.15 |
| `flat_orientation_l2` | −1.0 |
| `action_rate_l2` | −0.05 |
| `action_l2` | −0.005 |
| `joint_limit` | −1.0 |
| `undesired_contacts` | −1.5 |
| `feet_slide` | −0.1 |

Combined with AMP style reward: `r_combined = w_task × r_task + w_style × r_style`.

---

## G1 Robot Configuration

Default rates for tracking and AMP locomotion tasks. The race task uses a **10 Hz** trainable race policy with the frozen AMP + tracking stack at **50 Hz**.

| Property | Value |
|---|---|
| DOF | 29 |
| Spawn height | 0.76 m |
| Physics dt | 0.005 s (200 Hz) |
| Control dt | 0.020 s (decimation 4) |
| Control frequency | 50 Hz (tracking / AMP); race policy alone is 10 Hz |
| Actuator model | Implicit PD (10 Hz natural frequency) |
| Self-collisions | Enabled |
| Soft joint-limit factor | 0.9 |

---

## License

MIT License. See repository license file for details.
