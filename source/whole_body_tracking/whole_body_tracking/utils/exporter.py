# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os

import onnx

from isaaclab.envs import ManagerBasedRLEnv

from whole_body_tracking.tasks.tracking.mdp import MotionCommand


def list_to_csv_str(arr, *, decimals: int = 3, delimiter: str = ",") -> str:
    fmt = f"{{:.{decimals}f}}"
    return delimiter.join(
        fmt.format(x) if isinstance(x, (int, float)) else str(x) for x in arr
    )


def _resolve_default_joint_pos(robot_data) -> list[float]:
    """Return nominal default joint positions for ONNX deployment metadata."""
    nominal = getattr(robot_data, "default_joint_pos_nominal", None)
    if nominal is not None:
        return nominal.cpu().tolist()
    return robot_data.default_joint_pos[0].cpu().tolist()


def _resolve_action_scale(env: ManagerBasedRLEnv) -> list[float]:
    """Return per-action scaling used by the environment's primary action term."""
    active_terms = env.action_manager.active_terms
    if "joint_pos" in active_terms:
        return env.action_manager.get_term("joint_pos")._scale[0].cpu().tolist()
    if "frozen_loco_chain" in active_terms:
        # Race policy outputs raw (vx, vy, wz) velocity commands.
        return [1.0, 1.0, 1.0]

    for name in active_terms:
        term = env.action_manager.get_term(name)
        scale = getattr(term, "_scale", None)
        if scale is not None:
            return scale[0].cpu().tolist()

    raise ValueError(
        f"Could not resolve action scale for action terms: {active_terms}. "
        "Expected 'joint_pos', 'frozen_loco_chain', or an action term with a _scale attribute."
    )


def attach_onnx_metadata(env: ManagerBasedRLEnv, run_path: str, path: str, filename="policy.onnx") -> None:
    """Embed deployment metadata into an already-exported ONNX policy file.

    Works for motion-tracking, velocity-locomotion, and race tasks.  Motion-specific
    fields (anchor_body_name, body_names) are only included when the environment
    uses a MotionCommand.
    """
    onnx_path = os.path.join(path, filename)

    observation_names = env.observation_manager.active_terms["policy"]
    observation_history_lengths: list[int] = []

    if env.observation_manager.cfg.policy.history_length is not None:
        observation_history_lengths = [env.observation_manager.cfg.policy.history_length] * len(observation_names)
    else:
        for name in observation_names:
            term_cfg = env.observation_manager.cfg.policy.to_dict()[name]
            history_length = term_cfg["history_length"]
            observation_history_lengths.append(1 if history_length == 0 else history_length)

    robot_data = env.scene["robot"].data
    metadata = {
        "run_path": run_path,
        "joint_names": robot_data.joint_names,
        "joint_stiffness": robot_data.joint_stiffness[0].cpu().tolist(),
        "joint_damping": robot_data.joint_damping[0].cpu().tolist(),
        "default_joint_pos": _resolve_default_joint_pos(robot_data),
        "command_names": env.command_manager.active_terms,
        "observation_names": observation_names,
        "observation_history_lengths": observation_history_lengths,
        "action_scale": _resolve_action_scale(env),
    }

    if "motion" in env.command_manager.active_terms:
        motion_cmd: MotionCommand = env.command_manager.get_term("motion")
        metadata["anchor_body_name"] = motion_cmd.cfg.anchor_body_name
        metadata["body_names"] = motion_cmd.cfg.body_names

    model = onnx.load(onnx_path)

    for k, v in metadata.items():
        entry = onnx.StringStringEntryProto()
        entry.key = k
        entry.value = list_to_csv_str(v) if isinstance(v, list) else str(v)
        model.metadata_props.append(entry)

    onnx.save(model, onnx_path)
