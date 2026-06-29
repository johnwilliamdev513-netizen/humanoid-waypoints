"""Frozen AMP locomotion policy wrapper for hierarchical race control.

Supports two checkpoint formats:

1. **skrl AMP agent** (``agent_*.pt``) — dict with ``policy`` and
   ``state_preprocessor`` modules saved by ``skrl.agents.torch.amp.AMP``.
2. **TorchScript export** (``exported/policy.pt``) — scripted preprocessor +
   policy produced by ``scripts/skrl/play.py``.

Inference returns deterministic policy mean actions (N, 64) for 99-dim AMP obs.
"""

from __future__ import annotations

import os
from typing import Protocol

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn


class _AmpActor(Protocol):
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Map (N, num_obs) AMP observations to (N, num_actions) mean actions."""


class _TorchScriptAmpActor(nn.Module):
    """Thin wrapper around a TorchScript AMP export."""

    def __init__(self, module: torch.jit.ScriptModule) -> None:
        super().__init__()
        self._module = module

    @torch.inference_mode()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        return self._module(obs)


class FrozenAmpActor(nn.Module):
    """Frozen skrl Gaussian AMP policy with RunningStandardScaler preprocessing."""

    NUM_OBS = 99
    NUM_ACTIONS = 64
    HIDDEN_DIMS = (512, 256, 128)

    def __init__(self, checkpoint_path: str, device: str) -> None:
        super().__init__()

        path = os.path.abspath(checkpoint_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"[FrozenAmpActor] AMP checkpoint not found: {path}\n"
                "Place agent_*.pt or exported/policy.pt under assets/policy/ll_policy/."
            )

        payload = torch.load(path, map_location=device, weights_only=False)
        if not isinstance(payload, dict) or "policy" not in payload:
            raise ValueError(
                f"[FrozenAmpActor] Expected skrl AMP checkpoint with 'policy' key: {path}"
            )

        from skrl.resources.preprocessors.torch import RunningStandardScaler
        from skrl.utils.model_instantiators.torch import gaussian_model

        obs_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.NUM_OBS,), dtype=np.float32
        )
        state_space = obs_space
        action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.NUM_ACTIONS,), dtype=np.float32
        )

        self.policy = gaussian_model(
            observation_space=obs_space,
            state_space=state_space,
            action_space=action_space,
            device=device,
            clip_actions=False,
            clip_log_std=True,
            min_log_std=-20.0,
            max_log_std=2.0,
            initial_log_std=-1.6,
            fixed_log_std=False,
            network=[
                {
                    "name": "net",
                    "input": "OBSERVATIONS",
                    "layers": list(self.HIDDEN_DIMS),
                    "activations": "elu",
                }
            ],
            output="ACTIONS",
        )
        self.policy.init_state_dict(role="policy")
        self.policy.load_state_dict(payload["policy"], strict=True)
        self.policy.eval()

        preproc_key = "state_preprocessor"
        if preproc_key not in payload:
            preproc_key = "observation_preprocessor"
        if preproc_key not in payload:
            raise KeyError(
                "[FrozenAmpActor] Checkpoint missing 'state_preprocessor' "
                f"(or 'observation_preprocessor'): {path}"
            )

        self.preprocessor = RunningStandardScaler(size=self.NUM_OBS, device=device)
        self.preprocessor.load_state_dict(payload[preproc_key], strict=True)
        self.preprocessor.eval()

        self.to(device)
        self.eval()
        self.requires_grad_(False)

        self.num_obs = self.NUM_OBS
        self.num_actions = self.NUM_ACTIONS

        print(
            f"[FrozenAmpActor] Loaded skrl checkpoint: num_obs={self.num_obs}, "
            f"num_actions={self.num_actions}, path={path}"
        )

    @torch.inference_mode()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        states = self.preprocessor(obs)
        result = self.policy.act({"states": states}, role="policy")
        if isinstance(result, tuple) and len(result) == 3:
            outputs = result[2]
        else:
            _, outputs = result
        return outputs["mean_actions"]


def load_frozen_amp_actor(checkpoint_path: str, device: str) -> _AmpActor:
    """Load a frozen AMP actor from skrl ``agent_*.pt`` or TorchScript ``policy.pt``."""
    path = os.path.abspath(checkpoint_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"[load_frozen_amp_actor] AMP policy not found: {path}"
        )

    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"[load_frozen_amp_actor] Failed to read checkpoint: {path}"
        ) from exc

    if isinstance(payload, dict) and "policy" in payload:
        return FrozenAmpActor(path, device)

    try:
        traced = torch.jit.load(path, map_location=device)
    except Exception as exc:
        raise ValueError(
            f"[load_frozen_amp_actor] Unsupported checkpoint format: {path}. "
            "Expected skrl agent_*.pt or TorchScript exported/policy.pt."
        ) from exc

    traced.eval()
    print(f"[load_frozen_amp_actor] Loaded TorchScript AMP actor: {path}")
    return _TorchScriptAmpActor(traced)
