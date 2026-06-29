"""G1 running race Gym environment registration."""

import gymnasium as gym

from . import agents, race_env_cfg

gym.register(
    id="Race-Waypoint-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": race_env_cfg.G1RaceEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RacePPORunnerCfg",
    },
)

gym.register(
    id="Race-Waypoint-G1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": race_env_cfg.G1RaceEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RacePPORunnerCfg",
    },
)

# Backward-compatible aliases (same waypoint task).
gym.register(
    id="Race-Oval-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": race_env_cfg.G1RaceEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RacePPORunnerCfg",
    },
)

gym.register(
    id="Race-Oval-G1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": race_env_cfg.G1RaceEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RacePPORunnerCfg",
    },
)
