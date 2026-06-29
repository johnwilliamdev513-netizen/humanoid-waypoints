"""Running race task package.

Registers the following Gym environments:
- ``Race-Waypoint-G1-v0``       — 256-env training with the Unitree G1
- ``Race-Waypoint-G1-Play-v0``  — 16-env evaluation variant

Legacy aliases ``Race-Oval-G1-v0`` / ``Race-Oval-G1-Play-v0`` point to the same task.

Usage::

    python scripts/rsl_rl/train.py --task Race-Waypoint-G1-v0
    python scripts/rsl_rl/play.py  --task Race-Waypoint-G1-Play-v0 --checkpoint <path>
"""

from .config.g1 import *  # noqa: F401,F403  (triggers gym.register calls)
