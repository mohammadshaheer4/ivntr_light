"""Debug script: collect a few Obstruction2D planner episodes with video recording.

Wraps the env in `MultiEnvRecordVideo` (the same wrapper used for evaluation
videos in `pipelines/eval_episode.py`) so you can watch what the planner/skills
are actually doing when `collect_data` fails to produce trajectories.

Usage:
    python scripts/debug_collect_obstruction2d.py
"""

import logging

from skill_refactor import register_all_environments
from skill_refactor.approaches.pure_tamp import PureTAMPApproach
from skill_refactor.args import reset_config
from skill_refactor.benchmarks.obstruction_2d.obstruction_2d import (
    Obstruction2DRLTAMPSystem,
)
from skill_refactor.benchmarks.wrappers import MultiEnvRecordVideo
from skill_refactor.settings import CFG

register_all_environments()

reset_config(
    {
        "num_envs": 1,
        "debug_env": False,
        "max_env_steps": 240,
        "num_train_episodes_planner": 1,
        "control_mode": "pd_joint_delta_pos",
        "loglevel": logging.INFO,
    }
)
logging.basicConfig(level=CFG.loglevel, format="%(message)s")

tamp_system = Obstruction2DRLTAMPSystem.create_default(render_mode="rgb_array", seed=42)
approach = PureTAMPApproach(system=tamp_system, seed=CFG.seed)

envs = MultiEnvRecordVideo(
    env=tamp_system.env,
    video_folder="videos/obstruction2d_collect_debug",
    episode_trigger=lambda episode_id: True,  # record every episode
)

train_data = approach.collect_data(envs=envs)
envs.close()

logging.info(f"Collected {len(train_data)} trajectories.")
logging.info("Videos saved under videos/obstruction2d_collect_debug/")
