#!/usr/bin/env python

import numpy as np

from ray.rllib.callbacks.callbacks import RLlibCallback


class PPOCallbacks(RLlibCallback):
    def on_episode_start(self, *, episode, **kwargs):
        episode.custom_data["heading_deviation"] = []

    def on_episode_step(self, *, episode, env, env_index, **kwargs):
        heading_deviation = env.envs[env_index].unwrapped.experiment.last_heading_deviation
        if heading_deviation > 0:
            episode.custom_data["heading_deviation"].append(heading_deviation)

    def on_episode_end(self, *, episode, metrics_logger, **kwargs):
        heading_deviation = episode.custom_data["heading_deviation"]
        if len(heading_deviation) > 0:
            heading_deviation = np.mean(heading_deviation)
        else:
            heading_deviation = 0
        metrics_logger.log_value("heading_deviation", heading_deviation, reduce="mean", window=100)
