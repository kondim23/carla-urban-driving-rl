#!/usr/bin/env python

from collections import defaultdict

import numpy as np

from ray.rllib.callbacks.callbacks import RLlibCallback


class PPOCallbacks(RLlibCallback):
    def on_episode_start(self, *, episode, **kwargs):
        episode.custom_data["heading_deviation"] = []
        episode.custom_data["speed"] = []
        episode.custom_data["reward_terms"] = defaultdict(float)

    def on_episode_step(self, *, episode, env, env_index, **kwargs):
        experiment = env.envs[env_index].unwrapped.experiment
        episode.custom_data["speed"].append(experiment.last_velocity)

        for name, value in experiment.reward_terms.items():
            episode.custom_data["reward_terms"][name] += value

        heading_deviation = experiment.last_heading_deviation
        if heading_deviation > 0:
            episode.custom_data["heading_deviation"].append(heading_deviation)

    def on_episode_end(self, *, episode, env, env_index, metrics_logger, **kwargs):
        env = env.envs[env_index].unwrapped
        speed = np.array(episode.custom_data["speed"])  # km/h, one value per step
        values = {
            "speed_kmh": speed.mean(),
            "distance_m": speed.sum() / 3.6 * env.config["carla"]["timestep"],
            "collision_rate": float(env.experiment.collision),
            "idle_rate": float(env.experiment.done_time_idle),
            "off_road_rate": float(env.experiment.done_off_road),
        }
        for name, value in episode.custom_data["reward_terms"].items():
            values["reward_" + name] = value  # sum of the episode, not scaled

        for name, value in values.items():
            # Mean of the episodes of one training iteration
            metrics_logger.log_value(name, value, reduce="mean")

        heading_deviation = episode.custom_data["heading_deviation"]
        if len(heading_deviation) > 0:
            heading_deviation = np.mean(heading_deviation)
        else:
            heading_deviation = 0
        metrics_logger.log_value("heading_deviation", heading_deviation, reduce="mean", window=100)
