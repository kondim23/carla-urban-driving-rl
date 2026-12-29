#!/usr/bin/env python

from collections import defaultdict

import numpy as np

from ray.rllib.callbacks.callbacks import RLlibCallback

from ppo_implementation.ppo_lane_change import SIDES
from ppo_implementation.ppo_navigator import NEXT_TURNS
from ppo_implementation.ppo_reward import LIGHTS
from ppo_implementation.ppo_route import COMMANDS
from ppo_implementation.ppo_turn_area import TurnArea


class PPOCallbacks(RLlibCallback):
    def on_episode_start(self, *, episode, **kwargs):
        episode.custom_data["heading_deviation"] = []
        episode.custom_data["speed"] = []
        episode.custom_data["reward_terms"] = defaultdict(float)

    def on_episode_step(self, *, episode, env, env_index, metrics_logger, **kwargs):
        env = env.envs[env_index].unwrapped
        experiment = env.experiment
        episode.custom_data["speed"].extend(experiment.decision_speeds)

        # To compare trainings with a different number of ticks per decision
        seconds = len(experiment.decision_speeds) * env.config["carla"]["timestep"]
        metrics_logger.log_value("driven_seconds", seconds, reduce="sum")
        metrics_logger.log_value("driven_seconds_total", seconds, reduce="lifetime_sum")

        # How many decisions had each direction, state of the traffic light and signal for a lane change as input
        observation = episode.get_observations(-2)  # the last one belongs to the next decision
        for key, names in (("command", COMMANDS), ("light", LIGHTS), ("lane_change", SIDES),
                           ("next_turn", NEXT_TURNS)):
            if isinstance(observation, dict) and key in observation:
                for name, value in zip(names, observation[key]):
                    metrics_logger.log_value("decisions_{}_{}".format(key, name.lower()), float(value), reduce="sum")

        for name, value in experiment.decision_terms.items():
            episode.custom_data["reward_terms"][name] += value

        heading_deviation = experiment.last_heading_deviation
        if heading_deviation > 0:
            episode.custom_data["heading_deviation"].append(heading_deviation)

    def on_episode_end(self, *, episode, env, env_index, metrics_logger, **kwargs):
        env = env.envs[env_index].unwrapped
        speed = np.array(episode.custom_data["speed"])  # km/h, one value per tick
        values = {
            "speed_kmh": speed.mean(),
            "distance_m": speed.sum() / 3.6 * env.config["carla"]["timestep"],
            "collision_rate": float(env.experiment.collision),
            "idle_rate": float(env.experiment.done_time_idle),
            "off_road_rate": float(env.experiment.done_off_road),
            "red_light_rate": float(env.experiment.done_red_light),
            "at_end_rate": float(env.experiment.done_at_end),
        }
        area = getattr(env.experiment.reward_v2, "green_area", None)
        side = getattr(area, "asked", None)
        if side is not None:  # lane changes: how many signals there were, and how many the car followed to the end
            kind = "signal_{}_{}".format("at_start" if area.from_start else "later", side)
            metrics_logger.log_value(kind, 1.0, reduce="sum")
            metrics_logger.log_value(kind + "_finished", float(area.changed), reduce="sum")
            metrics_logger.log_value("signal_starts_from_m", env.core.signal_starts.nearest, reduce="mean")
        if isinstance(area, TurnArea):  # turns: how many there were, and how many the car finished on its line
            metrics_logger.log_value("turn_" + area.command, 1.0, reduce="sum")
            metrics_logger.log_value("turn_{}_finished".format(area.command), float(area.at_end), reduce="sum")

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
