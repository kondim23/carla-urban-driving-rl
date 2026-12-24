#!/usr/bin/env python

from __future__ import print_function

import gymnasium as gym

from rllib_integration.carla_core import CarlaCore


class CarlaEnv(gym.Env):
    """
    This is a carla environment, responsible of handling all the CARLA related steps of the training.
    """

    def __init__(self, config):
        """Initializes the environment"""
        self.config = config

        self.experiment = self.config["experiment"]["type"](self.config["experiment"])
        self.action_space = self.experiment.get_action_space()
        self.observation_space = self.experiment.get_observation_space()

        self.core = CarlaCore(self.config['carla'])
        self.core.setup_experiment(self.experiment.config)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # Reset sensors hero and experiment
        self.hero = self.core.reset_hero(self.experiment.config["hero"])
        self.experiment.reset()

        # Tick once and get the observations
        sensor_data = self.core.tick(None, meanwhile=lambda: self.experiment.update(self.core))
        observation, info = self.experiment.get_observation(sensor_data)

        return observation, info

    def step(self, action):
        """Computes one tick of the environment in order to return the new observation,
        as well as the rewards"""
        control = self.experiment.compute_action(action)
        sensor_data = self.core.tick(control, meanwhile=lambda: self.experiment.update(self.core))

        observation, info = self.experiment.get_observation(sensor_data)
        done = self.experiment.get_done_status(observation, self.core)
        reward = self.experiment.compute_reward(observation, self.core)

        # With the thesis reward, every end of an episode counts as terminated, also the time limit
        truncated = done and self.experiment.is_truncated()
        terminated = done and not truncated

        return observation, reward, terminated, truncated, info
