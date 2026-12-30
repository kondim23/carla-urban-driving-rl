#!/usr/bin/env python

"""Checks decisions that last several ticks. It does not need the simulator.

Use:  python -m unittest tests.test_decisions
"""
import math
import os
import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

from ppo_implementation.ppo_experiment import PPOExperiment
from ppo_implementation.ppo_model import PPOModel
from ppo_implementation.ppo_settings import load_settings
from rllib_integration.carla_env import CarlaEnv
from rllib_integration.sensors.sensor_interface import SensorInterface

SETTINGS = os.path.join(os.path.dirname(__file__), "..", "ppo_implementation")


class FakeExperiment(PPOExperiment):
    """The real rules for the endings, with a reward of 1, 2, 3, ... and -100 for each bad ending"""

    def update(self, core):
        self.current_speed = core.speed

    def get_speed(self, hero):
        return hero.speed

    def compute_reward_v2(self, core):
        self.last_velocity = core.speed
        self.reward_terms = {"tick": float(core.ticks), "end": -100.0 if self.is_failure() else 0.0}
        return sum(self.reward_terms.values())


class FakeCore:
    def __init__(self, crash_at=None, speed=10.0):
        self.ticks, self.images, self.controls, self.steering = 0, [], [], []
        self.config = {"timestep": 0.05}
        self.crash_at, self.speed = crash_at, speed
        self.hero = SimpleNamespace(speed=speed, get_location=lambda: SimpleNamespace(z=0.0))
        road = SimpleNamespace(transform=SimpleNamespace(location=SimpleNamespace(z=0.0)))
        self.map = SimpleNamespace(get_waypoint=lambda location: road)

    def tick(self, control, meanwhile=None, has_images=True):
        self.ticks += 1
        self.controls.append(control)
        self.steering.append(round(control.steer, 4))
        meanwhile()
        data = {}
        if has_images:
            self.images.append(self.ticks)
            data["cam"] = (self.ticks, np.full((8, 8, 1), self.ticks % 256, np.uint8))
        if self.ticks == self.crash_at:
            data["collision"] = (self.ticks, [SimpleNamespace(type_id="static.pole"), 1.0])
        return data


def create(ticks, max_time_idle=1000, max_time_episode=1000, **core):
    camera = {"type": "sensor.camera.semantic_segmentation", "image_size_x": 8, "image_size_y": 8}
    experiment = FakeExperiment({"hero": {"sensors": {"cam": camera}}, "others": {
        "framestack": 4, "max_time_idle": max_time_idle, "max_time_episode": max_time_episode,
        "reward": "v2", "pedals": "single"}})
    experiment.reset()
    experiment.last_images = np.zeros((1, 8, 8), np.uint8)
    experiment.reward_v2 = SimpleNamespace(
        rules={"endings": True, "lane": True}, is_waiting=lambda: False, is_off_road=lambda core: False,
        is_at_end=lambda: False)
    env = CarlaEnv.__new__(CarlaEnv)
    env.ticks_per_decision, env.experiment, env.core = ticks, experiment, FakeCore(**core)
    return env


def drive(env, limit=1000):
    """Returns the result of the last decision, and the number of decisions"""
    for count in range(1, limit + 1):
        result = env.step([0.5, 0.0])
        if result[2] or result[3]:
            break
    return result, count


class TestDecisions(unittest.TestCase):
    def test_one_tick(self):
        env = create(1, crash_at=3)
        self.assertEqual([env.step([0.5, 0.0])[1:4] for _ in range(3)],
                         [(1, False, False), (2, False, False), (-97, True, False)])
        self.assertEqual(env.core.images, [1, 2, 3])

    def test_sum_of_the_ticks(self):
        env = create(4)
        image, reward, terminated, truncated, _ = env.step([0.5, 0.0])
        self.assertEqual((reward, terminated, truncated), (1 + 2 + 3 + 4, False, False))
        self.assertEqual((env.core.images, int(image[0, 0, 0])), ([4], 4))
        self.assertTrue(all(control is env.core.controls[0] for control in env.core.controls))
        self.assertEqual(env.experiment.decision_terms, {"tick": 10.0, "end": 0.0})
        self.assertEqual(env.experiment.decision_speeds, [10.0] * 4)
        self.assertEqual(env.step([0.5, 0.0])[1], 5 + 6 + 7 + 8)

    def test_wheel(self):
        """With 'wheel_speed', the car gets another steering in each tick, until the wheel is there"""
        env = create(4)
        env.experiment.wheel_speed = 1.0
        env.step([0.5, -0.12])
        env.step([0.5, 0.1])
        self.assertEqual(env.core.steering, [-0.05, -0.1, -0.12, -0.12, -0.07, -0.02, 0.03, 0.08])

    def test_crash_in_the_middle(self):
        env = create(4, crash_at=6)
        (image, reward, terminated, truncated, _), decisions = drive(env)
        self.assertEqual((env.core.ticks, decisions, reward), (6, 2, 5 + 6 - 100))
        self.assertEqual((terminated, truncated, int(image[0, 0, 0])), (True, False, 4))  # the newest images
        self.assertEqual(env.experiment.decision_terms["end"], -100)

    def test_time_limit_has_new_images(self):
        for limit, last in ((11, 12), (12, 16)):  # the limit is passed at tick 12 and at tick 13
            env = create(4, max_time_episode=limit)
            (image, _, terminated, truncated, _), _ = drive(env)
            self.assertEqual((terminated, truncated), (False, True))
            self.assertEqual((env.core.ticks, int(image[0, 0, 0])), (last, last))

    def test_crash_after_the_time_limit(self):
        env = create(4, max_time_episode=12, crash_at=15)
        (_, _, terminated, truncated, _), _ = drive(env)
        self.assertEqual((env.core.ticks, terminated, truncated), (15, True, False))

    def test_idle_time_counts_ticks(self):
        ends = []
        for ticks in (1, 4):
            env = create(ticks, max_time_idle=9, speed=0.0)
            (_, _, terminated, _, _), _ = drive(env)
            self.assertTrue(terminated and env.experiment.done_time_idle)
            ends.append(env.core.ticks)
        self.assertEqual(ends[0], ends[1])


class TestImagesInStep(unittest.TestCase):
    def test_wrong_tick_stops(self):
        interface = SensorInterface()
        interface._sensors = {"cam": None}
        interface._data_buffers.put(("cam", 7, "image"))
        self.assertEqual(interface.get_data(6, has_images=False), {})
        self.assertEqual(interface.get_data(7), {"cam": (7, "image")})
        interface._data_buffers.put(("cam", 8, "image"))
        with self.assertRaisesRegex(RuntimeError, "tick 8, but tick 9"):
            interface.get_data(9)

    def test_only_the_new_settings_change_the_cameras(self):
        for name, expected in (("ppo_config_local_v2.yaml", None), ("ppo_config_local_v3.yaml", 0.19999)):
            experiment = load_settings(os.path.join(SETTINGS, name))["env_config"]["experiment"]
            for sensor in experiment["hero"]["sensors"].values():
                is_camera = sensor["type"].startswith("sensor.camera")
                self.assertAlmostEqual(sensor.get("sensor_tick", 0), (expected or 0) if is_camera else 0)


class TestInitialSpread(unittest.TestCase):
    def test_only_the_spread_of_the_steering_changes(self):
        space, actions = gym.spaces.Box(0, 28, (1, 36, 36), np.uint8), gym.spaces.Box(-1, 1, (2,), np.float32)
        image, outputs = torch.zeros((1, 4, 1, 36, 36), dtype=torch.uint8), []
        for more in ({}, {"initial_steer_std": 1.0}, {"initial_steer_std": 0.5}):
            torch.manual_seed(0)
            model = PPOModel(observation_space=space, action_space=actions, model_config={
                "conv_filters": [[4, [5, 5], 4], [8, [5, 5], 4], [16, [3, 3], 1]], "num_frames": 4, **more})
            outputs.append(model.run(model.policy_net, image)[0].tolist())
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0][:3], outputs[2][:3])  # both means, and the spread of the pedal
        self.assertAlmostEqual(outputs[2][3] - outputs[0][3], math.log(0.5), places=5)


if __name__ == "__main__":
    unittest.main()
