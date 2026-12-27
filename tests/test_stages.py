#!/usr/bin/env python

"""Checks the parts for training in steps: the start from a trained network, the bonus for each junction in
the direction of the route, and the simpler routes. No simulator needed.

Use:  python -m unittest tests.test_stages
"""
import json
import math
import os
import random
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import carla
import torch
from gymnasium.spaces import Box, Dict
import numpy as np

from ppo_implementation.ppo_experiment import PPOExperiment
from ppo_implementation.ppo_local_run import get_kl_factor, start_from
from ppo_implementation.ppo_model import PPOModel
from ppo_implementation.ppo_route import Route
from tests.driving import Junction, always, drive, load, move, through_junction
from tests.test_route import FakeMap

V8, LANE_STAGE, ROUTE_STAGE = (load("ppo_config_local_{}.yaml".format(name)) for name in ("v8", "v10", "v11"))


class TestSettings(unittest.TestCase):
    def test_older_settings_do_not_change(self):
        experiment = PPOExperiment(V8["env_config"]["experiment"])
        self.assertFalse(experiment.config["background_activity"]["green_lights"])
        self.assertFalse(experiment.reward_v2.prefer_straight)
        self.assertEqual(experiment.reward_v2.turn_bonus, 0)

    def test_stages(self):
        for settings, straight, bonus in ((LANE_STAGE, True, 0), (ROUTE_STAGE, False, 50)):
            experiment = PPOExperiment(settings["env_config"]["experiment"])
            self.assertEqual(experiment.config["background_activity"]["n_vehicles"], 0)
            self.assertTrue(experiment.config["background_activity"]["green_lights"])
            self.assertEqual(experiment.reward_v2.prefer_straight, straight)
            self.assertEqual(experiment.reward_v2.turn_bonus, bonus)
            self.assertEqual(experiment.get_observation_space(),
                             PPOExperiment(V8["env_config"]["experiment"]).get_observation_space())


class TestPreferStraight(unittest.TestCase):
    def test_directions(self):
        def get_directions(prefer_straight):
            random.seed(0)
            return {Route(FakeMap(), carla.Location(), prefer_straight).turns[0][2] for _ in range(40)}

        self.assertEqual(get_directions(True), {"straight"})
        self.assertEqual(get_directions(False), {"left", "right", "straight"})

    def test_without_a_way_straight_on(self):
        class LeftOrRight(FakeMap):
            def get_waypoint(self, *args, **kwargs):
                point = super().get_waypoint(*args, **kwargs)
                return remove_straight(point)

        def remove_straight(point):
            following = point.next
            point.next = lambda distance: [remove_straight(p) for p in following(distance) if p.turn != "straight"]
            return point

        random.seed(0)
        directions = {Route(LeftOrRight(), carla.Location(), True).turns[0][2] for _ in range(40)}
        self.assertEqual(directions, {"left", "right"})


class TestTurnBonus(unittest.TestCase):
    """The route turns left at the junction"""

    @staticmethod
    def get_bonus(turn, settings=ROUTE_STAGE, **kwargs):
        steps, _, _ = drive(through_junction(turn, **kwargs), start_x=20.0, settings=settings,
                            road=Junction, seconds=18.0)
        return [terms["turn_bonus"] for terms in steps if terms["turn_bonus"]]

    def test_once_for_the_right_direction(self):
        self.assertEqual(self.get_bonus("left"), [50.0])

    def test_not_for_another_direction(self):
        self.assertEqual(self.get_bonus("straight"), [])

    def test_not_in_the_older_settings(self):
        self.assertEqual(self.get_bonus("left", settings=V8), [])

    def test_not_beside_the_lane(self):
        self.assertEqual(self.get_bonus("left", side=always(2.2)), [])

    def test_back_in_the_lane_in_time(self):
        # The junction ends after about 9 s, and 10 m take 1.8 s
        self.assertEqual(self.get_bonus("left", side=move(2.2, 0.0, 9.2, 10.2)), [50.0])
        self.assertEqual(self.get_bonus("left", side=move(2.2, 0.0, 12.0, 13.0)), [])

    def test_needs_the_v2_reward(self):
        settings = load("ppo_config_local_v4.yaml")["env_config"]["experiment"]
        settings["others"]["turn_bonus"] = 50.0
        with self.assertRaises(ValueError):
            PPOExperiment(settings)


def make_model(seed, **settings):
    torch.manual_seed(seed)
    space = Dict({"image": Box(0, 255, (3, 36, 36), np.uint8), "command": Box(0.0, 1.0, (4,), np.float32)})
    filters = [[4, [5, 5], 4], [8, [5, 5], 4], [16, [3, 3], 1]]
    return PPOModel(observation_space=space, action_space=Box(-1.0, 1.0, (2,), float),
                    model_config={"conv_filters": filters, "num_frames": 4, **settings})


def run(model):
    observation = {"image": torch.arange(4 * 3 * 36 * 36).reshape(1, 4, 3, 36, 36) % 28, "command": torch.eye(4)[:1]}
    with torch.no_grad():
        return model.run(model.policy_net, observation)[0], model.run(model.value_net, observation)[0]


class TestStartFrom(unittest.TestCase):
    def test_raise_randomness(self):
        for settings in ({}, {"command_layers": True}):
            model = make_model(0, **settings)
            before, value = run(model)
            model.raise_randomness(math.log(2))
            after, same_value = run(model)
            self.assertTrue(torch.allclose(after[:2], before[:2]))
            self.assertTrue(torch.allclose(after[2:].exp(), 2 * before[2:].exp()))
            self.assertTrue(torch.equal(value, same_value))

    def test_start_from(self):
        old, new = make_model(0), make_model(1)
        new.unwrapped = lambda: new
        factor = torch.tensor(0.2)
        learner = SimpleNamespace(module={"default_policy": new}, curr_kl_coeffs_per_module={"default_policy": factor})
        synced = mock.Mock()
        algorithm = SimpleNamespace(learner_group=SimpleNamespace(_learner=learner),
                                    env_runner_group=SimpleNamespace(sync_weights=synced))
        start_from(algorithm, old, 5.0)
        for a, b in zip(run(old), run(new)):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(float(factor), 5.0)
        synced.assert_called_once()

    def test_kl_factor(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "result.json"), "w") as f:
                for iteration in (1, 2, 3):
                    result = {"training_iteration": iteration,
                              "learners": {"default_policy": {"curr_kl_coeff": iteration / 10}}}
                    f.write(json.dumps(result) + "\n")
            self.assertEqual(get_kl_factor(os.path.join(folder, "checkpoint_000001")), 0.2)
            with self.assertRaises(ValueError):
                get_kl_factor(os.path.join(folder, "checkpoint_000009"))


if __name__ == "__main__":
    unittest.main()
