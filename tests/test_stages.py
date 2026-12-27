#!/usr/bin/env python

"""Checks the start from a trained network. No simulator needed.

Use:  python -m unittest tests.test_stages
"""
import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from gymnasium.spaces import Box, Dict
import numpy as np

from ppo_implementation.ppo_local_run import get_kl_factor, start_from
from ppo_implementation.ppo_model import PPOModel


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
