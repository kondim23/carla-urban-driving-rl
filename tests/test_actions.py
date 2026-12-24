#!/usr/bin/env python

"""Checks how actions become throttle, brake and steering. It does not need the simulator.

Use:  python -m unittest tests.test_actions
"""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from gymnasium.spaces import Box

from ppo_implementation.ppo_experiment import PPOExperiment
from ppo_implementation.ppo_model import PPOModel, split_classes


def control(pedals, action):
    others = {"framestack": 4, "max_time_idle": 600, "max_time_episode": 6400, "pedals": pedals}
    experiment = PPOExperiment({"others": others})
    assert experiment.get_action_space().shape == (len(action),)
    result = experiment.compute_action(action)
    return [round(value, 5) for value in (result.throttle, result.steer, result.brake)]


class TestActions(unittest.TestCase):
    def test_thesis(self):
        self.assertEqual(control("thesis", [0.6, 0.2, 0.3]), [0.6, 0.2, 0])
        self.assertEqual(control("thesis", [0.3, 0.2, 0.6]), [0, 0.2, 0.6])

    def test_single(self):
        self.assertEqual(control("single", [0.6, 0.2]), [0.6, 0.2, 0])
        self.assertEqual(control("single", [-0.6, -0.2]), [0, -0.2, 0.6])
        self.assertEqual(control("single", [0, 0]), [0, 0, 0])


class TestCameras(unittest.TestCase):
    def test_settings_decide_the_input(self):
        camera = {"type": "sensor.camera.semantic_segmentation", "image_size_x": 8, "image_size_y": 8}
        names = ["cam_front", "cam_left", "cam_right", "cam_back"]
        for count in (3, 4):
            sensors = {name: camera for name in names[:count]}
            sensors["collision"] = {"type": "sensor.other.collision"}
            others = {"framestack": 4, "max_time_idle": 600, "max_time_episode": 6400}
            experiment = PPOExperiment({"hero": {"sensors": sensors}, "others": others})
            experiment.reset()
            self.assertEqual(experiment.get_observation_space().shape, (8, 8, 4 * count))

            data = {name: (0, np.full((8, 8, 1), i, np.uint8)) for i, name in enumerate(names[:count])}
            images, _ = experiment.get_observation(data)
            self.assertEqual(images.shape, (8, 8, 4 * count))
            self.assertEqual(list(images[0, 0, :count]), list(range(count))[::-1])


class TestCollisions(unittest.TestCase):
    def test_kerb_is_not_an_accident(self):
        camera = {"type": "sensor.camera.semantic_segmentation", "image_size_x": 8, "image_size_y": 8}
        for reward, other, expected in (
                ("v2", "static.sidewalk", False), ("v2", "vehicle.audi.a2", True), ("v2", "static.pole", True),
                ("thesis", "static.sidewalk", True)):
            others = {"framestack": 4, "max_time_idle": 600, "max_time_episode": 6400, "reward": reward}
            experiment = PPOExperiment({"hero": {"sensors": {"cam": camera}}, "others": others})
            experiment.reset()
            experiment.get_observation({
                "cam": (0, np.zeros((8, 8, 1), np.uint8)),
                "collision": (0, [SimpleNamespace(type_id=other), 88.0])})
            self.assertEqual(experiment.collision, expected)


class TestSpeedInput(unittest.TestCase):
    def test_speed_reaches_the_network(self):
        camera = {"type": "sensor.camera.semantic_segmentation", "image_size_x": 36, "image_size_y": 36}
        others = {"framestack": 4, "max_time_idle": 600, "max_time_episode": 6400, "speed_input": True}
        experiment = PPOExperiment({"hero": {"sensors": {"cam": camera}}, "others": others})
        experiment.reset()
        velocity = SimpleNamespace(x=5.0, y=0.0, z=0.0)  # 18 km/h
        experiment.update(SimpleNamespace(hero=SimpleNamespace(get_velocity=lambda: velocity)))
        observation, _ = experiment.get_observation({"cam": (0, np.ones((36, 36, 1), np.uint8))})
        self.assertAlmostEqual(float(observation["speed"][0]), 18 / 40, places=5)
        self.assertTrue(experiment.get_observation_space().contains(observation))

        filters = [[4, [5, 5], 4], [8, [5, 5], 4], [16, [3, 3], 1]]
        torch.manual_seed(0)
        model = PPOModel(observation_space=experiment.get_observation_space(),
                         action_space=experiment.get_action_space(), model_config={"conv_filters": filters})
        batch = {name: torch.from_numpy(value)[None].repeat_interleave(2, 0) for name, value in observation.items()}
        batch["speed"][1] = 0.0
        output = model.run(model.policy_net, batch)
        self.assertFalse(torch.allclose(output[0], output[1]))
        self.assertEqual(sum(len(part["speed"]) for part in model.split(batch)), 2)

    def test_off_by_default(self):
        camera = {"type": "sensor.camera.semantic_segmentation", "image_size_x": 36, "image_size_y": 36}
        others = {"framestack": 4, "max_time_idle": 600, "max_time_episode": 6400}
        experiment = PPOExperiment({"hero": {"sensors": {"cam": camera}}, "others": others})
        self.assertEqual(experiment.get_observation_space().shape, (36, 36, 4))


class TestClassLayers(unittest.TestCase):
    def test_split_classes(self):
        table = PPOModel(
            observation_space=Box(0, 255, (36, 36, 2), np.uint8), action_space=Box(-1.0, 1.0, (2,)),
            model_config={"conv_filters": [[4, [5, 5], 2], [8, [5, 5], 4], [16, [3, 3], 1]],
                          "class_layers": True}).class_table
        images = torch.ones((1, 2, 4, 4), dtype=torch.uint8)  # road
        images[0, 1, :, 1] = 24  # a line of one pixel in the second image
        layers = split_classes(images, table)
        self.assertEqual(layers.shape, (1, 16, 2, 2))
        self.assertTrue(torch.allclose(layers.reshape(8, 2, 2, 2).sum(0), torch.ones(2, 2, 2)))
        self.assertEqual(layers[0, 0].tolist(), [[1, 1], [1, 1]])  # road, first image
        self.assertEqual(layers[0, 3].tolist(), [[0.5, 0], [0.5, 0]])  # line, second image
        images = torch.randint(0, 29, (2, 3, 7, 5), dtype=torch.uint8)  # odd sizes
        expected = [nn.functional.avg_pool2d((table[images.long()] == i).float(), 2, ceil_mode=True)
                    for i in range(8)]
        self.assertTrue(torch.allclose(split_classes(images, table), torch.cat(expected, dim=1)))
        self.assertEqual([int(table[i]) for i in (0, 1, 2, 7, 14, 24, 200)], [7, 0, 2, 4, 3, 1, 7])


if __name__ == "__main__":
    unittest.main()
