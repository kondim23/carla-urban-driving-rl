#!/usr/bin/env python

"""Checks the actions, the pictures that the network gets and the saves. It does not need the simulator.

Use:  python -m unittest tests.test_actions
"""
import os
import tempfile
import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from gymnasium.spaces import Box

from ppo_implementation.ppo_callbacks import PPOCallbacks
from ppo_implementation.ppo_experiment import PPOExperiment
from ppo_implementation.ppo_model import PPOModel
from ppo_implementation.ppo_pictures import (
    GROUP_OF_CLASS, NUM_LAYERS, StackPictures, pack_classes, share_table, unpack_layers)
from ppo_implementation.ppo_settings import load_settings
from ppo_inference_ray import LastPictures
from ray.rllib.env.single_agent_episode import SingleAgentEpisode
from rllib_integration.helper import find_latest_checkpoint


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


class TestWheel(unittest.TestCase):
    @staticmethod
    def drive(actions, **options):
        """The steering in each of the 4 ticks of the decisions, and the experiment after them"""
        others = {"framestack": 4, "max_time_idle": 600, "max_time_episode": 6400, "pedals": "single", **options}
        experiment, steps = PPOExperiment({"others": others}), []
        experiment.reset()
        for steer in actions:
            control = experiment.compute_action([0.5, steer])
            for _ in range(4):
                experiment.turn_wheel(control, 0.05)
                steps.append(round(control.steer, 4))
                assert experiment.last_action.steer == control.steer  # the reward gets the real steering
        return steps, experiment

    def test_off(self):
        steps, experiment = self.drive([-0.5, 0.1])
        self.assertEqual(steps, [-0.5] * 4 + [0.1] * 4)
        self.assertAlmostEqual(experiment.wheel, 0.1, places=5)

    def test_speed(self):
        """2 in a second are 0.1 in a tick. The wheel stops at the wanted steering"""
        self.assertEqual(self.drive([-0.25, 0.1], wheel_speed=2.0)[0], [-0.1, -0.2, -0.25, -0.25, -0.15, -0.05, 0.05, 0.1])

    def test_continues(self):
        """The wheel does not reach the first steering in one decision, and goes back from where it is"""
        self.assertEqual(self.drive([1.0, 0.0], wheel_speed=1.0)[0], [0.05, 0.1, 0.15, 0.2, 0.15, 0.1, 0.05, 0.0])

    def test_trend(self):
        """Half of the new decision and half of the average before it"""
        self.assertEqual(self.drive([0.4, 0.4, -0.2], wheel_trend=0.5)[0][::4], [0.2, 0.3, 0.05])

    def test_play(self):
        """Small corrections around a steering do nothing, a large one arrives at once, except for the play"""
        self.assertEqual(self.drive([0.03, -0.04, 0.04, 0.5, 0.42, 0.3], wheel_play=0.05)[0][::4],
                         [0.0, 0.0, 0.0, 0.45, 0.45, 0.35])

    def test_together(self):
        """First the average, then the play, then the speed"""
        steps = self.drive([0.5, 0.5], wheel_trend=0.5, wheel_play=0.05, wheel_speed=1.0)[0]
        self.assertEqual(steps, [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.325, 0.325])

    def test_new_drive(self):
        experiment = self.drive([1.0], wheel_speed=1.0, wheel_trend=0.5)[1]
        experiment.reset()
        self.assertEqual((experiment.wheel, experiment.wanted_wheel, experiment.trend), (0.0, 0.0, 0.0))

    def test_wrong_speed(self):
        for speed in (0, -1.0):
            with self.assertRaises(ValueError):
                self.drive([], wheel_speed=speed)
        for options in ({"wheel_trend": 0}, {"wheel_trend": 1.5}, {"wheel_play": -0.1}):
            with self.assertRaises(ValueError):
                self.drive([], **options)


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
            self.assertEqual(experiment.get_observation_space().shape, (count, 8, 8))

            data = {name: (0, np.full((8, 8, 1), i, np.uint8)) for i, name in enumerate(names[:count])}
            images, _ = experiment.get_observation(data)
            self.assertEqual(images.shape, (count, 8, 8))
            self.assertEqual(list(images[:, 0, 0]), list(range(count))[::-1])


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
                         action_space=experiment.get_action_space(), model_config={"conv_filters": filters, "num_frames": 4})
        observation = LastPictures(4).reset(observation)
        batch = {name: torch.from_numpy(value)[None].repeat_interleave(2, 0) for name, value in observation.items()}
        batch["speed"][1] = 0.0
        output = model.run(model.policy_net, batch)
        self.assertFalse(torch.allclose(output[0], output[1]))
        self.assertEqual(sum(len(part["speed"]) for part in model.split(batch)), 2)

    def test_off_by_default(self):
        camera = {"type": "sensor.camera.semantic_segmentation", "image_size_x": 36, "image_size_y": 36}
        others = {"framestack": 4, "max_time_idle": 600, "max_time_episode": 6400}
        experiment = PPOExperiment({"hero": {"sensors": {"cam": camera}}, "others": others})
        self.assertEqual(experiment.get_observation_space().shape, (1, 36, 36))


class TestClassLayers(unittest.TestCase):
    def test_groups(self):
        self.assertEqual([int(GROUP_OF_CLASS[i]) for i in (0, 1, 2, 7, 14, 24, 200)], [7, 0, 2, 4, 3, 1, 7])

    def test_layers(self):
        images = np.ones((1, 2, 4, 4), dtype=np.uint8)  # road
        images[0, 1, :, 1] = 24  # a line of one pixel in the second image
        layers = unpack_layers(torch.from_numpy(pack_classes(images)), share_table())
        self.assertEqual(layers.shape, (1, 16, 2, 2))
        self.assertEqual(layers[0, 0].tolist(), [[1, 1], [1, 1]])  # road, first image
        self.assertEqual(layers[0, 3].tolist(), [[0.5, 0], [0.5, 0]])  # line, second image

    def test_same_as_the_mean_of_each_group(self):
        for height, width in ((8, 6), (7, 5), (6, 7)):  # also odd sizes
            images = np.random.default_rng(0).integers(0, 29, (2, 3, height, width), dtype=np.uint8)
            groups = torch.from_numpy(GROUP_OF_CLASS[images])
            expected = torch.cat([nn.functional.avg_pool2d((groups == i).float(), 2, ceil_mode=True)
                                  for i in range(NUM_LAYERS)], dim=1)
            packed = torch.from_numpy(pack_classes(images))
            self.assertTrue(torch.equal(unpack_layers(packed, share_table()), expected))
            padded = unpack_layers(packed, share_table(), padding=(1, 2, 3, 0))
            self.assertTrue(torch.equal(padded, nn.functional.pad(expected, (1, 2, 3, 0))))


class TestLastPictures(unittest.TestCase):
    """The last 4 pictures of each step, also when a drive is cut into parts"""

    @staticmethod
    def picture(value):
        return {"image": np.full((1, 2, 2), value, np.uint8), "speed": np.array([value], np.float32)}

    def test_actions_and_updates_get_the_same_pictures(self):
        module = SimpleNamespace(class_table=torch.zeros(1), pictures=None)
        for cut in range(1, 8):
            episode = SingleAgentEpisode()
            episode.add_env_reset(self.picture(0))
            by_hand, parts = LastPictures(4), []
            expected, before_action = [by_hand.reset(self.picture(0))["image"]], []
            for step in range(1, 9):
                batch = StackPictures(num_frames=4)(rl_module=None, batch={}, episodes=[episode])
                before_action.append(next(iter(batch["obs"].values()))[0]["image"])
                episode.add_env_step(self.picture(step), 0, 0.0, terminated=step == 8)
                expected.append(by_hand.add(self.picture(step))["image"])
                if step == cut:
                    parts.append(episode)
                    episode = episode.cut(len_lookback_buffer=3)
            parts.append(episode)

            self.assertTrue(np.array_equal(before_action, expected[:8]))
            for part in parts:
                part.to_numpy()
            batch = StackPictures(num_frames=4, for_update=True)(
                rl_module={"default_policy": module}, batch={}, episodes=parts)
            rows = np.concatenate([np.concatenate([np.asarray(item["image"]) for item in items])
                                   for items in batch["obs"].values()])
            self.assertTrue(np.array_equal(module.pictures.numpy()[rows], expected[:8]))


class TestSharedFirstLayer(unittest.TestCase):
    def test_same_as_two_networks(self):
        torch.manual_seed(0)
        box, actions = gym.spaces.Box(0, 28, (1, 36, 36), np.uint8), gym.spaces.Box(-1, 1, (2,), np.float32)
        image = torch.randint(0, 28, (2, 4, 1, 36, 36), dtype=torch.uint8)
        for more_inputs in (False, True):
            space, obs = box, image
            if more_inputs:
                space = gym.spaces.Dict({"image": box, "speed": gym.spaces.Box(0, 1, (1,), np.float32)})
                obs = {"image": image, "speed": torch.rand(2, 1)}
            model = PPOModel(observation_space=space, action_space=actions, model_config={
                "conv_filters": [[4, [5, 5], 4], [8, [5, 5], 4], [16, [3, 3], 1]], "num_frames": 4})
            batch = {"obs": obs, "value_targets": None}
            out = model._forward_train(batch)
            values = model.compute_values(batch, out["embeddings"])
            self.assertTrue(torch.allclose(out["action_dist_inputs"], model.run(model.policy_net, obs), atol=1e-6))
            self.assertTrue(torch.allclose(values, model.run(model.value_net, obs).squeeze(-1), atol=1e-6))


class TestJointLayers(unittest.TestCase):
    @staticmethod
    def create(**layers):
        torch.manual_seed(0)
        space = gym.spaces.Dict({"image": gym.spaces.Box(0, 28, (1, 36, 36), np.uint8),
                                 "command": gym.spaces.Box(0, 1, (4,), np.float32),
                                 "speed": gym.spaces.Box(0, 1, (1,), np.float32)})
        return PPOModel(observation_space=space, action_space=gym.spaces.Box(-1, 1, (2,), np.float32), model_config={
            "conv_filters": [[4, [5, 5], 4], [8, [5, 5], 4], [16, [3, 3], 1]], "num_frames": 4,
            "initial_pedal": 0.75, "initial_steer_std": 0.37, **layers})

    LAYERS = {"extra_layer": 8, "joint_layers": [16, 16], "initial_policy_scale": 0.01}

    @staticmethod
    def observations():
        torch.manual_seed(1)
        return {"image": torch.randint(0, 28, (8, 4, 1, 36, 36), dtype=torch.uint8),
                "command": torch.eye(4).repeat(2, 1), "speed": torch.rand(8, 1)}

    def test_off_by_default(self):
        names = set(self.create().state_dict())
        self.assertFalse([name for name in names if ".joint" in name or ".extra" in name])
        self.assertIn("policy_net.output.weight", names)

    def test_start_values(self):
        model, obs = self.create(**self.LAYERS), self.observations()
        output = model.run(model.policy_net, obs)
        expected = torch.tensor([0.75, 0.0, 0.0, np.log(0.37)], dtype=torch.float32).expand(8, 4)
        self.assertTrue(torch.allclose(output, expected, atol=0.05))

    def test_shared_first_layer_and_gradients(self):
        model, obs = self.create(**self.LAYERS), self.observations()
        batch = {"obs": obs, "value_targets": None}
        out = model._forward_train(batch)
        values = model.compute_values(batch, out["embeddings"])
        self.assertTrue(torch.allclose(out["action_dist_inputs"], model.run(model.policy_net, obs), atol=1e-6))
        self.assertTrue(torch.allclose(values, model.run(model.value_net, obs).squeeze(-1), atol=1e-6))
        (out["action_dist_inputs"].square().sum() + values.square().sum()).backward()
        for name, weights in model.named_parameters():
            self.assertGreater(float(weights.grad.abs().sum()), 0, name)

    def test_can_learn_to_steer_by_the_direction(self):
        # The same image and four directions: left steers to -0.5 and right to 0.5
        model, obs = self.create(**self.LAYERS), self.observations()
        obs["image"][:] = obs["image"][:1].clone()
        wanted = torch.tensor([0.0, -0.5, 0.5, 0.0]).repeat(2)
        optimizer = torch.optim.Adam(model.policy_net.parameters(), lr=0.003)
        for _ in range(150):
            loss = (model.run(model.policy_net, obs)[:, 1] - wanted).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), 0.01)


class TestExtraScale(unittest.TestCase):
    CASES = ({}, {"joint_layers": [16, 16]}, TestJointLayers.LAYERS)

    def test_same_start_outputs(self):
        obs = TestJointLayers.observations()
        for layers in self.CASES:
            usual, scaled = TestJointLayers.create(**layers), TestJointLayers.create(extra_scale=10.0, **layers)
            for name in ("policy_net", "value_net"):
                with torch.no_grad():
                    outputs = [model.run(getattr(model, name), obs) for model in (usual, scaled)]
                self.assertTrue(torch.allclose(*outputs, atol=1e-5), (name, layers))

    def test_one_step_has_a_larger_effect(self):
        obs, effects = TestJointLayers.observations(), []
        for scale in (1.0, 10.0):
            model = TestJointLayers.create(extra_scale=scale)
            with torch.no_grad():
                before = model.run(model.policy_net, obs)
                model.policy_net.output.weight[1, 16] += 0.001  # steering, first direction
                effects.append(float((model.run(model.policy_net, obs) - before)[0, 1]))
        self.assertAlmostEqual(effects[1] / effects[0], 10.0, places=1)

    def test_settings(self):
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ppo_implementation")
        old, new = (load_settings(os.path.join(folder, "ppo_config_local_%s.yaml" % name)) for name in ("v3", "v8"))
        self.assertEqual((new["training"].pop("lr"), new["model"].pop("extra_scale")), (0.0003, 10.0))
        self.assertEqual((new.pop("debugging"), new["env_config"]["experiment"]["background_activity"].pop("seed")),
                         ({"seed": 1}, 1))
        del old["training"]["lr"]
        self.assertEqual(new, old)


class TestCommandLayers(unittest.TestCase):
    SETTINGS = {"extra_scale": 10.0, "command_layers": True}

    def test_same_start_outputs(self):
        obs = TestJointLayers.observations()
        usual, split = TestJointLayers.create(extra_scale=10.0), TestJointLayers.create(**self.SETTINGS)
        for name in ("policy_net", "value_net"):
            with torch.no_grad():
                outputs = [model.run(getattr(model, name), obs) for model in (usual, split)]
            self.assertTrue(torch.equal(*outputs), name)

    def test_direction_chooses_the_layer(self):
        model, obs = TestJointLayers.create(**self.SETTINGS), TestJointLayers.observations()
        obs["command"] = torch.eye(4)[[2, 0, 0, 3, 1, 2, 1, 0]]
        with torch.no_grad():
            before = model.run(model.policy_net, obs)
            for i, layer in enumerate(model.policy_net.outputs):
                layer.bias += 10.0 * (i + 1)
            change = model.run(model.policy_net, obs) - before
        expected = torch.tensor([30.0, 10, 10, 40, 20, 30, 20, 10])[:, None].expand(8, 4)
        self.assertTrue(torch.allclose(change, expected, atol=1e-4))

    def test_only_the_chosen_layers_learn(self):
        model, obs = TestJointLayers.create(**self.SETTINGS), TestJointLayers.observations()
        obs["command"] = torch.eye(4)[[1, 1, 3, 1, 3, 3, 1, 3]]
        batch = {"obs": obs, "value_targets": None}
        out = model._forward_train(batch)
        self.assertTrue(torch.allclose(out["action_dist_inputs"], model.run(model.policy_net, obs), atol=1e-6))
        out["action_dist_inputs"].square().sum().backward()
        learns = [float(layer.weight.grad.abs().sum()) > 0 for layer in model.policy_net.outputs]
        self.assertEqual(learns, [False, True, False, True])
        self.assertGreater(float(model.policy_net.features[1].weight.grad.abs().sum()), 0)

    def test_off_by_default_and_saves(self):
        self.assertFalse([name for name in TestJointLayers.create().state_dict() if ".outputs" in name])
        model, obs = TestJointLayers.create(**self.SETTINGS), TestJointLayers.observations()
        with torch.no_grad():
            model.policy_net.outputs[1].weight += 0.1
        with tempfile.TemporaryDirectory() as folder:
            model.save_to_path(folder)
            loaded = PPOModel.from_checkpoint(folder)
        with torch.no_grad():
            self.assertTrue(torch.equal(model.run(model.policy_net, obs), loaded.run(loaded.policy_net, obs)))

    def test_needs_the_direction(self):
        with self.assertRaises(ValueError):
            PPOModel(observation_space=gym.spaces.Box(0, 28, (1, 36, 36), np.uint8),
                     action_space=gym.spaces.Box(-1, 1, (2,), np.float32), model_config={
                "conv_filters": [[4, [5, 5], 4], [8, [5, 5], 4], [16, [3, 3], 1]], "num_frames": 4,
                "command_layers": True})

    def test_settings(self):
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ppo_implementation")
        old, new = (load_settings(os.path.join(folder, "ppo_config_local_%s.yaml" % name)) for name in ("v8", "v9"))
        self.assertTrue(new["model"].pop("command_layers"))
        self.assertEqual(new, old)


class TestDecisionCounts(unittest.TestCase):
    def test_counts_the_input_of_the_decision(self):
        def observation(command, light):
            return {"command": np.eye(4, dtype=np.float32)[command], "light": np.eye(5, dtype=np.float32)[light]}

        class Logger:
            sums = {}

            def log_value(self, name, value, reduce):
                self.sums[name] = self.sums.get(name, 0) + value

        experiment = SimpleNamespace(decision_speeds=[1.0], decision_terms={}, last_heading_deviation=0)
        env = SimpleNamespace(envs=[SimpleNamespace(unwrapped=SimpleNamespace(
            experiment=experiment, config={"carla": {"timestep": 0.05}}))])
        episode, callbacks, logger = SingleAgentEpisode(), PPOCallbacks(), Logger()
        episode.add_env_reset(observation(1, 3))
        callbacks.on_episode_start(episode=episode)
        for following in ((2, 1), (0, 0)):
            episode.add_env_step(observation(*following), np.zeros(2), 0.0)
            callbacks.on_episode_step(episode=episode, env=env, env_index=0, metrics_logger=logger)
        counts = {name: value for name, value in logger.sums.items() if name.startswith("decisions_") and value}
        self.assertEqual(counts, {"decisions_command_left": 1, "decisions_light_red": 1,
                                  "decisions_command_right": 1, "decisions_light_green": 1})


class TestCheckpoints(unittest.TestCase):
    def test_newest_and_not_highest_number(self):
        with tempfile.TemporaryDirectory() as folder:
            for time, name in enumerate(("first/checkpoint_000000", "first/checkpoint_000011",
                                         "second/checkpoint_000000", "second/checkpoint_000003")):
                path = os.path.join(folder, name)
                os.makedirs(path)
                os.utime(path, (1000 + time, 1000 + time))
            os.makedirs(os.path.join(folder, "second", "network_000020"))
            self.assertTrue(find_latest_checkpoint(folder).endswith("second/checkpoint_000003"))


if __name__ == "__main__":
    unittest.main()
