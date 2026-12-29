#!/usr/bin/env python

"""Checks one turn on the line of the navigator: the reward, the best speed, the end, and the layers that learn it.
No simulator needed.

Use:  python -m unittest tests.test_turn_area
"""
import copy
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import carla
import numpy as np
import torch

from ppo_implementation.ppo_experiment import PPOExperiment
from ppo_implementation.ppo_green_area import GreenArea
from ppo_implementation.ppo_model import ALL_LAYERS
from ppo_implementation.ppo_navigator import plan_turn
from ppo_implementation.ppo_reward import RewardV2
from ppo_implementation.ppo_trainer import SignalAdvantages, get_signal_rows
from ppo_implementation.ppo_turn_area import TurnArea
from ppo_implementation.ppo_turn_drives import TurnDrives
from tests.driving import load
from tests.test_navigator import make_lane
from tests.test_stages import TestNewInputs, TestSignalLayers

DRIVE_ON = load("ppo_config_local_v38.yaml")
TURNS = load("ppo_config_local_v42.yaml")


def start_area(area, map_, location):
    area.outside, area.last, area.at_end = 0.0, None, False


def make_area(side="left", beside=0.0, **options):
    """'beside': meters outside all lanes"""
    turn = plan_turn(make_lane(side, 2, 2, {1: [1]}), side)
    with mock.patch.object(GreenArea, "__init__", start_area):
        return TurnArea(None, None, turn, **options)


def move(area, place, right=0.0, outside=0.0):
    """Puts the car at this meter of the line, beside it"""
    point = np.array([np.interp(place, area.places, area.line[:, i]) for i in (0, 1)])
    direction = np.array([np.interp(place, area.places, area.directions[:, i]) for i in (0, 1)])
    x, y = point + right * np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)

    def update(self, location, heading):
        self.outside = outside
    with mock.patch.object(GreenArea, "update", update):
        area.update(carla.Location(x=float(x), y=float(y)), direction)
    return area


class TestTurnArea(unittest.TestCase):
    def test_line(self):
        for side in ("left", "right"):
            area = make_area(side)
            self.assertAlmostEqual(area.junction[0], 21, delta=1.1)
            self.assertAlmostEqual(area.junction[1] - area.junction[0], 5 * math.pi, delta=1.5)
            total, last = 0.0, 0.0
            for place in np.arange(0, area.places[-1], 0.25):
                move(area, place)
                self.assertEqual((area.outside, area.in_other_lane), (0.0, False))
                self.assertLess(area.side, 0.1)
                total += area.progress
                last = place
            self.assertAlmostEqual(total, last, delta=0.1)
            self.assertTrue(area.at_end)

    def test_beside(self):
        for place in (5, 28, 45):  # before, in and after the junction
            area = make_area()
            self.assertEqual(move(area, place, 1.5).outside, 0)
            self.assertAlmostEqual(area.offset, 1.5, delta=0.1)
            self.assertLess(area.get_lean_back(8, 15), 0)  # to the right of the line: back to the left
            self.assertAlmostEqual(move(area, place, -2.75).outside, 1, delta=0.1)
            self.assertTrue(area.in_other_lane)
            self.assertAlmostEqual(math.degrees(area.get_lean_back(8, 15)), 15)
            self.assertFalse(move(area, place, -2.75, outside=0.5).in_other_lane)  # off the road

    def test_no_free_end_in_another_lane(self):
        area = make_area()
        for place in np.arange(0, area.places[-1], 0.5):
            move(area, place, 3.5 if place > area.junction[1] else 0.0)
        self.assertFalse(area.at_end)
        self.assertTrue(move(area, area.places[-1]).at_end)

    def test_speed(self):
        area = make_area(slowest=5.0)
        middle = sum(area.junction) / 2
        self.assertAlmostEqual(move(area, middle).get_speed_limit(), 3.6 * math.sqrt(2.5 * 10), delta=0.3)
        limits = area.limits / 3.6
        self.assertLessEqual((limits[:-1] ** 2 - limits[1:] ** 2).max() / (2 * 0.5), 1.5 + 1e-6)
        self.assertEqual(area.limits[0], 20)
        self.assertEqual(make_area(sideways=0.1).limits.min(), 12)

    def test_too_fast(self):
        """Only a speed above the best one costs more"""
        parts = {}
        for too_fast in (1.0, 3.0):
            for speed in (9.0, 18.0):
                reward = RewardV2(all_ways=True, one_lane=True, between_junctions=True)
                reward.reset()
                area = reward.green_area = make_area(slowest=5.0, sideways=1.6, too_fast=too_fast)
                middle = sum(area.junction) / 2
                move(area, middle)
                reward.route = SimpleNamespace(get_path=lambda length: area.line, progress=0.0)
                reward.outside, reward.obstacle_gap = 0.0, math.inf
                place = [np.interp(middle, area.places, area.line[:, i]) for i in (0, 1)]
                hero = SimpleNamespace(get_location=lambda: carla.Location(x=place[0], y=place[1]), get_transform=lambda: (
                    carla.Transform(carla.Location(), carla.Rotation(yaw=math.degrees(math.atan2(*area.direction[::-1]))))))
                core = SimpleNamespace(hero=hero, map=SimpleNamespace(get_waypoint=lambda *args, **options: None))
                terms, _ = reward.compute(core, speed, 0.0, False, False, False, False)
                parts[too_fast, speed] = terms["speed"]
        limit = area.get_speed_limit()
        self.assertTrue(9 < limit < 18)
        self.assertEqual(parts[1.0, 9.0], parts[3.0, 9.0])
        self.assertAlmostEqual(parts[1.0, 18.0], 1 - (18 - limit) / 20)
        self.assertAlmostEqual(parts[3.0, 18.0], 1 - 3 * (18 - limit) / 20)

    def test_command(self):
        for side, number in (("left", 1), ("right", 2)):
            area = make_area(side)
            start, end = area.junction
            for place, expected in ((start - 16, 0), (start - 14, number), (end - 1, number), (end + 1, 0)):
                self.assertEqual(move(area, place).get_command_vector().argmax(), expected)

    def test_settings(self):
        self.assertIsNone(PPOExperiment(DRIVE_ON["env_config"]["experiment"]).reward_v2.turn_line)  # off by default
        self.assertIsNone(RewardV2().turn_line)
        settings = copy.deepcopy(DRIVE_ON["env_config"]["experiment"])
        settings["others"]["turn_line"] = {"after": 20}
        self.assertEqual(PPOExperiment(settings).reward_v2.turn_line, {"after": 20})
        settings["others"]["between_junctions"] = False
        with self.assertRaises(ValueError):
            PPOExperiment(settings)


class TestTurnDrives(unittest.TestCase):
    def make(self, **options):
        """Two junctions with one turn to each side"""
        lanes = {(number, side): make_lane(side, 1, 2, {1: [1]}) for number in (7, 8) for side in ("left", "right")}

        def plan(lane, side, next_side=None):
            number, own = next(key for key, value in lanes.items() if value is lane)
            if side != own:
                return None
            turn = plan_turn(lane, side, next_side)
            turn.way[0].get_junction = lambda: SimpleNamespace(id=number)
            return turn._replace(before=lane)
        with mock.patch.object(TurnDrives, "get_last_points", staticmethod(lambda map_: list(lanes.values()))), \
                mock.patch("ppo_implementation.ppo_turn_drives.plan_turn", plan), \
                mock.patch.object(TurnDrives, "get_length_before", staticmethod(lambda turn: 15)):
            drives = TurnDrives(None, **options)
            return drives, [drives.choose() for _ in range(200)]

    def test_choice(self):
        drives, chosen = self.make(test_junctions=[8], later_share=0.5)
        for turns, number in ((drives.turns, 7), (drives.test_turns, 8)):
            self.assertEqual([[t.way[0].get_junction().id for t in turns[s]] for s in ("left", "right")], [[number]] * 2)
        sides = [turn.side for turn, _ in chosen]
        self.assertTrue(all(a != b for a, b in zip(sides, sides[1:])))
        self.assertEqual({turn.way[0].get_junction().id for turn, _ in chosen}, {7})
        places = np.array([place for _, place in chosen])
        self.assertAlmostEqual((places == -15).mean(), 0.5, delta=0.15)
        later = places[places != -15]
        self.assertTrue(-5 <= later.min() < -2 and 9 < later.max() <= 0.8 * 16)

    def test_start(self):
        turn = plan_turn(make_lane("left", 1, 2, {1: [1]}), "left")
        self.assertAlmostEqual(TurnDrives.get_start(turn, -15, exact=True).location.x, 35, delta=1.1)
        for place in (-15, -5, 0, 12):
            exact = TurnDrives.get_start(turn, place, exact=True)
            for _ in range(20):
                start = TurnDrives.get_start(turn, place)
                self.assertLessEqual(start.location.distance(exact.location), 0.51)
                self.assertLessEqual(abs(start.rotation.yaw - exact.rotation.yaw), 5.01)

    def test_settings(self):
        """v42: only turns, and no other start or signal"""
        experiment = TURNS["env_config"]["experiment"]
        starts = experiment["hero"]["random_start"]
        self.assertEqual((starts["edge_starts"], starts["signal_share"], starts["turn_starts"]), (0, 0, 0))
        self.assertEqual(len(starts["turn_drives"]["test_junctions"]), 5)
        self.assertEqual(PPOExperiment(experiment).reward_v2.turn_line["too_fast"], 3)
        self.assertIn("next_turn", PPOExperiment(experiment).get_observation_space().spaces)
        self.assertNotIn("next_turn", PPOExperiment(DRIVE_ON["env_config"]["experiment"]).get_observation_space().spaces)
        self.assertEqual(TURNS["training"], DRIVE_ON["training"])
        wrong = copy.deepcopy(experiment)
        del wrong["others"]["turn_line"]
        with self.assertRaises(ValueError):
            PPOExperiment(wrong)


class TestTurnLayers(unittest.TestCase):
    def test_same_as_change(self):
        """
        With the direction left, the new layer gives what the change layer gives with 'follow' and its signal.
        The input for the next turn changes nothing at first, also in the hidden parts
        """
        old, new = TestNewInputs.make(DRIVE_ON, 0), TestNewInputs.make(TURNS, 1)
        with torch.no_grad():
            for network in (old.policy_net, old.value_net):
                for layer in network.outputs:  # as after a training
                    for weights in layer.parameters():
                        weights += 0.05 * torch.randn_like(weights)
        new.load_with_new_inputs(old)
        for command, signal in (([0, 1, 0, 0], [1, 0]), ([0, 0, 1, 0], [0, 1])):
            torch.manual_seed(5)
            now = TestSignalLayers.get_obs(command, [0, 0], 1)
            now["image"] = torch.randint(0, 4096, now["image"].shape, dtype=torch.int16)
            nexts = [{**now, "next_turn": torch.eye(4)[i:i + 1]} for i in range(4)]
            before = {**now, "command": torch.tensor([[1.0, 0, 0, 0]]), "lane_change": torch.tensor([signal]).float()}
            with torch.no_grad():
                for name in ("policy_net", "value_net"):
                    a = old.run(getattr(old, name), before)
                    for obs in nexts:
                        b = new.run(getattr(new, name), obs)
                        self.assertTrue(torch.allclose(a, b, atol=1e-5), (name, a, b))
                    self.assertFalse(torch.allclose(old.run(getattr(old, name), now), b, atol=1e-3))
                    self.assertTrue(torch.equal(a, new.run(getattr(new, name), {**nexts[2], **before})))  # the others
        again = TestNewInputs.make(TURNS, 2)  # going on with a trained one does not copy again
        with torch.no_grad():
            new.policy_net.outputs[1].bias += 1
        again.load_with_new_inputs(new)
        self.assertTrue(torch.equal(again.policy_net.outputs[1].bias, new.policy_net.outputs[1].bias))

    def test_learning(self):
        """After steps of the optimiser over mixed decisions, the car follows the lane and changes it exactly as before"""
        old, model = TestNewInputs.make(DRIVE_ON, 0), TestNewInputs.make(TURNS, 1)
        model.load_with_new_inputs(old)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        cases = [TestSignalLayers.get_obs(*case) for case in TestSignalLayers.CASES.values()]
        cases += [TestSignalLayers.get_obs(command, [0, 0]) for command in ([0, 1, 0, 0], [0, 0, 1, 0])]
        obs = {name: torch.cat([case[name] for case in cases]) for name in cases[0]}
        obs["next_turn"] = torch.eye(4)[torch.arange(len(obs["command"])) % 4]
        optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(2):
            optimiser.zero_grad()
            out = model._forward_train({"obs": obs})
            values = model.run_after_first(model.value_net, obs, out["embeddings"])
            (out["action_dist_inputs"].square().sum() + values.square().sum()).backward()
            optimiser.step()
        changed = {name for name, value in model.state_dict().items() if not torch.equal(value, before[name])}
        self.assertEqual({name.split(".")[2] for name in changed if name.startswith("policy_net")}, {"1", "2"})
        self.assertTrue(all(name.startswith("policy_net.outputs") for name in changed if name.startswith("policy_net")))
        self.assertGreater(model.policy_net.outputs[1].weight[:, -4:].abs().sum(), 0)
        for number in (0, 3, 4):  # locked, so the next turn never reaches them
            layer = model.policy_net.outputs[number]
            self.assertEqual(float(layer.weight[:, -4:].abs().sum() + layer.hidden.weight[:, -4:].abs().sum()), 0)

    def test_only_turns_learn(self):
        model = TestNewInputs.make(TURNS, 0)
        learning = {name.split(".")[1] for name, weights in model.policy_net.named_parameters() if weights.requires_grad}
        self.assertEqual(learning, {str(ALL_LAYERS.index(side)) for side in ("left", "right")})
        self.assertTrue(all(weights.requires_grad for weights in model.value_net.parameters()))

    def test_rows(self):
        batch = {"obs": {"command": torch.eye(4), "lane_change": torch.zeros(4, 2)},
                 "advantages": torch.tensor([9.0, 1, 3, 9])}
        self.assertEqual(get_signal_rows(batch, "turns").tolist(), [False, True, True, False])
        SignalAdvantages("turns")(rl_module=None, batch={"default_policy": batch}, episodes=[])
        self.assertTrue(torch.allclose(batch["advantages"], torch.tensor([0.0, -1, 1, 0])))


if __name__ == "__main__":
    unittest.main()
