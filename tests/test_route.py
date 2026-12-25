#!/usr/bin/env python

"""Checks the planned route, and the reward and the network input that use it. No simulator needed.

Use:  python -m unittest tests.test_route
"""
import math
import random
import unittest
from types import SimpleNamespace
from unittest import mock

import carla
import numpy as np
import torch
from torch import nn

from ppo_implementation.ppo_model import CommandNetwork, same_padding
from ppo_implementation.ppo_reward import RewardV2
from ppo_implementation.ppo_route import COMMANDS, Route, get_command


class FakeWaypoint:
    """
    A road towards +x. At x=50 a junction starts, with a left turn (-y), a right turn (+y) and a
    way straight on. The turns are quarter circles with a radius of 10 m.
    """
    lane_width = 3.5
    lane_type = carla.LaneType.Driving

    def __init__(self, s, turn=None):
        self.s, self.turn = s, turn
        x, y, yaw = s, 0.0, 0.0
        if turn in ("left", "right") and s > 50:
            sign = 1 if turn == "right" else -1
            angle = min((s - 50) / 10, math.pi / 2)
            beyond = max(0.0, s - 50 - 5 * math.pi)
            x, y = 50 + 10 * math.sin(angle), sign * (10 * (1 - math.cos(angle)) + beyond)
            yaw = sign * math.degrees(angle)
        self.is_junction = 50 < s <= 66
        self.road_id = "before" if s <= 50 else turn
        self.transform = carla.Transform(carla.Location(x=x, y=y), carla.Rotation(yaw=yaw))

    def next(self, distance):
        s = self.s + distance
        if self.turn is None and s > 50:
            return [FakeWaypoint(s, turn) for turn in ("left", "right", "straight")]
        return [FakeWaypoint(s, self.turn)]


class FakeMap:
    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        return FakeWaypoint(location.x)


def make_route(turn):
    """A route that takes this turn"""
    choose = {"left": 0, "right": 1, "straight": 2}[turn]
    with mock.patch.object(random, "choice", lambda options: options[choose % len(options)]):
        return Route(FakeMap(), carla.Location())


def drive(turn, route, meters=90, offset=0.0):
    """Follows one of the three ways, whatever the route says"""
    history = []
    for s in np.arange(0.25, meters, 0.25):
        transform = FakeWaypoint(s, turn).transform
        right = transform.get_right_vector()
        route.update(transform.location + carla.Location(right.x * offset, right.y * offset))
        history.append((s, route.progress, route.side, COMMANDS[int(route.get_command_vector().argmax())]))
    return history


class TestRoute(unittest.TestCase):
    def test_get_command(self):
        self.assertEqual(get_command(0, 90), "right")
        self.assertEqual(get_command(0, -90), "left")
        self.assertEqual(get_command(170, -175), "straight")
        self.assertEqual(get_command(-170, 100), "left")

    def test_right_way(self):
        for turn in ("left", "right", "straight"):
            history = drive(turn, make_route(turn))
            self.assertAlmostEqual(sum(h[1] for h in history), 89.75, delta=0.5)
            self.assertLess(max(abs(h[1]) for h in history), 0.6)  # no jumps
            self.assertLess(max(abs(h[2]) for h in history), 0.1)

    def test_when_the_command_is_given(self):
        history = drive("left", make_route("left"))
        self.assertEqual({h[3] for h in history if h[0] < 29}, {"follow"})
        self.assertEqual({h[3] for h in history if 32 < h[0] < 65}, {"left"})
        self.assertEqual({h[3] for h in history if h[0] > 68}, {"follow"})

    def test_wrong_turn(self):
        right_way = sum(h[1] for h in drive("left", make_route("left")))
        for turn in ("right", "straight"):
            history = drive(turn, make_route("left"))
            self.assertLess(sum(h[1] for h in history), right_way - 15)
            self.assertGreater(abs(history[-1][2]), 5.25)  # far enough to end the episode

    def test_backwards(self):
        route = make_route("straight")
        route.update(carla.Location(x=5))
        route.update(carla.Location(x=4))
        self.assertAlmostEqual(route.progress, -1, places=4)

    def test_side(self):
        self.assertAlmostEqual(drive("right", make_route("right"), offset=1)[-1][2], 1, delta=0.1)

    def test_route_is_extended(self):
        route = make_route("straight")
        drive("straight", route, meters=300)
        self.assertGreaterEqual(len(route.points) - route.index, 60)

    def test_reward_uses_route(self):
        def ending(turn):
            hero = SimpleNamespace(
                bounding_box=carla.BoundingBox(carla.Location(), carla.Vector3D(2.0, 0.9, 0.8)))
            actors = SimpleNamespace(filter=lambda name: [])
            core = SimpleNamespace(hero=hero, npc_vehicles=[], world=SimpleNamespace(get_actors=lambda: actors))
            reward = RewardV2()
            reward.reset()
            reward.route = make_route("left")
            total, missed = 0.0, []
            for s in np.arange(0.25, 90, 0.25):
                waypoint = FakeWaypoint(s, turn)
                hero.get_transform = lambda: waypoint.transform
                hero.get_location = lambda: waypoint.transform.location
                core.map = SimpleNamespace(get_waypoint=lambda *args, **kwargs: waypoint)
                reward.update_route(core)
                missed.append(reward.missed_turn)
                off = reward.is_off_road(core)
                terms, _ = reward.compute(core, 18.0, 0.0, collision=False, off_road=off, idle=False, falling=False)
                total += sum(terms.values())
                if off:
                    return total, True, sum(missed)
            return total, False, sum(missed)

        good, ended, missed = ending("left")
        self.assertFalse(ended)
        self.assertEqual(missed, 0)
        for turn in ("right", "straight"):
            bad, ended, missed = ending(turn)
            self.assertFalse(ended)  # a new route starts instead, after one penalty
            self.assertEqual(missed, 1)
            self.assertLess(bad, good)

    def test_network_input(self):
        torch.manual_seed(0)
        filters = [[4, [5, 5], 4], [8, [5, 5], 4], [16, [3, 3], 1]]
        network = CommandNetwork((36, 36, 12), filters, len(COMMANDS), 4)
        padding, _ = same_padding((36, 36), [5, 5], 4)
        image = nn.functional.pad(torch.randint(0, 28, (2, 12, 36, 36)).float(), padding)
        left, right = torch.eye(4)[[1, 1]], torch.eye(4)[[2, 2]]
        self.assertEqual(network(image, left).shape, (2, 4))
        self.assertFalse(torch.allclose(network(image, left), network(image, right)))


if __name__ == "__main__":
    unittest.main()
