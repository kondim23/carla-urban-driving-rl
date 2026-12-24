#!/usr/bin/env python

"""Checks the rules of the v2 reward. It does not need the simulator.

Use:  python -m unittest tests.test_reward_v2
"""
import math
import unittest
from types import SimpleNamespace

import carla
import numpy as np

from rllib_integration.carla_core import CarlaCore
from ppo_implementation.ppo_reward import RewardV2, target_speed
from ppo_implementation.ppo_route import project

DRIVING = carla.LaneType.Driving


class FakeWaypoint:
    """A straight lane of 3.5 m towards +x with its centre at y=0. A junction starts at x=100"""
    lane_width = 3.5
    lane_type = DRIVING

    def __init__(self, x):
        self.x = x
        self.is_junction = x >= 100
        self.transform = carla.Transform(carla.Location(x=x))

    def next(self, distance):
        return [FakeWaypoint(self.x + distance)]


class FakeMap:
    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        if not project_to_road and abs(location.y) > 1.75:
            return None
        return FakeWaypoint(location.x)


class FakeVehicle:
    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.transform = carla.Transform(carla.Location(x=x, y=y), carla.Rotation(yaw=yaw))
        self.bounding_box = carla.BoundingBox(carla.Location(), carla.Vector3D(2.0, 0.9, 0.8))

    def get_location(self):
        return self.transform.location

    def get_transform(self):
        return self.transform


class FakeLight:
    def __init__(self, x, state, yaw=0.0):
        self.state = state
        self.stop = SimpleNamespace(transform=carla.Transform(carla.Location(x=x), carla.Rotation(yaw=yaw)))

    def get_stop_waypoints(self):
        return [self.stop]

    def get_state(self):
        return self.state


def step(hero=None, others=(), lights=(), speed=0.0, **endings):
    actors = SimpleNamespace(filter=lambda name: list(lights))
    core = SimpleNamespace(hero=hero or FakeVehicle(), npc_vehicles=list(others), map=FakeMap(),
                           world=SimpleNamespace(get_actors=lambda: actors))
    reward = RewardV2()
    reward.reset()
    flags = dict(collision=False, off_road=False, idle=False, falling=False)
    flags.update(endings)
    terms, _ = reward.compute(core, speed, 0.0, **flags)
    return reward, terms, core


class TestRewardV2(unittest.TestCase):
    def test_target_speed(self):
        self.assertEqual(target_speed(math.inf), 20)
        self.assertEqual(target_speed(8), 20)
        self.assertEqual(target_speed(2), 0)
        self.assertAlmostEqual(target_speed(3.5), 3.6 * 3)

    def test_project(self):
        path = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
        along, side = project(path, np.array([[5.0, 1.0], [9.0, 5.0], [-3.0, 0.0], [10.0, 14.0]]))
        np.testing.assert_allclose(along, [5, 15, -3, 24])
        np.testing.assert_allclose(np.abs(side), [1, 1, 0, 0])

    def test_free_road(self):
        reward, terms, _ = step(speed=20)
        self.assertEqual(reward.target, 20)
        self.assertAlmostEqual(sum(terms.values()), 1)
        self.assertAlmostEqual(sum(step(speed=0)[1].values()), 0)

    def test_vehicle_ahead(self):
        # Centres 8 m apart: 4 m of free space
        self.assertAlmostEqual(step(others=[FakeVehicle(8)])[0].target, target_speed(4), places=4)

    def test_vehicles_that_do_not_block(self):
        for other in (FakeVehicle(-8), FakeVehicle(8, 3.5), FakeVehicle(8, -3.5), FakeVehicle(40)):
            self.assertEqual(step(others=[other])[0].target, 20)

    def test_vehicle_that_crosses(self):
        # It stands across the road, so only its width counts
        self.assertAlmostEqual(step(others=[FakeVehicle(8, 2, yaw=90)])[0].target, target_speed(5.1), places=4)

    def test_inside_junction(self):
        self.assertAlmostEqual(
            step(FakeVehicle(105), [FakeVehicle(113)])[0].target, target_speed(4), places=4)

    def test_lights(self):
        red, yellow, green = (getattr(carla.TrafficLightState, name) for name in ("Red", "Yellow", "Green"))
        for state in (red, yellow):
            self.assertAlmostEqual(step(lights=[FakeLight(7, state)])[0].target, target_speed(5), places=4)
        self.assertEqual(step(lights=[FakeLight(7, green)])[0].target, 20)
        self.assertEqual(step(lights=[FakeLight(-1, red)])[0].target, 20)
        self.assertEqual(step(lights=[FakeLight(7, red, yaw=180)])[0].target, 20)

    def test_light_input(self):
        red, green = carla.TrafficLightState.Red, carla.TrafficLightState.Green

        def vector(*lights):
            reward, _, core = step(lights=lights)
            reward.route = SimpleNamespace(get_path=lambda length: np.array([[0.0, 0.0], [30.0, 0.0]]))
            return reward.get_light_vector(core).tolist()

        self.assertEqual(vector(), [1, 0, 0, 0, 1])
        self.assertEqual(vector(FakeLight(12, red)), [0, 0, 0, 1, 0.5])  # 2 m of the 12 are the car
        self.assertEqual(vector(FakeLight(12, green)), [0, 1, 0, 0, 0.5])
        self.assertEqual(vector(FakeLight(12, green), FakeLight(7, red)), [0, 0, 0, 1, 0.25])
        self.assertEqual(vector(FakeLight(-1, red)), [1, 0, 0, 0, 1])
        self.assertEqual(vector(FakeLight(12, carla.TrafficLightState.Off))[:4], [1, 0, 0, 0])

    def test_waiting(self):
        self.assertTrue(step(others=[FakeVehicle(5.5)])[0].is_waiting())
        self.assertFalse(step()[0].is_waiting())

    def test_lane_centre(self):
        self.assertAlmostEqual(step(FakeVehicle(y=0.875))[1]["lane_centre"], -0.5, places=5)
        self.assertAlmostEqual(step(FakeVehicle(y=-0.875))[1]["lane_centre"], -0.5, places=5)

    def test_wrong_way(self):
        terms = step(FakeVehicle(yaw=180))[1]
        self.assertAlmostEqual(terms["heading"], -1, places=5)
        self.assertEqual(terms["wrong_way"], -0.5)

    def test_off_road(self):
        reward, _, core = step(FakeVehicle(y=3))
        self.assertEqual([reward.is_off_road(core) for _ in range(200)], [False] * 199 + [True])
        core.hero = FakeVehicle()
        self.assertFalse(reward.is_off_road(core))
        # Inside a junction, 1.5 m more are allowed
        core.hero = FakeVehicle(105, 3)
        self.assertFalse(any(reward.is_off_road(core) for _ in range(10)))

    def test_time_to_come_back(self):
        # 6 m outside at first, and slowly closer: no ending, and the reward pays for each meter
        reward, _, core = step()
        reward.reset()
        returned = []
        for y in np.linspace(7.75, 1.0, 190):
            core.hero = FakeVehicle(y=y)
            self.assertFalse(reward.is_off_road(core))
            returned.append(reward.compute(
                core, 5.0, 0.0, collision=False, off_road=False, idle=False, falling=False)[0])
        self.assertAlmostEqual(sum(0.99 ** i * terms["returning"] for i, terms in enumerate(returned[1:])), 6, delta=0.1)
        self.assertAlmostEqual(returned[0]["outside"], -1.1, places=4)
        self.assertEqual(returned[-1]["outside"], 0)
        self.assertEqual(returned[0]["speed"], 0)
        self.assertGreater(returned[-1]["speed"], 0)

        core.hero = FakeVehicle(y=10)  # too far away
        self.assertTrue(reward.is_off_road(core))

    def test_time_starts_again(self):
        for back, ends in ((5, True), (25, False)):
            reward, _, core = step()
            result = []
            for y in [3] * 150 + [0] * back + [3] * 100:
                core.hero = FakeVehicle(y=y)
                result.append(reward.is_off_road(core))
            self.assertEqual(any(result), ends)

    def test_weaving_earns_nothing(self):
        def total(path):
            reward, _, core = step()
            reward.reset()
            result = 0.0
            for i, y in enumerate(path):
                core.hero = FakeVehicle(x=0.28 * i, y=y)
                off = reward.is_off_road(core)
                terms, _ = reward.compute(core, 20.0, 0.0, collision=False, off_road=off, idle=False, falling=False)
                result += 0.99 ** i * sum(terms.values())
            return result

        lane, weave = np.zeros(200), 3 * np.sin(np.arange(200) / 15)
        fast = np.interp(np.arange(200), [0, 30], [4, 0])
        slow = np.interp(np.arange(200), [0, 120], [4, 0])
        self.assertGreater(total(lane), total(weave))
        self.assertGreater(total(fast), total(slow))
        self.assertGreater(total(slow), total(np.full(200, 4.0)))

    def test_shifted_start(self):
        settings = {"max_side": 3.0, "max_angle": 60.0}
        start = carla.Transform(carla.Location(x=5, y=2, z=0.5), carla.Rotation(yaw=90))
        for size in (0.3, 1.0):
            shifted = [CarlaCore.shift_start(start, settings, size) for _ in range(500)]
            sides = [5 - t.location.x for t in shifted]
            angles = [t.rotation.yaw - 90 for t in shifted]
            self.assertTrue(2.5 * size < max(map(abs, sides)) <= 3 * size + 1e-5)
            self.assertTrue(50 * size < max(map(abs, angles)) <= 60 * size + 1e-5)

    def test_endings(self):
        for name in ("collision", "off_road", "idle", "falling"):
            self.assertEqual(step(**{name: True})[1]["end"], -100)


if __name__ == "__main__":
    unittest.main()
