#!/usr/bin/env python

"""Checks which vehicles the reward sees as an obstacle. It does not need the simulator.

Use:  python -m unittest tests.test_reward
"""
import unittest
from types import SimpleNamespace

import carla

from ppo_implementation.ppo_experiment import PPOExperiment


class FakeVehicle:
    """A vehicle that stands still and looks towards +x"""
    def __init__(self, x):
        self.location = carla.Location(x=x, y=0, z=0)

    def get_location(self):
        return self.location

    def get_velocity(self):
        return carla.Vector3D(0, 0, 0)

    def get_transform(self):
        return carla.Transform(self.location, carla.Rotation(pitch=0.1))

    def get_traffic_light(self):
        return None


def standing_reward(*other_positions):
    """Reward of one step while the hero stands still at x=0, inside a junction"""
    experiment = PPOExperiment({"others": {"framestack": 4, "max_time_idle": 600, "max_time_episode": 6400}})
    experiment.reset()
    waypoint = SimpleNamespace(lane_type=carla.LaneType.Driving, is_junction=True)
    core = SimpleNamespace(
        hero=FakeVehicle(0),
        npc_vehicles=[FakeVehicle(x) for x in other_positions],
        map=SimpleNamespace(get_waypoint=lambda *args, **kwargs: waypoint))
    return experiment.compute_reward(None, core)


class TestObstacles(unittest.TestCase):
    def test_free_road(self):
        # The best speed is 20 km/h, so standing still earns nothing
        self.assertAlmostEqual(standing_reward(), 0)

    def test_vehicle_ahead(self):
        # The best speed at 4 m is 12 km/h
        self.assertAlmostEqual(standing_reward(4), 0.4, places=5)

    def test_vehicle_behind(self):
        self.assertAlmostEqual(standing_reward(-4), 0)


if __name__ == "__main__":
    unittest.main()
