#!/usr/bin/env python

"""Checks the rules of the v3 reward, with scripted drives. It does not need the simulator.

Use:  python -m unittest tests.test_reward_v3
"""
import copy
import unittest
from unittest import mock

import carla

from ppo_implementation.ppo_experiment import PPOExperiment
from ppo_implementation.ppo_reward import GAMMA
from ppo_implementation.ppo_reward_v3 import LANE_PENALTIES, RewardV3
from tests.driving import (
    SETTINGS, SMALL_ENDS, STEP, V2_RED_LIGHT, Junction, JunctionPoint, Light, always, drive, move, on_road, stop_after, there_and_back, through_junction)

WEIGHTS = SETTINGS["env_config"]["experiment"]["others"]["reward_weights"]


def total(steps, name):
    return sum(terms[name] for terms in steps)


def count(steps, name):
    return sum(terms[name] != 0 for terms in steps)


class TestSettings(unittest.TestCase):
    def test_weights_are_complete(self):
        RewardV3(WEIGHTS)
        with self.assertRaises(ValueError):
            RewardV3({**WEIGHTS, "other": 1.0})
        with self.assertRaises(ValueError):
            RewardV3({name: value for name, value in WEIGHTS.items() if name != "crash"})
        with self.assertRaises(ValueError):
            RewardV3(WEIGHTS, lane_penalty="other")

    def test_needs_a_route(self):
        config = copy.deepcopy(SETTINGS["env_config"]["experiment"])
        config["others"].update(route=False, light_input=False)
        with self.assertRaises(ValueError):
            PPOExperiment(config)


class TestLane(unittest.TestCase):
    def test_in_the_centre(self):
        for lane_penalty in LANE_PENALTIES:
            terms = drive(on_road(), seconds=5, lane_penalty=lane_penalty)[0][-1]
            self.assertAlmostEqual(terms["speed"], 1.0, places=3)
            self.assertAlmostEqual(terms["progress"], 20 / 3.6 * STEP, places=3)
            self.assertAlmostEqual(sum(terms.values()), 1 + 20 / 3.6 * STEP, places=3)

    def test_beside_the_centre(self):
        half_way = always(1.75 / 2)
        terms = drive(on_road(half_way), seconds=5)[0][-1]
        self.assertAlmostEqual(terms["lane_centre"], -0.5, places=3)
        self.assertAlmostEqual(terms["speed"], 1.0, places=3)
        terms = drive(on_road(half_way), seconds=5, lane_penalty="multiply")[0][-1]
        self.assertEqual(terms["lane_centre"], 0)
        self.assertAlmostEqual(terms["speed"], 0.5, places=3)

    def test_turned(self):
        def turned(time):
            return carla.Transform(carla.Location(), carla.Rotation(yaw=45)), 20.0

        self.assertAlmostEqual(drive(turned, seconds=1)[0][-1]["heading"], -0.25, places=3)
        self.assertAlmostEqual(drive(turned, seconds=1, lane_penalty="multiply")[0][-1]["speed"], 0.5, places=3)

    def test_other_lanes_do_not_pay(self):
        for side in (3.5, 7.0, -3.5):
            steps, experiment, _ = drive(on_road(always(side)))
            outside = abs(side) - 1.75
            for terms in steps:
                self.assertEqual((terms["speed"], terms["progress"]), (0, 0))
                self.assertAlmostEqual(terms["outside"], -0.3 - 0.1 * min(outside, 3), places=3)
            self.assertTrue(experiment.done_off_road)
            self.assertEqual(len(steps), 10 / STEP)
            self.assertEqual(steps[-1]["end"], -100)

    def test_too_far_away(self):
        steps, experiment, _ = drive(on_road(always(1.75 + 8.1)))
        self.assertTrue(experiment.done_off_road)
        self.assertEqual(len(steps), 1)

    def test_leaving_and_returning_earns_nothing(self):
        steps, experiment, _ = drive(on_road(there_and_back(3.5)), seconds=10)
        self.assertFalse(experiment.done_off_road)
        self.assertLess(min(terms["returning"] for terms in steps), 0)
        returning = sum(GAMMA ** index * terms["returning"] for index, terms in enumerate(steps))
        self.assertAlmostEqual(returning, 0, places=3)

    def test_more_space_in_a_junction(self):
        beside = always(2.5)
        inside = [terms["outside"] for terms in drive(
            through_junction("left", side=beside), road=Junction, start_x=20.0, seconds=8)[0]]
        self.assertLess(inside[0], 0)
        self.assertEqual(inside[round(7 / STEP)], 0)


class TestMissedTurn(unittest.TestCase):
    def test_lane_change_is_not_a_missed_turn(self):
        # Over 60 seconds, so also where the number of the road changes
        for side in (3.5, 7.0, -3.5, -7.0):
            for begin in (1, 30, 34, 36):
                steps, experiment, _ = drive(on_road(move(0, side, begin, begin + 2)), seconds=60)
                self.assertEqual(count(steps, "missed_turn"), 0)
                self.assertTrue(experiment.done_off_road)

    def test_wrong_turn(self):
        steps, experiment, _ = drive(through_junction("straight"), road=Junction, start_x=20.0, seconds=20)
        self.assertEqual(total(steps, "missed_turn"), -WEIGHTS["missed_turn"])
        self.assertFalse(experiment.is_failure())

        # No reward from the wrong way until the new route, and the full one after it
        missed = [terms["missed_turn"] != 0 for terms in steps].index(True)
        self.assertAlmostEqual(20 + missed * STEP * 20 / 3.6, JunctionPoint.end, delta=1)
        self.assertLess(steps[missed - 1]["outside"], 0)
        self.assertAlmostEqual(steps[-1]["speed"], 1.0, places=3)

    def test_wrong_turn_in_a_large_junction(self):
        # More than 8 m from the route the episode goes on, as long as the car is on a lane of the junction
        with mock.patch.object(JunctionPoint, "radius", 25.0), mock.patch.object(JunctionPoint, "end", 90.0):
            for side, ends in ((0.0, False), (6.0, True)):
                place = through_junction("straight", side=move(0, side, 7, 10))
                _, experiment, _ = drive(place, road=Junction, start_x=20.0, seconds=12.3)
                self.assertEqual(experiment.done_off_road, ends)
                self.assertGreater(experiment.reward_v2.outside, 8)

    def test_right_turn_is_not_missed(self):
        steps, _, _ = drive(through_junction("left"), road=Junction, start_x=20.0, seconds=20)
        self.assertEqual(count(steps, "missed_turn"), 0)
        self.assertEqual(count(steps, "outside"), 0)


class TestRedLight(unittest.TestCase):
    def test_once(self):
        for side in (always(0.0), move(0, 3.5, 1, 3)):  # also from another lane
            steps = drive(on_road(side), light=Light(30), seconds=12)[0]
            self.assertEqual(count(steps, "red_light"), 1)
            self.assertEqual(total(steps, "red_light"), -WEIGHTS["red_light"])

    def test_when_the_front_passes(self):
        steps = drive(on_road(), light=Light(30), seconds=12)[0]
        crossed = [terms["red_light"] != 0 for terms in steps].index(True)
        self.assertAlmostEqual((crossed + 1) * STEP * 20 / 3.6, 28, delta=0.3)

    def test_green_and_yellow(self):
        self.assertEqual(count(drive(on_road(), light=Light(30, green_at=4), seconds=12)[0], "red_light"), 0)
        yellow = Light(30)
        yellow.get_state = lambda: carla.TrafficLightState.Yellow
        self.assertEqual(count(drive(on_road(), light=yellow, seconds=12)[0], "red_light"), 0)

    def test_red_after_the_front_has_passed(self):
        light = Light(30)
        light.get_state = lambda: (
            carla.TrafficLightState.Red if light.time > 5.2 else carla.TrafficLightState.Yellow)
        self.assertEqual(count(drive(on_road(), light=light, seconds=12)[0], "red_light"), 0)

    def test_stopping(self):
        steps = drive(on_road(speed=stop_after(27)), light=Light(30), seconds=12)[0]
        self.assertEqual(count(steps, "red_light"), 0)

    def test_ends_the_episode(self):
        steps, experiment, output = drive(on_road(), light=Light(30), seconds=12, settings=SMALL_ENDS)
        self.assertTrue(experiment.done_red_light and experiment.is_failure())
        self.assertFalse(experiment.is_truncated())
        self.assertEqual((steps[-1]["red_light"], steps[-1]["end"], count(steps, "red_light")), (-50, 0, 1))
        self.assertAlmostEqual(len(steps) * STEP * 20 / 3.6, 28, delta=0.3)
        self.assertIn("done_red_light", output)

    def test_ending_needs_a_route(self):
        config = copy.deepcopy(V2_RED_LIGHT["env_config"]["experiment"])
        config["others"].update(route=False, light_input=False)
        with self.assertRaises(ValueError):
            PPOExperiment(config)


class TestRedLightWithV2(unittest.TestCase):
    def test_ends_the_episode(self):
        steps, experiment, output = drive(on_road(), light=Light(30), seconds=12, settings=V2_RED_LIGHT)
        self.assertTrue(experiment.done_red_light and experiment.is_failure())
        self.assertFalse(experiment.is_truncated())
        self.assertEqual((steps[-1]["end"], count(steps, "end")), (-100, 1))
        self.assertAlmostEqual(len(steps) * STEP * 20 / 3.6, 28, delta=0.3)
        self.assertIn("done_red_light", output)

    def test_green_and_yellow(self):
        for state in (carla.TrafficLightState.Green, carla.TrafficLightState.Yellow):
            light = Light(30)
            light.get_state = lambda state=state: state
            self.assertEqual(count(drive(on_road(), light=light, seconds=12, settings=V2_RED_LIGHT)[0], "end"), 0)

    def test_waiting_at_the_line(self):
        # 1 m before the line, for longer than the time for standing still
        steps, experiment, _ = drive(on_road(speed=stop_after(27)), light=Light(30), seconds=20, settings=V2_RED_LIGHT)
        self.assertFalse(experiment.is_failure())
        self.assertEqual(count(steps, "end"), 0)

    def test_off_by_default(self):
        settings = copy.deepcopy(V2_RED_LIGHT)
        del settings["env_config"]["experiment"]["others"]["red_light_ends"]
        steps, experiment, _ = drive(on_road(), light=Light(30), seconds=12, settings=settings)
        self.assertFalse(experiment.is_failure())
        self.assertEqual(count(steps, "end"), 0)


class TestEndCosts(unittest.TestCase):
    def test_each_has_its_own_weight(self):
        reward = RewardV3({**WEIGHTS, "crash": 5, "off_road": 1, "standing_still": 2, "falling": 3})
        for ends, cost in (((1, 1, 0, 0), 5), ((0, 1, 0, 0), 1), ((0, 0, 1, 0), 2), ((0, 0, 0, 1), 3), ((0, 0, 0, 0), 0)):
            self.assertEqual(reward.get_end_reward(*ends), -cost)

    def test_small_ends(self):
        weights = SMALL_ENDS["env_config"]["experiment"]["others"]["reward_weights"]
        self.assertEqual({weights[name] for name in ("crash", "red_light", "off_road", "standing_still", "falling")}, {50})


class TestWaiting(unittest.TestCase):
    def test_distance(self):
        # The front of the car is 2 m ahead of its centre. 20 seconds are more than the time for standing still
        for meters, waits in ((27, True), (19, True), (17, False)):
            for situation in ({"light": Light(30)}, {"cars": [(32, 0)]}):
                _, experiment, _ = drive(on_road(speed=stop_after(meters)), seconds=20, **situation)
                self.assertEqual(experiment.done_time_idle, not waits)

    def test_free_road(self):
        steps, experiment, _ = drive(on_road(speed=always(0.0)), seconds=20)
        self.assertTrue(experiment.done_time_idle)
        self.assertEqual(steps[-1]["end"], -WEIGHTS["standing_still"])

    def test_crash(self):
        self.assertEqual(drive(on_road(), crash_at=1.0)[0][-1]["end"], -WEIGHTS["crash"])


class TestConsole(unittest.TestCase):
    def test_next_turn(self):
        output = drive(through_junction("left"), road=Junction, start_x=20.0, seconds=14, print_route=True)[2]
        self.assertEqual(output, "Next: left in 31 m\n")

    def test_missed_turn(self):
        output = drive(through_junction("straight"), road=Junction, start_x=20.0, seconds=14, print_route=True)[2]
        self.assertEqual(output, "Next: left in 31 m\nMissed the turn. Next: follow the lane\n")

    def test_off(self):
        self.assertEqual(drive(through_junction("left"), road=Junction, start_x=20.0, seconds=14)[2], "")


if __name__ == "__main__":
    unittest.main()
