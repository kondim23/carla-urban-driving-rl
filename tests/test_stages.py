#!/usr/bin/env python

"""Checks the parts for training in steps: the start from a trained network, the bonus for each junction in
the direction of the route, and the simpler routes. No simulator needed.

Use:  python -m unittest tests.test_stages
"""
import copy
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
from ppo_implementation.ppo_green_area import GreenArea, OneLaneArea
from ppo_implementation.ppo_lane_change import BOTH_LANES_STEPS, LaneChangeArea, SignalStarts
from ppo_implementation.ppo_lane_starts import BEFORE_END, EDGE_ANGLE, NEAR, LaneStarts
from ppo_implementation.ppo_local_run import get_kl_factor, start_from
from ppo_implementation.ppo_model import PPOModel
from ppo_implementation.ppo_pictures import StackPictures, get_next, mirror_packed, pack_classes
from ppo_implementation.ppo_route import Route
from ppo_implementation.ppo_trainer import SignalAdvantages, get_ramp, get_signal_rows
from ppo_implementation.ppo_turn_starts import FURTHEST, NEAREST, TurnStarts
from rllib_integration.carla_core import CarlaCore
from tests.driving import (
    STEP, Crossing, CrossingPoint, EndPoint, Junction, JunctionPoint, RoadPoint, StraightRoad, TCrossing, always, drive,
    get_total, load, move, on_road, there_and_back, through_crossing, through_junction)
from tests.test_route import FakeMap

JUNCTION_END = JunctionPoint.end  # m
V8, LANE_STAGE, ROUTE_STAGE, OWN_LANE, OWN_LANE_ROUTE = (
    load("ppo_config_local_{}.yaml".format(name)) for name in ("v8", "v10", "v11", "v12", "v13"))


DRIVING = load("ppo_config_local_v16.yaml")
ANY_PLACE = load("ppo_config_local_v17.yaml")
ALL_WAYS = load("ppo_config_local_v18.yaml")
TURN_STARTS = load("ppo_config_local_v19.yaml")
TWO_TOWNS = load("ppo_config_local_v20.yaml")
ONE_LANE = load("ppo_config_local_v21.yaml")
SAME_LANE = load("ppo_config_local_v22.yaml")
BETWEEN = load("ppo_config_local_v23.yaml")
MIRROR = load("ppo_config_local_v24.yaml")
WIDE_ROADS = load("ppo_config_local_v25.yaml")
LANE_CHANGE = load("ppo_config_local_v26.yaml")
SIGNAL_LAYERS = load("ppo_config_local_v27.yaml")
SIGNAL_STARTS = load("ppo_config_local_v28.yaml")
ONLY_SIGNALS = load("ppo_config_local_v29.yaml")
DEEP_LAYERS = load("ppo_config_local_v30.yaml")
EDGE_STARTS = load("ppo_config_local_v31.yaml")
OFF_AT_LINE = load("ppo_config_local_v32.yaml")
NEW_LANE = load("ppo_config_local_v33.yaml")
LEAN = load("ppo_config_local_v34.yaml")
ALL_LAYERS = load("ppo_config_local_v35.yaml")
LEAN_BACK = load("ppo_config_local_v36.yaml")
MORE_RANDOM = load("ppo_config_local_v37.yaml")
DRIVE_ON = load("ppo_config_local_v38.yaml")
CALM = load("ppo_config_local_v39.yaml")
SMOOTH = load("ppo_config_local_v40.yaml")


class TestSettings(unittest.TestCase):
    def test_older_settings_do_not_change(self):
        experiment = PPOExperiment(V8["env_config"]["experiment"])
        self.assertFalse(experiment.config["background_activity"]["green_lights"])
        self.assertFalse(experiment.reward_v2.prefer_straight)
        self.assertEqual(experiment.reward_v2.turn_bonus, 0)

    def test_stages(self):
        for settings, straight, bonus in ((LANE_STAGE, True, 0), (ROUTE_STAGE, False, 50),
                                          (OWN_LANE, True, 0), (OWN_LANE_ROUTE, False, 50)):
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


class TestOwnLane(unittest.TestCase):
    """Only the lane of the route pays, and there are 3 seconds to come back to it"""

    def test_settings(self):
        reward = PPOExperiment(V8["env_config"]["experiment"]).reward_v2
        self.assertEqual((reward.own_lane_only, reward.recovery_steps), (False, 200))
        for settings in (OWN_LANE, OWN_LANE_ROUTE):
            reward = PPOExperiment(settings["env_config"]["experiment"]).reward_v2
            self.assertEqual((reward.own_lane_only, reward.recovery_steps), (True, 60))
            self.assertEqual(settings["env_config"]["experiment"]["hero"]["random_start"]["max_side"], 1.5)

    def test_next_lane(self):
        side = move(0.0, 3.5, 1.0, 3.0)
        steps, experiment, _ = drive(on_road(side), settings=OWN_LANE)
        self.assertTrue(experiment.done_off_road)
        self.assertEqual(steps[-1]["end"], -100)
        crossed = next(i for i in range(1, 100) if side(i * STEP) > 1.75)
        self.assertAlmostEqual(len(steps), crossed + 59, delta=1)
        for terms in steps[crossed:]:
            self.assertEqual((terms["distance"], terms["speed"], terms["missed_turn"]), (0, 0, 0))
        steps, experiment, _ = drive(on_road(side), settings=LANE_STAGE, seconds=20.0)
        self.assertFalse(experiment.done_off_road)
        self.assertGreater(steps[-1]["distance"], 0)

    def test_back_in_time(self):
        _, experiment, _ = drive(on_road(there_and_back(2.5)), settings=OWN_LANE, seconds=20.0)
        self.assertFalse(experiment.done_off_road)

    def test_in_the_lane_as_before(self):
        a, b = (drive(on_road(there_and_back(1.6)), settings=settings, seconds=10.0)[0]
                for settings in (OWN_LANE, LANE_STAGE))
        self.assertEqual(a, b)

    def test_junction(self):
        """2.5 m to the side is allowed inside the junction, but not after it"""
        steps, experiment, _ = drive(through_junction("left", side=move(0.0, 2.5, 5.6, 6.5)), start_x=20.0,
                                     settings=OWN_LANE_ROUTE, road=Junction, seconds=18.0)
        self.assertTrue(experiment.done_off_road)
        end = (JUNCTION_END - 20) / (20 / 3.6)  # s
        self.assertAlmostEqual(len(steps) * STEP, end + 3.0, delta=0.4)

    def test_wrong_turn_gets_a_new_route(self):
        steps, _, _ = drive(through_junction("straight"), start_x=20.0, settings=OWN_LANE_ROUTE, road=Junction,
                            seconds=14.0)
        self.assertEqual([t["missed_turn"] for t in steps if t["missed_turn"]], [-10.0])
        self.assertGreater(steps[-1]["distance"], 0)

    def test_needs_the_v2_reward(self):
        settings = load("ppo_config_local_v4.yaml")["env_config"]["experiment"]
        settings["others"]["own_lane_only"] = True
        with self.assertRaises(ValueError):
            PPOExperiment(settings)


class TestFalling(unittest.TestCase):
    def test_height_of_the_road(self):
        """Only the height above the road counts, not the height on the map"""
        for road, car, falls in ((0.0, 0.0, False), (-8.0, -8.0, False), (0.0, -3.0, True), (9.0, 5.0, True)):
            experiment = PPOExperiment(LANE_STAGE["env_config"]["experiment"])
            experiment.reset()
            point = SimpleNamespace(transform=carla.Transform(carla.Location(z=road)))
            hero = SimpleNamespace(get_location=lambda: carla.Location(z=car), get_velocity=carla.Vector3D)
            core = SimpleNamespace(hero=hero, map=SimpleNamespace(get_waypoint=lambda location: point))
            with mock.patch.object(experiment.reward_v2, "is_off_road", return_value=False):
                experiment.get_done_status(None, core)
            self.assertEqual(experiment.done_falling, falls)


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


class TestRightLaneStarts(unittest.TestCase):
    def test_finds_the_lanes_with_another_one_to_their_left(self):
        def lane(lane_id, left=None, lane_type=carla.LaneType.Driving):
            return SimpleNamespace(lane_id=lane_id, lane_type=lane_type, get_left_lane=lambda: left)

        cases = [(lane(-2, lane(-1)), False), (lane(-1, lane(1)), True), (lane(-1), True),
                 (lane(2, lane(1)), False), (lane(-2, lane(-1, lane_type=carla.LaneType.Shoulder)), True)]
        for waypoint, expected in cases:
            core = SimpleNamespace(map=SimpleNamespace(get_waypoint=lambda location: waypoint))
            self.assertEqual(CarlaCore.has_no_left_lane(core, SimpleNamespace(location=None)), expected)


class TestEqualLaneTime(unittest.TestCase):
    def test_starts_in_the_kind_with_less_time(self):
        core = SimpleNamespace(lane_ticks={True: 100.0, False: 50.0})
        self.assertIs(CarlaCore.choose_lane_kind(core), False)
        self.assertEqual(core.lane_ticks, {True: 98.0, False: 49.0})
        core.lane_ticks[False] += 60
        self.assertIs(CarlaCore.choose_lane_kind(core), True)

    def test_the_time_gets_equal_when_one_kind_ends_early(self):
        core = SimpleNamespace(lane_ticks={True: 0.0, False: 0.0})
        time = {True: 0, False: 0}
        for _ in range(500):
            kind = CarlaCore.choose_lane_kind(core)
            ticks = 100 if kind else 1000
            core.lane_ticks[kind] += ticks
            time[kind] += ticks
        self.assertAlmostEqual(time[True] / sum(time.values()), 0.5, delta=0.03)


class TestDrivingStage(unittest.TestCase):
    """Any lane of the direction is right, standing still is the worst and a crash costs less"""
    settings = DRIVING

    def value(self, place, **options):
        return get_total(drive(place, settings=self.settings, **options)[0])

    def test_settings(self):
        experiment = PPOExperiment(self.settings["env_config"]["experiment"])
        reward, random_start = experiment.reward_v2, experiment.config["hero"]["random_start"]
        self.assertEqual((reward.change_lanes, reward.recovery_steps, reward.crash_penalty), (True, 200, 30.0))
        self.assertTrue(random_start["equal_lane_time"])
        self.assertEqual((random_start["max_side"], random_start["grow_episodes"]), (1.5, 100))
        settings = copy.deepcopy(OWN_LANE["env_config"]["experiment"])
        experiment = PPOExperiment(settings)
        self.assertEqual((experiment.idle_speed, experiment.idle_grace), (1.0, 0))
        self.assertEqual(experiment.reward_v2.crash_penalty, 100)
        settings["others"].update(own_lane_only=False, change_lanes=True)
        with self.assertRaises(ValueError):
            PPOExperiment(settings)
        settings = load("ppo_config_local_v4.yaml")["env_config"]["experiment"]
        settings["others"]["idle_cost"] = 1.0
        with self.assertRaises(ValueError):
            PPOExperiment(settings)

    def test_next_lane_is_right(self):
        steps, experiment, _ = drive(on_road(move(0.0, 3.5, 1.0, 3.0)), settings=self.settings, seconds=20.0)
        self.assertFalse(experiment.done_off_road)
        self.assertEqual(sum(t["missed_turn"] + t["outside"] for t in steps), 0)
        self.assertAlmostEqual(steps[-1]["lane_centre"], 0, places=3)
        self.assertGreater(sum(steps[-1].values()), 2)
        self.assertLess(min(t["lane_centre"] for t in steps), -0.9)

    def test_oncoming_lane_and_pavement_are_outside(self):
        for side in (-3.5, 7.0):
            steps, experiment, _ = drive(on_road(move(0.0, side, 1.0, 3.0)), settings=self.settings, seconds=20.0)
            self.assertTrue(experiment.done_off_road)
            self.assertEqual(steps[-1]["end"], -30)
            self.assertEqual((steps[-1]["driving"], steps[-1]["speed"]), (0, 0))

    def test_crawling_is_standing_still(self):
        for speed in (0.0, 2.9):
            steps, experiment, _ = drive(on_road(speed=always(speed)), settings=self.settings)
            self.assertTrue(experiment.done_time_idle)
            self.assertEqual(steps[-1]["end"], -100)
            self.assertAlmostEqual(len(steps) * STEP, 4.0, delta=0.15)
            self.assertEqual((steps[30]["idling"], steps[60]["idling"]), (0, -1))
        self.assertFalse(drive(on_road(speed=always(3.1)), settings=self.settings)[1].done_time_idle)

    def test_bad_driving_pays(self):
        """At each step, also slowly, next to the lane line and turned to the side"""
        for speed in (3.5, 6.0, 10.0, 20.0, 30.0):
            for side in (0.0, 0.9, 1.5):
                for steps in (drive(on_road(always(side), always(speed)), settings=self.settings, seconds=10.0)[0],
                              drive(on_road(there_and_back(side, change=36 / speed), always(speed)),
                                    settings=self.settings, seconds=30.0)[0]):
                    self.assertGreater(min(sum(terms.values()) for terms in steps), 0.1, (speed, side))

    def test_standing_is_worse_than_a_crash(self):
        """From every moment on, also with the discount"""
        drive_on = self.value(on_road())
        for crash in (0.05, 1.0, 2.0, 4.0):
            self.assertLess(self.value(on_road(speed=always(0.0))), self.value(on_road(), crash_at=crash))
            for speed in (3.5, 20.0):
                self.assertLess(self.value(on_road(speed=always(speed)), crash_at=crash),
                                self.value(on_road(speed=always(speed))))
        self.assertGreater(drive_on, 0)
        # while the car stands, waiting for the end is worse than a crash at any later moment
        steps = drive(on_road(speed=always(0.0)), settings=self.settings)[0]
        for moment in range(40, len(steps) - 1):
            crash = [dict(steps[moment], idling=0.0, end=-30.0)]
            self.assertLess(get_total(steps[moment:]), get_total(crash))


class TestAnyPlaceOnTheRoad(TestDrivingStage):
    """The checks of the driving stage also hold without the cost for the distance from the lane centre"""
    settings = ANY_PLACE

    def test_next_lane_is_right(self):
        steps, experiment, _ = drive(on_road(move(0.0, 3.5, 1.0, 3.0)), settings=ANY_PLACE, seconds=20.0)
        self.assertFalse(experiment.done_off_road)
        self.assertEqual(sum(t["missed_turn"] + t["outside"] + t["lane_centre"] for t in steps), 0)

    def test_every_place_pays_the_same(self):
        """In the left lane, in the right lane, on the line between them and next to it"""
        for speed in (5.0, 20.0, 30.0):
            expected = None
            for side in (0.0, 3.5, 1.75, 1.7, 1.8, -1.0, 4.5):
                steps, experiment, _ = drive(
                    on_road(always(side), always(speed)), settings=ANY_PLACE, seconds=50.0, start_y=side)
                rewards = [sum(terms.values()) for terms in steps]
                expected = expected or rewards
                self.assertFalse(experiment.is_failure())
                self.assertEqual(len(rewards), len(expected))
                np.testing.assert_allclose(rewards, expected, atol=1e-6, err_msg=str((speed, side)))

    def test_changing_lanes_costs_nothing(self):
        """Only the angle to the road, which is the same to the left and to the right"""
        to_right = drive(on_road(move(0.0, 3.5, 1.0, 5.0)), settings=ANY_PLACE, seconds=10.0)[0]
        to_left = drive(on_road(move(3.5, 0.0, 1.0, 5.0)), settings=ANY_PLACE, seconds=10.0, start_y=3.5)[0]
        self.assertAlmostEqual(get_total(to_right), get_total(to_left), places=6)
        for steps in (to_right, to_left):
            for terms in steps[1:]:  # the first step plans the route
                self.assertGreater(terms["distance"], 0.25)
                self.assertGreater(sum(terms.values()), 2.1)

    def test_weaving_over_the_line(self):
        steps = drive(
            on_road(lambda time: 1.75 + 0.3 * math.sin(3 * time)), settings=ANY_PLACE, seconds=30.0, start_y=1.75)[0]
        self.assertEqual(sum(t["missed_turn"] + t["outside"] + t["lane_centre"] for t in steps), 0)
        self.assertGreater(min(t["distance"] for t in steps[1:]), 0.25)


class TestAllWays(TestAnyPlaceOnTheRoad):
    """The checks of the driving stage also hold when the reward does not depend on the route"""
    settings = ALL_WAYS

    def cross(self, turn, road=Crossing, way=0, seconds=16.0, **options):
        return drive(through_crossing(turn, **options), road=road, settings=ALL_WAYS, seconds=seconds, way=way)

    def test_settings(self):
        super().test_settings()
        self.assertTrue(PPOExperiment(ALL_WAYS["env_config"]["experiment"]).reward_v2.all_ways)
        settings = copy.deepcopy(ALL_WAYS["env_config"]["experiment"])
        settings["others"]["route"] = False
        with self.assertRaises(ValueError):
            PPOExperiment(settings)

    def test_every_way_pays_the_same(self):
        """At each step, before, in and after the junction, also when the route has another direction"""
        for road, turns in ((Crossing, ("left", "straight", "right")), (TCrossing, ("left", "right"))):
            for turn in turns:
                missed = 0
                for way in range(len(turns)):
                    for speed in (8.0, 20.0, 30.0):
                        steps, experiment, _ = self.cross(
                            turn, road, way, speed=speed, seconds=min(40.0, 340 / speed))
                        self.assertFalse(experiment.is_failure())
                        missed += "straight" != turn and any(t["missed_turn"] for t in steps)
                        expected = 2 - abs(speed - 20) / 20 + speed / 3.6 * STEP
                        self.assertEqual(steps[0]["distance"], 0)
                        for terms in steps[1:]:
                            self.assertAlmostEqual(sum(terms.values()), expected, delta=0.03, msg=(turn, way, speed))
                self.assertEqual(missed, 0)

    def test_beside_the_way(self):
        """The whole width of the lane and the space between two ways also belong to the area"""
        for turn in ("left", "straight", "right"):
            for side in (-1.2, 1.2):
                steps, experiment, _ = self.cross(turn, side=always(side))
                self.assertFalse(experiment.is_failure())
                self.assertEqual(sum(t["outside"] for t in steps), 0, (turn, side))
                self.assertGreater(min(sum(t.values()) for t in steps[1:]), 2.0)

    def test_start_in_a_junction(self):
        """Also at its first and last metre: the area begins under the car and has every way"""
        for turn, meters in (("left", 50.2), ("left", 60.0), ("left", 68.8), ("straight", 55.0), ("right", 59.4)):
            transform = CrossingPoint(meters, turn).transform
            area = GreenArea(Crossing(), transform.location)
            heading = transform.get_forward_vector()
            area.update(transform.location, np.array([heading.x, heading.y]))
            self.assertEqual(area.outside, 0)
            for way in ("left", "straight", "right"):
                self.assertIn("{}True".format(way), {key[0] for key in area.points})

    def test_off_the_road(self):
        """Straight on where the road ends"""
        steps, experiment, _ = self.cross("straight", TCrossing, seconds=40.0)
        self.assertTrue(experiment.done_off_road)
        self.assertEqual(steps[-1]["end"], -30)
        self.assertEqual((steps[-1]["driving"], steps[-1]["speed"], steps[-1]["distance"]), (0, 0, 0))
        self.assertLess(steps[-1]["outside"], -1)

    def test_oncoming_lane_after_a_junction(self):
        for turn in ("left", "straight", "right"):
            for side in (always(-3.5), move(0.0, -3.5, 12.0, 14.0)):
                steps, experiment, _ = self.cross(turn, side=side, seconds=40.0)
                self.assertTrue(experiment.done_off_road, turn)
                self.assertEqual(steps[-1]["driving"], 0)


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


class TestTurnStarts(unittest.TestCase):
    """Starts before the junctions where the road only goes to the left or to the right"""

    @staticmethod
    def get_starts(point):
        ways = [(point(50.5, turn), point(80.0, turn)) for turn in point.turns]
        return TurnStarts(SimpleNamespace(get_topology=lambda: ways + [(point(1.0), point(50.0))]))

    def test_only_left_or_right(self):
        starts = self.get_starts(EndPoint)
        self.assertEqual({turn: len(lanes) for turn, lanes in starts.lanes.items()}, {"left": 1, "right": 1})
        places = [starts.choose().location.x for _ in range(200)]
        self.assertEqual(starts.counts, {"left": 100, "right": 100})
        self.assertTrue(all(50 - FURTHEST - 1 <= x <= 50 - NEAREST + 1 for x in places))
        self.assertGreater(max(places) - min(places), 15)

    def test_no_start_where_the_road_goes_straight_on(self):
        self.assertIsNone(self.get_starts(CrossingPoint).choose())

    def test_settings(self):
        for settings, towns in ((TURN_STARTS, ["Town05_Opt"]), (TWO_TOWNS, ["Town05_Opt", "Town03_Opt"])):
            experiment = PPOExperiment(settings["env_config"]["experiment"])
            self.assertEqual(experiment.config["hero"]["random_start"]["turn_starts"], 0.5)
            self.assertTrue(experiment.config["hero"]["random_start"]["equal_lane_time"])
            self.assertTrue(experiment.reward_v2.all_ways)
            self.assertEqual(experiment.config["town"], towns)
        self.assertEqual(experiment.config["change_town_seconds"], 800)
        self.assertNotIn("turn_starts", ALL_WAYS["env_config"]["experiment"]["hero"]["random_start"])


class TestTwoTowns(unittest.TestCase):
    def setUp(self):
        self.core = core = CarlaCore.__new__(CarlaCore)
        core.config = {"timestep": 0.05}
        core.town, core.town_ticks, core.world = None, 0, mock.Mock()
        core.hero = self.hero = mock.Mock()
        core.traffic_manager = self.traffic_manager = mock.Mock()
        core.experiment_config = {"town": ["A", "B"], "change_town_seconds": 800}

        def load_town(config):
            core.town, core.town_ticks = core.choose_town(config["town"]), 0
        core.setup_experiment = mock.Mock(side_effect=load_town)

    def test_towns_take_turns(self):
        self.core.town = "A"
        self.core.town_ticks = 15999
        self.core.change_town()
        self.assertEqual(self.core.town, "A")
        self.hero.destroy.assert_not_called()
        towns = []
        for _ in range(4):
            self.core.town_ticks = 16000
            self.core.change_town()
            towns.append(self.core.town)
        self.assertEqual(towns, ["B", "A", "B", "A"])
        self.hero.destroy.assert_called_once()
        self.assertIsNone(self.core.hero)
        self.traffic_manager.shut_down.assert_called_once()

    def test_without_the_setting_the_town_stays(self):
        self.core.town_ticks = 10 ** 9
        for config in ({"town": ["A", "B"]}, {"town": ["A"], "change_town_seconds": 800}):
            self.core.experiment_config = config
            self.core.change_town()
        self.core.setup_experiment.assert_not_called()

    def test_first_town_is_random(self):
        self.assertEqual({self.core.choose_town(["A", "B"]) for _ in range(100)}, {"A", "B"})

    def test_lights_are_read_again(self):
        reward = PPOExperiment(ALL_WAYS["env_config"]["experiment"]).reward_v2
        world = mock.Mock()
        world.get_actors.return_value.filter.return_value = []
        core = SimpleNamespace(map=object(), world=world)
        for _ in range(3):
            reward.load_stop_lines(core)
        self.assertEqual(world.get_actors.call_count, 1)
        core.map = object()
        reward.load_stop_lines(core)
        self.assertEqual(world.get_actors.call_count, 2)


class TestOneLane(unittest.TestCase):
    """Only the lane of the start pays, until the next junction"""

    @staticmethod
    def drive(side, speed=always(20.0), start=0.0, seconds=20.0, limit=None, **options):
        settings = copy.deepcopy(ONE_LANE)
        if limit:
            settings["env_config"]["experiment"]["others"]["other_lane_seconds"] = limit
        return drive(on_road(side, speed), settings=settings, start_y=start, seconds=seconds, **options)

    def test_settings(self):
        experiment = PPOExperiment(ONE_LANE["env_config"]["experiment"])
        reward, random_start = experiment.reward_v2, experiment.config["hero"]["random_start"]
        self.assertEqual((reward.all_ways, reward.one_lane, reward.lane_centre_cost), (True, True, 1.0))
        self.assertEqual((reward.crash_penalty, reward.other_lane_penalty, reward.other_lane_limit), (100, 30, 200))
        self.assertEqual((random_start["max_side"], random_start["turn_starts"], random_start["equal_lane_time"]),
                         (1.5, 0.25, True))
        self.assertFalse(PPOExperiment(ALL_WAYS["env_config"]["experiment"]).reward_v2.one_lane)
        settings = copy.deepcopy(ONE_LANE["env_config"]["experiment"])
        settings["others"]["all_ways"] = False
        with self.assertRaises(ValueError):
            PPOExperiment(settings)

    def test_both_lanes_pay_the_same(self):
        for speed in (5.0, 20.0):
            for offset in (0.0, 1.0, -1.0, 1.7):
                left = self.drive(always(offset), always(speed), 0.0, 45.0)[0]
                right = self.drive(always(3.5 + offset), always(speed), 3.5, 45.0)[0]
                self.assertEqual(sum(t["outside"] for t in left), 0)
                np.testing.assert_allclose([sum(t.values()) for t in left], [sum(t.values()) for t in right], atol=1e-6)
                self.assertAlmostEqual(left[50]["lane_centre"], -abs(offset) / 1.75, places=4)
        # leaving to the next lane costs the same from both
        out = [get_total(self.drive(move(a, b, 2.0, 4.0), start=a)[0]) for a, b in ((0.0, 3.5), (3.5, 0.0))]
        self.assertAlmostEqual(*out, places=5)

    def test_bad_driving_in_the_lane_pays(self):
        for start in (0.0, 3.5):
            for speed in (3.5, 6.0, 10.0, 20.0, 30.0):
                for side in (0.0, 0.9, 1.5):
                    for place in (always(start + side), lambda time: start + side * math.sin(speed / 12 * time)):
                        steps = self.drive(place, always(speed), start, 30.0)[0]
                        self.assertGreater(min(sum(t.values()) for t in steps), 0.1, (speed, side))

    def test_other_lane(self):
        for start, other in ((0.0, 3.5), (3.5, 0.0)):
            for limit in (10.0, 3.0):
                steps, experiment, _ = self.drive(move(start, other, 1.0, 3.0), start=start, limit=limit)
                self.assertTrue(experiment.done_off_road)
                self.assertEqual(steps[-1]["end"], -30)
                self.assertEqual([steps[-1][k] for k in ("driving", "speed", "distance")], [0, 0, 0])
                self.assertAlmostEqual(len(steps) * STEP, 2.0 + limit, delta=0.2)

    def test_coming_back_pays_more_than_staying(self):
        """From each moment in the other lane, with 10 and with 3 seconds"""
        for start, other in ((0.0, 3.5), (3.5, 0.0)):
            for limit, moments in ((10.0, (3.5, 6.0, 9.0)), (3.0, (2.2, 2.8))):
                stay = self.drive(move(start, other, 1.0, 2.0), start=start, limit=limit, seconds=40.0)[0]
                for back in moments:
                    path = lambda time: (move(start, other, 1.0, 2.0)(time) if time < back
                                         else move(other, start, back, back + 1.5)(time))
                    steps, experiment, _ = self.drive(path, start=start, limit=limit, seconds=40.0)
                    self.assertFalse(experiment.is_failure(), (limit, back))
                    first = round(back / STEP)
                    self.assertGreater(get_total(steps[first:]), get_total(stay[first:]) + 1, (limit, back))
                never = self.drive(always(start), start=start, limit=limit, seconds=40.0)[0]
                self.assertGreater(get_total(never), get_total(steps))

    def test_standing_still_does_not_pay(self):
        """Less than bad driving in the lane, staying in the other lane, or a crash after 2 seconds of driving"""
        for start in (0.0, 3.5):
            other = 3.5 - start
            stand = get_total(self.drive(always(start), always(0.0), start)[0])
            for place, options in ((always(start + 1.5), {"speed": always(3.5)}), (move(start, other, 1.0, 3.0), {}),
                                   (always(start), {"crash_at": 2.0}), (always(start), {"crash_at": 4.0})):
                self.assertLess(stand, get_total(self.drive(place, start=start, **options)[0]))
            standing, experiment, _ = self.drive(always(other), always(0.0), start)
            self.assertTrue(experiment.done_time_idle)
            self.assertEqual(standing[-1]["end"], -100)
            self.assertLess(get_total(standing), get_total(self.drive(always(other), start=start)[0]) - 1)

    def test_off_the_road(self):
        """The oncoming lane and the pavement cost more than the other lane"""
        for side in (-3.5, 7.5):
            steps, experiment, _ = self.drive(move(0.0, side, 1.0, 2.0), seconds=30.0)
            self.assertTrue(experiment.done_off_road)
            self.assertEqual(steps[-1]["end"], -100)

    def test_every_way_through_a_junction(self):
        """No cost inside it, and the lane after it is the lane of the car"""
        for turn in ("left", "straight", "right"):
            for way in range(3):
                steps, experiment, _ = drive(through_crossing(turn), road=Crossing, settings=ONE_LANE, seconds=16.0, way=way)
                self.assertFalse(experiment.is_failure())
                self.assertGreater(min(sum(t.values()) for t in steps[1:]), 1.9, (turn, way))
                self.assertEqual(sum(t["outside"] for t in steps), 0)

    def test_new_lane_after_a_junction(self):
        """Two lanes, and a junction between x=50 and x=70. The car changes the lane before it or in it"""
        def is_junction(point):
            return 50 <= point.x < 70
        with mock.patch.object(RoadPoint, "is_junction", property(is_junction)):
            area = OneLaneArea(StraightRoad(), carla.Location(x=20))
            seen = []
            for x in np.arange(20, 110, 0.25):
                y = 0.0 if x < 30 else 3.5 if x < 90 else 0.0
                area.update(carla.Location(x=float(x), y=y), np.array([1.0, 0.0]))
                seen.append((float(x), area.in_other_lane, round(area.outside, 2)))
        for x, in_other_lane, outside in seen:
            expected = 30 <= x < 49 or x >= 90
            if not 48 < x < 71:
                self.assertEqual((in_other_lane, outside), (expected, 1.75 if expected else 0.0), x)
            elif 51 < x < 69:
                self.assertEqual((in_other_lane, outside), (False, 0.0), x)


class TestSameLane(unittest.TestCase):
    """The car has to stay in its lane straight on through a junction, but not when it turns"""

    def test_settings(self):
        experiment = PPOExperiment(SAME_LANE["env_config"]["experiment"])
        self.assertTrue(experiment.reward_v2.same_lane)
        self.assertEqual(experiment.config["hero"]["random_start"]["turn_starts"], 0)
        self.assertFalse(PPOExperiment(ONE_LANE["env_config"]["experiment"]).reward_v2.same_lane)
        settings = copy.deepcopy(SAME_LANE["env_config"]["experiment"])
        settings["others"]["one_lane"] = False
        with self.assertRaises(ValueError):
            PPOExperiment(settings)

    def test_change_of_lane_in_a_junction(self):
        """A junction between x=50 and x=70. The car stays in its lane, or changes in the junction or before it"""
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: 50 <= point.x < 70)):
            for start in (0.0, 3.5):
                other = 3.5 - start
                for change in (None, 60, 40):
                    area = OneLaneArea(StraightRoad(), carla.Location(x=20, y=start), same_lane=True)
                    for x in np.arange(20, 110, 0.25):
                        moved = change is not None and x >= change
                        area.update(carla.Location(x=float(x), y=other if moved else start), np.array([1.0, 0.0]))
                        self.assertFalse(area.at_end)
                        if not 48 < x < 71:
                            self.assertEqual((area.in_other_lane, round(area.outside, 2)),
                                             (moved, 1.75 if moved else 0.0), (start, change, x))
                        elif 51 < x < 69:
                            self.assertEqual((area.in_other_lane, area.outside), (False, 0.0), x)

    def test_edge_of_a_junction(self):
        """There, the nearest point can be on the road before the junction again"""
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: 50 <= point.x < 70)):
            area = OneLaneArea(StraightRoad(), carla.Location(x=20), same_lane=True)
            before = RoadPoint(49, 0)
            before.road_id = 0
            area.lane = before
            for point in (RoadPoint(50, 0), before, RoadPoint(51, 0), before, RoadPoint(60, 0), RoadPoint(72, 0)):
                with mock.patch.object(area.map, "get_waypoint", return_value=point):
                    area.update(carla.Location(x=point.x), np.array([1.0, 0.0]))
                self.assertEqual((area.outside, area.at_end), (0.0, False), point.x)
            self.assertEqual(area.lane.x, 72)

    def test_straight_on(self):
        steps, experiment, _ = drive(through_crossing("straight"), road=Crossing, settings=SAME_LANE, seconds=16.0, way=0)
        self.assertFalse(experiment.is_failure() or experiment.done_at_end)
        self.assertEqual(sum(t["outside"] for t in steps), 0)

    def test_turn_where_the_lane_goes_straight_on(self):
        """Every lane after it is right"""
        for turn in ("left", "right"):
            steps, experiment, _ = drive(
                through_crossing(turn), road=Crossing, settings=SAME_LANE, seconds=16.0, way=0)
            self.assertFalse(experiment.is_failure() or experiment.done_at_end)
            self.assertEqual(sum(t["outside"] for t in steps), 0)
            self.assertGreater(min(sum(t.values()) for t in steps[1:]), 1.9)

    def test_only_turns(self):
        """The episode ends at the junction, without a cost, and the training still counts the reward after it"""
        for turn in ("left", "right"):
            steps, experiment, _ = drive(
                through_crossing(turn), road=TCrossing, settings=SAME_LANE, seconds=16.0, way=0)
            self.assertTrue(experiment.done_at_end)
            self.assertFalse(experiment.is_failure())
            self.assertTrue(experiment.is_truncated())
            self.assertEqual(steps[-1]["end"], 0)
            self.assertGreater(sum(steps[-1].values()), 1.9)
            self.assertLess(len(steps) * STEP, 12)


class TestBetweenJunctions(unittest.TestCase):
    """A drive ends without a cost at the next junction"""

    @staticmethod
    def drive(turn="straight", settings=BETWEEN, road=Crossing):
        return drive(through_crossing(turn), road=road, settings=settings, seconds=30.0, way=0)

    def test_settings(self):
        experiment = PPOExperiment(BETWEEN["env_config"]["experiment"])
        reward, random_start = experiment.reward_v2, experiment.config["hero"]["random_start"]
        self.assertEqual((reward.between_junctions, reward.same_lane, reward.one_lane), (True, False, True))
        self.assertEqual((reward.other_lane_limit, reward.other_lane_penalty, reward.crash_penalty), (60, 30, 100))
        self.assertEqual((random_start["lane_starts"], random_start["equal_lane_time"], random_start["turn_starts"],
                          random_start["max_side"]), (True, True, 0, 1.5))
        self.assertFalse(PPOExperiment(ONE_LANE["env_config"]["experiment"]).reward_v2.between_junctions)
        for change in ({"one_lane": False}, {"same_lane": True}):
            settings = copy.deepcopy(BETWEEN["env_config"]["experiment"])
            settings["others"].update(change)
            with self.assertRaises(ValueError):
                PPOExperiment(settings)

    def test_ends_before_the_junction(self):
        """At the same place for every road behind it, with the usual reward in the last step"""
        lengths = set()
        for road in (Crossing, TCrossing):
            for turn in ("left", "right"):
                steps, experiment, _ = self.drive(turn, road=road)
                self.assertTrue(experiment.done_at_end)
                self.assertFalse(experiment.is_failure())
                self.assertTrue(experiment.is_truncated())
                self.assertEqual(steps[-1]["end"], 0)
                self.assertGreater(sum(steps[-1].values()), 1.9)
                lengths.add(len(steps))
        self.assertEqual(len(lengths), 1)

    def test_end_from_both_lanes(self):
        """The car is in its lane or next to it when it gets to the junction at x=50"""
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: 50 <= point.x < 70)):
            for start in (0.0, 3.5):
                for side in (0.0, 1.5, 3.5 if start == 0 else -3.5):
                    area = OneLaneArea(StraightRoad(), carla.Location(x=20, y=start), between_junctions=True)
                    for x in np.arange(20, 60, 0.25):
                        area.update(carla.Location(x=float(x), y=start + side), np.array([1.0, 0.0]))
                        if area.at_end:
                            break
                        self.assertEqual(area.in_other_lane, abs(side) == 3.5)
                    self.assertTrue(47.5 < x <= 50, x)

    def test_direction_and_new_inputs(self):
        for settings, expected in ((BETWEEN, True), (ONE_LANE, False)):
            experiment = PPOExperiment(settings["env_config"]["experiment"])
            self.assertEqual("lane_change" in experiment.get_observation_space().spaces, expected)
        experiment = PPOExperiment(BETWEEN["env_config"]["experiment"])
        experiment.reset()
        experiment.last_images, experiment.current_light = np.zeros((3, 150, 150), np.int16), np.zeros(5, np.float32)
        observation = experiment.get_observation({})[0]
        self.assertEqual(observation["command"].tolist(), [1, 0, 0, 0])  # follow the lane
        self.assertEqual(observation["lane_change"].tolist(), [0, 0])
        self.assertTrue(experiment.get_observation_space().contains(observation))


class TestNewInputs(unittest.TestCase):
    """A trained network gets the inputs for lane changes, and drives as before"""

    @staticmethod
    def make(settings, seed):
        torch.manual_seed(seed)
        experiment = PPOExperiment(settings["env_config"]["experiment"])
        model = PPOModel(observation_space=experiment.get_observation_space(),
                         action_space=experiment.get_action_space(), model_config=settings["model"])
        return model.eval()

    def test_same_outputs(self):
        for changes in ({}, {"extra_layer": 8, "joint_layers": [16]}):
            settings = [copy.deepcopy(s) for s in (ONE_LANE, BETWEEN)]
            for s in settings:
                s["model"].update(changes)
            old, new = self.make(settings[0], 0), self.make(settings[1], 1)
            new.load_with_new_inputs(old)
            generator = np.random.default_rng(0)
            for _ in range(3):
                obs = {"image": torch.from_numpy(generator.integers(0, 4096, (1, 4, 3, 150, 150), dtype=np.int16)),
                       "command": torch.eye(4)[:1], "light": torch.rand(1, 5), "speed": torch.rand(1, 1)}
                more = {**obs, "lane_change": torch.zeros(1, 2)}
                with torch.no_grad():
                    for name in ("policy_net", "value_net"):
                        a, b = old.run(getattr(old, name), obs), new.run(getattr(new, name), more)
                        self.assertTrue(torch.allclose(a, b, atol=1e-6), (name, a, b))
                        if not changes:  # weights 0: also the same when the inputs are used
                            c = new.run(getattr(new, name), {**obs, "lane_change": torch.ones(1, 2)})
                            self.assertTrue(torch.allclose(a, c, atol=1e-6))
            with self.assertRaises(ValueError):
                old.load_with_new_inputs(new)


class TestLaneStarts(unittest.TestCase):
    @staticmethod
    def get_starts(length, **options):
        """A junction before x=0, two lanes, and a junction at x=length"""
        patch = mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < length))
        with patch:
            ways = [(RoadPoint(-1, lane), RoadPoint(0, lane)) for lane in (0, 1, -1)]
            starts = LaneStarts(SimpleNamespace(get_topology=lambda: ways), **options)
            return starts, {kind: [starts.choose(kind) for _ in range(400)] for kind in (True, False)}

    def test_places(self):
        starts, chosen = self.get_starts(100)
        for no_left_lane, y in ((True, 0.0), (False, 3.5)):
            self.assertEqual({round(start.location.y, 1) for start in chosen[no_left_lane]}, {y})
            x = np.array([start.location.x for start in chosen[no_left_lane]])
            self.assertTrue(NEAR[0] <= x.min() and x.max() <= 100 - BEFORE_END)
            self.assertAlmostEqual((x <= NEAR[1]).mean(), 0.73, delta=0.08)

    def test_short_roads_are_left_out(self):
        starts, chosen = self.get_starts(35)
        self.assertEqual(starts.lanes, {True: [], False: []})
        self.assertEqual(set(chosen[True]), {None})

    def test_wide_roads(self):
        def lane(number, count):
            point = SimpleNamespace(lane_id=-number, lane_type=carla.LaneType.Driving, name=(number, count))
            point.get_left_lane = lambda: lane(number - 1, count) if number > 1 else SimpleNamespace(
                lane_id=1, lane_type=carla.LaneType.Driving)
            point.get_right_lane = lambda: lane(number + 1, count) if number < count else None
            return point

        self.assertEqual([LaneStarts.is_wide(lane(number, count)) for number, count in (
            (1, 2), (2, 2), (1, 3), (2, 3), (3, 3))], [False, False, True, True, True])
        for share, many in ((None, 0.1), (0.2, 0.2), (0.0, 0.0)):
            starts = LaneStarts(SimpleNamespace(get_topology=lambda: []), wide_share=share)
            starts.lanes[False] = [[lane(2, 2)] * 100] * 18 + [[lane(2, 3)] * 100, [lane(3, 3)] * 100]
            starts.lanes[True] = [[lane(1, 2)] * 100]  # no wide road: the other ones stay
            with mock.patch.object(LaneStarts, "get_start", staticmethod(lambda point: point.name[1])):
                self.assertAlmostEqual(np.mean([starts.choose(False) == 3 for _ in range(3000)]), many, delta=0.03)
                self.assertEqual({starts.choose(True) for _ in range(50)}, {2})
        self.assertEqual(WIDE_ROADS["env_config"]["experiment"]["hero"]["random_start"]["wide_road_starts"], 0.3)
        self.assertNotIn("wide_road_starts", BETWEEN["env_config"]["experiment"]["hero"]["random_start"])


class TestBendStarts(unittest.TestCase):
    """Some drives start shortly before a sharp bend"""

    @staticmethod
    def get_road(degrees, place=60, length=130):
        """A road that turns by this many degrees within 10 m, from 'place' meters on"""
        return [SimpleNamespace(x=x, transform=SimpleNamespace(rotation=SimpleNamespace(
            yaw=(175 + degrees * min(max(x - place, 0), 10) / 10 + 180) % 360 - 180))) for x in range(length)]

    def test_places(self):
        get = lambda *road: [point.x for point in LaneStarts.get_points_before_bend(self.get_road(*road))]
        for degrees in (34, -34, 21):  # to both sides, also over 180 degrees
            self.assertEqual(get(degrees), list(range(15, 46)))
        self.assertEqual(get(34, 20), [3, 4, 5])
        self.assertEqual((get(34, 5), get(12), get(0), get(34, 5, 8)), ([], [], [], []))

    def test_choose(self):
        starts = LaneStarts(SimpleNamespace(get_topology=lambda: []))
        starts.sharp_bends[True] = [[1, 2], [3]]
        with mock.patch.object(LaneStarts, "get_start", staticmethod(lambda point: point)):
            self.assertEqual({starts.choose_before_bend(True) for _ in range(100)}, {1, 2, 3})
            self.assertIsNone(starts.choose_before_bend(False))

    def test_settings(self):
        """Only the starts at a bend, the calm steering and the start of the training differ from v38"""
        new, old = copy.deepcopy(CALM), copy.deepcopy(DRIVE_ON)
        self.assertEqual(new["env_config"]["experiment"]["hero"]["random_start"].pop("bend_starts"), 0.12)
        self.assertEqual(new["env_config"]["experiment"]["others"].pop("calm_steering"),
                         {"cost": 20.0, "max_side": 0.5, "max_angle": 5.0})
        self.assertEqual(new.pop("start_from")["extra_log_std"], 0.0)
        old.pop("start_from")
        self.assertEqual(new, old)
        self.assertTrue(PPOExperiment(CALM["env_config"]["experiment"]).reward_v2.calm_steering)


class TestLaneChange(unittest.TestCase):
    """A signal asks the car to move from its lane to the one next to it. The junction is at x=100"""

    @staticmethod
    def drive(start, change_at, side=None, length=100, plan_at=10.0):
        """The car starts at x=5 and is in the other lane after 'change_at' meters. One result per step of 0.25 m"""
        seen = []
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < length)):
            area = LaneChangeArea(StraightRoad(), carla.Location(x=5, y=start), share=0.0)
            area.plan = (side, plan_at) if side else None
            for x in np.arange(5, length - 5, 0.25):
                moved = min(1.0, max(0.0, (x - 5 - change_at) / 10)) if change_at is not None else 0.0
                area.update(carla.Location(x=float(x), y=start + moved * (3.5 - 2 * start)), np.array([1.0, 0.0]))
                cost = min(1.0, area.side / (area.width / 2))
                seen.append((float(x) - 5, area.get_vector().tolist(), area.outside, area.in_other_lane, cost))
        return seen, area

    def test_settings(self):
        self.assertEqual(PPOExperiment(LANE_CHANGE["env_config"]["experiment"]).reward_v2.lane_change_share, 0.667)
        self.assertEqual(PPOExperiment(BETWEEN["env_config"]["experiment"]).reward_v2.lane_change_share, 0)
        for name in ("between_junctions", "lane_change_input"):
            settings = copy.deepcopy(LANE_CHANGE["env_config"]["experiment"])
            settings["others"][name] = False
            with self.assertRaises(ValueError):
                PPOExperiment(settings)

    def test_change(self):
        """No step is outside, moving to the new lane costs less and less, and the signal ends in its centre"""
        for start, side, vector in ((0.0, "right", [0, 1]), (3.5, "left", [1, 0])):
            seen, area = self.drive(start, 12.0, side)
            self.assertTrue(area.changed)
            self.assertEqual(max(s[2] for s in seen), 0)
            self.assertEqual([s[1] for s in seen if s[0] < 9.5], [[0, 0]] * 38)
            on = [s for s in seen if s[1] == vector]
            self.assertAlmostEqual(on[0][0], 10, delta=0.5)
            self.assertTrue(22 < on[-1][0] < 28, on[-1][0])
            costs = [s[4] for s in on]
            self.assertAlmostEqual(costs[0], 2 / 3, delta=0.01)
            self.assertTrue(all(b <= a + 1e-6 for a, b in zip(costs, costs[1:])))
            self.assertEqual(seen[-1][1:], ([0, 0], 0.0, False, 0.0))

    def test_no_change_after_the_signal(self):
        """The old lane pays for five seconds. After that the car is in another lane"""
        seen, area = self.drive(0.0, None, "right")
        first = next(i for i, s in enumerate(seen) if s[1] == [0, 1])
        self.assertFalse(area.changed)
        self.assertEqual({(s[2], s[3]) for s in seen[:first + BOTH_LANES_STEPS - 1]}, {(0.0, False)})
        self.assertEqual({(round(s[2], 2), s[3]) for s in seen[first + BOTH_LANES_STEPS + 1:]}, {(1.75, True)})
        self.assertEqual(seen[-1][1], [0, 1])

    def test_without_a_signal(self):
        """The same as in the second stage, also when the car changes its lane"""
        for change_at in (None, 20.0):
            seen, _ = self.drive(0.0, change_at)
            self.assertEqual({tuple(s[1]) for s in seen}, {(0, 0)})
            with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < 100)):
                area = OneLaneArea(StraightRoad(), carla.Location(x=5), between_junctions=True)
                for (driven, _, outside, other, cost) in seen:
                    moved = 0.0 if change_at is None else min(1.0, max(0.0, (driven - change_at) / 10))
                    area.update(carla.Location(x=5 + driven, y=moved * 3.5), np.array([1.0, 0.0]))
                    self.assertEqual((area.outside, area.in_other_lane, min(1.0, area.side / (area.width / 2))),
                                     (outside, other, cost))

    def test_plans(self):
        """Two of three drives, to a side with a lane, with 45 m left. None on a short road"""
        def plans(length, y):
            with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < length)):
                return [LaneChangeArea(StraightRoad(), carla.Location(x=5, y=y), 0.667).plan for _ in range(300)]
        for y, side in ((0.0, "right"), (3.5, "left")):
            found = [plan for plan in plans(65, y) if plan]
            self.assertAlmostEqual(len(found) / 300, 0.667, delta=0.09)
            self.assertEqual({plan[0] for plan in found}, {side})
            self.assertTrue(all(5 <= plan[1] <= 15 for plan in found))
        self.assertEqual(set(plans(50, 0.0)), {None})

    def test_too_late(self):
        """The car was next to its lane until there was not enough room"""
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < 70)):
            area = LaneChangeArea(StraightRoad(), carla.Location(x=5), share=0.0)
            area.plan = ("right", 10.0)
            for x in np.arange(5, 65, 0.25):
                area.update(carla.Location(x=float(x), y=3.5 if x < 40 else 0.0), np.array([1.0, 0.0]))
                self.assertIsNone(area.signal)

    def test_observation(self):
        experiment = PPOExperiment(LANE_CHANGE["env_config"]["experiment"])
        experiment.reset()
        experiment.last_images, experiment.current_light = np.zeros((3, 150, 150), np.int16), np.zeros(5, np.float32)
        _, experiment.reward_v2.green_area = self.drive(0.0, None, "right")
        observation = experiment.get_observation({})[0]
        self.assertEqual(observation["lane_change"].tolist(), [0, 1])
        self.assertTrue(experiment.get_observation_space().contains(observation))


class TestSignalStarts(unittest.TestCase):
    """Starts in the middle of a lane change"""

    def test_settings(self):
        start = [s["env_config"]["experiment"]["hero"]["random_start"] for s in (SIGNAL_STARTS, SIGNAL_LAYERS)]
        self.assertEqual(start[0].pop("signal_starts"), 0.3)
        self.assertEqual(*start)

    def test_places(self):
        """1.5 to 3 m towards the new lane, almost along the road, left and right in turns"""
        starts = SignalStarts()
        start = carla.Transform(carla.Location(x=5, y=0), carla.Rotation(yaw=0))
        for side, sign in (("right", 1), ("left", -1)):
            moved = [starts.get_start(start, side) for _ in range(200)]
            distance = [sign * m.location.y for m in moved]
            self.assertTrue(1.5 <= min(distance) < 1.7 and 2.8 < max(distance) <= 3)
            self.assertTrue(all(abs(m.rotation.yaw) <= 10 for m in moved))
        sides = [starts.choose_side() for _ in range(4)]
        self.assertEqual(sides[:2], sides[2:])
        self.assertEqual(set(sides), {"left", "right"})

    def test_room(self):
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < 100)):
            self.assertEqual([SignalStarts.fits(RoadPoint(x, lane), side) for x, lane, side in (
                (5, 0, "right"), (5, 1, "left"), (5, 0, "left"), (5, 1, "right"), (60, 0, "right"))],
                [True, True, False, False, False])

    def test_starts_become_wider(self):
        starts = SignalStarts()
        seen = []
        for changed in [True] * 13 + [False] * 7 + [True] * 100:
            starts.area = SimpleNamespace(changed=changed)
            starts.count_last()
            starts.clear()
            starts.count_last()  # a drive without a signal at the start does not count
            seen.append(starts.nearest)
        self.assertEqual((seen[19], seen[20]), (1.5, 1.5))
        self.assertEqual(sorted(set(seen)), [0.0, 0.5, 1.0, 1.5])
        self.assertEqual(seen, sorted(seen, reverse=True))

    def drive(self, side, first, last):
        """From 'first' to 'last' meters towards the new lane. The sum of the reward for the place, and the area"""
        start, sign = (0.0, 1) if side == "right" else (3.5, -1)
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < 100)):
            area = LaneChangeArea(StraightRoad(), carla.Location(x=5, y=start), share=1.0, side=side)
            total = 0.0
            for i, x in enumerate(np.arange(5, 60, 0.25)):
                y = start + sign * (first + (last - first) * min(1.0, i / 40))
                area.update(carla.Location(x=float(x), y=y), np.array([1.0, 0.0]))
                self.assertFalse(area.in_other_lane and i < BOTH_LANES_STEPS - 1)
                total += -0.5 if area.outside else 2 - min(1.0, area.side / (area.width / 2))
        return total, area

    def test_following_the_signal_pays_most(self):
        for side in ("left", "right"):
            for first in (0.0, 1.5, 3.0):
                (follow, area), (stay, _), (back, other) = (self.drive(side, first, last) for last in (3.5, first, 0.0))
                self.assertGreater(follow, back + 50)
                self.assertGreaterEqual(follow, stay)
                self.assertTrue(area.changed and area.from_start and not other.changed)
                self.assertEqual((area.asked, other.asked, area.signal, other.signal), (side, side, None, side))


class TestSignalLayers(unittest.TestCase):
    """Five last layers: follow or straight, left, right, and one for each signal for a lane change"""

    CASES = {0: ([1, 0, 0, 0], [0, 0]), 1: ([0, 1, 0, 0], [0, 0]), 2: ([0, 0, 1, 0], [0, 0]),
             3: ([1, 0, 0, 0], [1, 0]), 4: ([1, 0, 0, 0], [0, 1])}  # the layer for each direction and signal

    @staticmethod
    def get_obs(command, signal, count=2):
        torch.manual_seed(5)
        return {"image": torch.randint(0, 4096, (count, 4, 3, 150, 150), dtype=torch.int16),
                "command": torch.tensor([command] * count, dtype=torch.float32), "light": torch.rand(count, 5),
                "speed": torch.rand(count, 1), "lane_change": torch.tensor([signal] * count, dtype=torch.float32)}

    def test_settings(self):
        self.assertTrue(SIGNAL_LAYERS["model"]["signal_layers"])
        self.assertNotIn("signal_layers", LANE_CHANGE["model"])
        self.assertEqual(SIGNAL_LAYERS["env_config"], LANE_CHANGE["env_config"])
        settings = copy.deepcopy(ONE_LANE)
        settings["model"]["signal_layers"] = True
        with self.assertRaises(ValueError):
            TestNewInputs.make(settings, 0)

    def test_starts_like_the_trained_network(self):
        """In every layer, from a network with and without the inputs for the signals"""
        for settings in (BETWEEN, ONE_LANE):
            old, new = TestNewInputs.make(settings, 0), TestNewInputs.make(SIGNAL_LAYERS, 1)
            with torch.no_grad():
                if settings is BETWEEN:  # the second stage does not train the weights of the signals
                    for name in ("policy_net", "value_net"):
                        getattr(old, name).output.weight[:, -2:] = 0
                new.load_with_new_inputs(old)
                for case in self.CASES.values():
                    obs, same = self.get_obs(*case), self.get_obs(*case)
                    if settings is ONE_LANE:
                        del same["lane_change"]
                    for name in ("policy_net", "value_net"):
                        a, b = old.run(getattr(old, name), same), new.run(getattr(new, name), obs)
                        self.assertTrue(torch.allclose(a, b, atol=1e-5), (name, case))
            again = TestNewInputs.make(SIGNAL_LAYERS, 2)
            again.load_with_new_inputs(new)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(new.state_dict().values(), again.state_dict().values())))

    def test_layers(self):
        """The direction or the signal chooses the layer, and no step of the optimiser changes the unused ones"""
        for name in ("policy_net", "value_net"):
            model = TestNewInputs.make(SIGNAL_LAYERS, 0)
            network = getattr(model, name)
            optimiser = torch.optim.Adam(network.parameters(), lr=0.01)
            for used in ([0], [3, 4], [1], [2]):
                before = [layer.weight.detach().clone() for layer in network.outputs]
                optimiser = torch.optim.Adam(network.parameters(), lr=0.01)
                for number in used + used:
                    optimiser.zero_grad()
                    model.run(network, self.get_obs(*self.CASES[number])).square().sum().backward()
                    optimiser.step()
                changed = [i for i, layer in enumerate(network.outputs) if not torch.equal(layer.weight, before[i])]
                self.assertEqual(changed, used)
        with torch.no_grad():
            straight = model.run(network, self.get_obs([0, 0, 0, 1], [0, 0]))
            network.outputs[0].bias += 1
            self.assertTrue(torch.allclose(model.run(network, self.get_obs([0, 0, 0, 1], [0, 0])), straight + 1))

    def test_different_steering_in_different_places(self):
        """The difference that a signal makes depends on the pictures"""
        model = TestNewInputs.make(SIGNAL_LAYERS, 0)
        with torch.no_grad():
            model.policy_net.outputs[3].weight.normal_(std=0.1)
            change = (model.run(model.policy_net, self.get_obs([1, 0, 0, 0], [1, 0], 4))
                      - model.run(model.policy_net, self.get_obs([1, 0, 0, 0], [0, 0], 4)))[:, 1]
        self.assertGreater(float(change.std()), 1e-4)

    def test_training_and_randomness(self):
        model = TestNewInputs.make(SIGNAL_LAYERS, 0)
        obs = self.get_obs([1, 0, 0, 0], [0, 1])
        with torch.no_grad():
            before = model._forward({"obs": obs})["action_dist_inputs"]
            trained = model._forward_train({"obs": obs})["action_dist_inputs"]
            model.raise_randomness(0.5)
            after = model._forward({"obs": obs})["action_dist_inputs"]
        self.assertTrue(torch.allclose(before, trained, atol=1e-5))
        self.assertTrue(torch.allclose(after - before, torch.tensor([[0, 0, 0.5, 0.5]]), atol=1e-5))


class TestOnlySignals(unittest.TestCase):
    """Only the two last layers for a lane change learn to drive"""

    def test_settings(self):
        self.assertEqual({k: v for k, v in ONLY_SIGNALS["model"].items() if k != "train_only_signals"}, SIGNAL_STARTS["model"])
        self.assertEqual(ONLY_SIGNALS["training"], SIGNAL_STARTS["training"])
        reward = [PPOExperiment(s["env_config"]["experiment"]).reward_v2 for s in (ONLY_SIGNALS, SIGNAL_STARTS)]
        self.assertEqual([r.steps_after_change for r in reward], [60, None])
        for r in reward:
            r.steps_after_change = None
        self.assertEqual(vars(reward[0]), vars(reward[1]))  # no other change of the reward
        settings = copy.deepcopy(BETWEEN)
        settings["model"]["train_only_signals"] = True
        with self.assertRaises(ValueError):
            TestNewInputs.make(settings, 0)

    def test_locked(self):
        """After steps of the optimiser over mixed decisions, the car drives exactly the same without a signal"""
        model = TestNewInputs.make(ONLY_SIGNALS, 0)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
        cases = [TestSignalLayers.get_obs(*case) for case in TestSignalLayers.CASES.values()]
        obs = {name: torch.cat([case[name] for case in cases]) for name in cases[0]}
        for _ in range(2):
            optimiser.zero_grad()
            out = model._forward_train({"obs": obs})
            values = model.run_after_first(model.value_net, obs, out["embeddings"])
            (out["action_dist_inputs"].square().sum() + values.square().sum()).backward()
            optimiser.step()
        changed = {name for name, value in model.state_dict().items() if not torch.equal(value, before[name])}
        self.assertEqual({name for name in changed if name.startswith("policy_net")},
                         {"policy_net.outputs.{}.{}".format(i, part) for i in (3, 4) for part in ("weight", "bias")})
        self.assertIn("value_net.features.1.weight", changed)

    def test_advantages(self):
        """Mean 0 and standard deviation 1 over the decisions with a signal. The others and the extra ones are 0"""
        signal = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 0], [0, 1.0]])
        batch = {"obs": {"lane_change": signal}, "loss_mask": torch.tensor([True, True, True, True, False]),
                 "advantages": torch.tensor([50.0, 1, 2, 3, 70])}
        self.assertEqual(get_signal_rows(batch).tolist(), [False, True, True, True, False])
        SignalAdvantages()(rl_module=None, batch={"default_policy": batch}, episodes=[])
        size = math.sqrt(1.5)
        self.assertTrue(torch.allclose(batch["advantages"], torch.tensor([0, -size, 0, size, 0])))

    def test_drive_ends_after_the_change(self):
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < 100)):
            area = LaneChangeArea(StraightRoad(), carla.Location(x=5, y=0), share=0.0, later_side="right", steps_after=60)
            self.assertEqual(area.plan[0], "right")
            seen = []
            for x in np.arange(5, 95, 0.25):
                area.update(carla.Location(x=float(x), y=0.0 if area.signal is None and not area.changed else 3.5),
                            np.array([1.0, 0.0]))
                seen.append((area.changed, area.at_end))
        self.assertEqual(seen.index((True, True)) - seen.index((True, False)), 60)

    def test_starts(self):
        """Enough room, and a lane on the side of the signal"""
        class Lanes:
            def choose(self, no_left_lane):
                return SimpleNamespace(location=SimpleNamespace(x=random.choice([5, 48, 80]), lane=random.choice([0, 1])))
        map_ = SimpleNamespace(get_waypoint=lambda place: RoadPoint(place.x, place.lane))
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < 100)):
            for side, lane in (("right", 0), ("left", 1)):
                for room, places in ((45, {5, 48}), (55, {5})):
                    starts = [SignalStarts().choose_start(Lanes(), map_, side, room).location for _ in range(50)]
                    self.assertEqual({s.lane for s in starts}, {lane})
                    self.assertEqual({s.x for s in starts}, places)



class TestEdgeStarts(unittest.TestCase):
    """Starts near the line, where only the layer that follows the lane learns to drive"""

    def test_settings(self):
        start = [s["env_config"]["experiment"]["hero"]["random_start"] for s in (EDGE_STARTS, WIDE_ROADS)]
        self.assertEqual({k: v for k, v in start[0].items() if k != "edge_starts"}, start[1])
        self.assertEqual(EDGE_STARTS["training"], WIDE_ROADS["training"])
        reward = [vars(PPOExperiment(s["env_config"]["experiment"]).reward_v2) for s in (EDGE_STARTS, WIDE_ROADS)]
        self.assertEqual(*reward)
        for wrong in ({"signal_layers": False, "signal_hidden_size": None}, {"train_only_signals": True}):
            settings = copy.deepcopy(EDGE_STARTS)
            settings["model"].update(wrong)
            with self.assertRaises(ValueError):
                TestNewInputs.make(settings, 0)

    def test_all_layers_learn(self):
        """Only the starts are different from the second stage, and every weight can learn"""
        new = copy.deepcopy(ALL_LAYERS)
        self.assertEqual(new["env_config"]["experiment"]["hero"]["random_start"].pop("edge_starts"), 0.5)
        self.assertEqual(new, WIDE_ROADS)
        model = TestNewInputs.make(ALL_LAYERS, 0)
        self.assertTrue(all(value.requires_grad for value in model.parameters()))

    def test_places(self):
        """Inside the lane, near the line on this side, and turned to the centre more often than away from it"""
        start = carla.Transform(carla.Location(x=5, y=0), carla.Rotation(yaw=0))
        for side, sign in (("right", 1), ("left", -1)):
            moved = [LaneStarts.move_to_edge(start, side) for _ in range(400)]
            distance = np.array([sign * m.location.y for m in moved])
            inwards = np.array([-sign * m.rotation.yaw for m in moved])
            self.assertTrue(1.0 <= distance.min() < 1.1 and 1.6 < distance.max() <= 1.701)
            self.assertTrue(EDGE_ANGLE[0] - 0.01 <= inwards.min() < 0 and 18 < inwards.max() <= EDGE_ANGLE[1] + 0.01)
            exact = LaneStarts.move_to_edge(start, side, 1.2, 10)
            self.assertAlmostEqual(exact.location.y, sign * 1.2, places=4)
            self.assertAlmostEqual(exact.rotation.yaw, -sign * 10, places=4)

    def test_side_with_another_lane(self):
        """The car comes from the lane on this side, and it is not in that lane at the start"""
        starts, _ = TestLaneStarts.get_starts(100)
        map_ = SimpleNamespace(get_waypoint=lambda location: RoadPoint(location.x, round(location.y / 3.5)))
        for side, y in (("right", 0.0), ("left", 3.5)):
            for _ in range(50):
                start = starts.choose_at_edge(map_, side)
                self.assertAlmostEqual(start.location.y, y, places=4)
                moved = LaneStarts.move_to_edge(start, side)
                self.assertLess(abs(moved.location.y - y), 1.75)

    def test_only_follow_learns(self):
        """After steps of the optimiser, the turns and the lane changes drive exactly as before"""
        model = TestNewInputs.make(EDGE_STARTS, 0)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
        cases = [TestSignalLayers.get_obs(*case) for case in TestSignalLayers.CASES.values()]
        obs = {name: torch.cat([case[name] for case in cases]) for name in cases[0]}
        for _ in range(3):
            optimiser.zero_grad()
            out = model._forward_train({"obs": obs})
            values = model.run_after_first(model.value_net, obs, out["embeddings"])
            (out["action_dist_inputs"].square().sum() + values.square().sum()).backward()
            optimiser.step()
        changed = {name for name, value in model.state_dict().items() if not torch.equal(value, before[name])}
        self.assertEqual({name for name in changed if name.startswith("policy_net")},
                         {"policy_net.outputs.0.{}{}".format(layer, part)
                          for layer in ("", "hidden.", "hidden_output.") for part in ("weight", "bias")})
        self.assertIn("value_net.features.1.weight", changed)


class TestSignalOffAtLine(unittest.TestCase):
    """The network sees the signal only until the centre of the car is in the new lane"""

    def test_settings(self):
        self.assertEqual([OFF_AT_LINE[k] for k in ("model", "training")], [DEEP_LAYERS[k] for k in ("model", "training")])
        start = [s["env_config"]["experiment"]["hero"]["random_start"] for s in (OFF_AT_LINE, DEEP_LAYERS)]
        self.assertEqual(start[0], {**start[1], "signal_starts_from": 1.0, "signal_starts_to": 1.5})
        reward = [vars(PPOExperiment(s["env_config"]["experiment"]).reward_v2) for s in (OFF_AT_LINE, DEEP_LAYERS)]
        self.assertEqual(reward[0], {**reward[1], "signal_off_at_line": True})
        settings = copy.deepcopy(EDGE_STARTS)
        settings["env_config"]["experiment"]["others"]["signal_off_at_line"] = True
        with self.assertRaises(ValueError):
            PPOExperiment(settings["env_config"]["experiment"])

    def test_starts_before_the_line(self):
        starts = SignalStarts(1.0, 1.5)
        start = carla.Transform(carla.Location(x=5, y=0), carla.Rotation(yaw=0))
        distance = [starts.get_start(start, "right").location.y for _ in range(200)]
        self.assertTrue(1.0 <= min(distance) < 1.1 and 1.4 < max(distance) <= 1.501)

    def test_signal(self):
        """It goes off at the line and stays off, also when the car comes back. The reward does not change"""
        for side, start, sign in (("right", 0.0, 1), ("left", 3.5, -1)):
            with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < 100)):
                areas = [LaneChangeArea(StraightRoad(), carla.Location(x=5, y=start), share=1.0, side=side, off_at_line=off)
                         for off in (True, False)]
                seen = []
                for i, moved in enumerate([0, 1, 1.7, 1.8, 1.7, 1, 2, 3.5]):
                    for area in areas:
                        area.update(carla.Location(x=5.0 + i, y=start + sign * moved), np.array([1.0, 0.0]))
                    seen.append([float(area.get_vector().sum()) for area in areas])
                    self.assertEqual(*[(a.side, a.outside, a.width, a.signal, a.near_steps) for a in areas])
                self.assertEqual([on for on, _ in seen], [1, 1, 1, 0, 0, 0, 0, 0])
                self.assertEqual({on for _, on in seen}, {1})
                self.assertEqual(areas[0].asked, side)

    def test_start_network(self):
        """From a network of the second part of stage 2: the changed layer follows the lane, the others are the old ones"""
        old, new = TestNewInputs.make(EDGE_STARTS, 0), TestNewInputs.make(OFF_AT_LINE, 1)
        with torch.no_grad():
            old.policy_net.outputs[0].hidden_output.weight.normal_()
        new.load_with_new_inputs(old)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(old.state_dict().values(), new.state_dict().values())))
        learning = {name.split(".")[1] for name, weights in new.policy_net.named_parameters() if weights.requires_grad}
        self.assertEqual(learning, {"3", "4"})


class TestNewLaneAfterLine(unittest.TestCase):
    """After the line, only the new lane pays"""

    @staticmethod
    def drive(moves, side="right", start=0.0, sign=1, **options):
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < 100)):
            area = LaneChangeArea(StraightRoad(), carla.Location(x=5, y=start), side=side, **options)
            seen = []
            for i, moved in enumerate(moves):
                area.update(carla.Location(x=5.0 + 0.2 * i, y=start + sign * moved), np.array([1.0, 0.0]))
                seen.append((round(area.outside, 3), area.in_other_lane, round(area.side / (area.width / 2), 3)))
        return seen

    def test_settings(self):
        self.assertEqual([NEW_LANE[k] for k in ("model", "training")], [OFF_AT_LINE[k] for k in ("model", "training")])
        old, new = (copy.deepcopy(s["env_config"]) for s in (OFF_AT_LINE, NEW_LANE))
        reward = [vars(PPOExperiment(c["experiment"]).reward_v2) for c in (new, old)]
        self.assertEqual(reward[0], {**reward[1], "new_lane_after_line": True})
        self.assertTrue(new["experiment"]["others"].pop("new_lane_after_line"))
        self.assertEqual(new, old)
        settings = copy.deepcopy(EDGE_STARTS)
        settings["env_config"]["experiment"]["others"]["new_lane_after_line"] = True
        with self.assertRaises(ValueError):
            PPOExperiment(settings["env_config"]["experiment"])

    def test_same_until_the_car_comes_back(self):
        """Before the line and in the new lane nothing changes, and crossing the line never costs anything"""
        moves = [0, 1, 1.7, 1.74, 1.76, 1.8, 2.5, 3.5, 2.0]
        for side, start, sign in (("right", 0.0, 1), ("left", 3.5, -1)):
            new, old = (self.drive(moves, side, start, sign, new_lane_after_line=on) for on in (True, False))
            self.assertEqual(new, old)
            self.assertTrue(all(outside == 0 for outside, _, _ in new))
            costs = [cost for _, _, cost in new[:8]]
            self.assertEqual(costs, sorted(costs, reverse=True))

    def test_cross_and_come_back(self):
        moves = [0, 1.0, 1.8, 1.7, 1.0, 0.0, 1.8, 3.5]
        for side, start, sign in (("right", 0.0, 1), ("left", 3.5, -1)):
            new, old = (self.drive(moves, side, start, sign, new_lane_after_line=on) for on in (True, False))
            self.assertEqual([outside for outside, _, _ in new], [0, 0, 0, 0.05, 0.75, 1.75, 0, 0])
            self.assertEqual([other for _, other, _ in new], [False, False, False, True, True, True, False, False])
            self.assertTrue(all(outside == 0 for outside, _, _ in old))


class TestChangeHeading(unittest.TestCase):
    """Until the line, the best heading is a lean to the new lane"""

    def test_settings(self):
        self.assertEqual([LEAN[k] for k in ("model", "training")], [OFF_AT_LINE[k] for k in ("model", "training")])
        old, new = (copy.deepcopy(s["env_config"]) for s in (OFF_AT_LINE, LEAN))
        self.assertIsNone(PPOExperiment(old["experiment"]).reward_v2.change_heading)
        self.assertEqual(PPOExperiment(new["experiment"]).reward_v2.change_heading,
                         new["experiment"]["others"].pop("change_heading"))
        self.assertEqual(new, old)
        settings = copy.deepcopy(EDGE_STARTS)
        settings["env_config"]["experiment"]["others"]["change_heading"] = {}
        with self.assertRaises(ValueError):
            PPOExperiment(settings["env_config"]["experiment"])

    @staticmethod
    def get_heading_terms(settings, side, moved, degrees, crossed=False, yaw=0.0):
        """The heading part of one step, 'moved' meters towards the new lane, 'degrees' to its side"""
        reward = PPOExperiment(settings["env_config"]["experiment"]).reward_v2
        reward.rules = {**reward.rules, "obstacles": False}
        start, sign = (0.0, 1) if side == "right" else (3.5, -1)
        area = LaneChangeArea(StraightRoad(), carla.Location(x=5, y=start), side=side, off_at_line=True)
        area.crossed = crossed
        angle = sign * degrees
        area.update(carla.Location(x=6.0, y=start + sign * moved), np.array([1.0, 0.0]))
        turn = math.radians(yaw)
        area.direction = np.array([math.cos(turn), math.sin(turn)])  # a curve: the road has turned here
        reward.route, reward.green_area, reward.outside, reward.returned = None, area, area.outside, 0.0
        transform = carla.Transform(carla.Location(x=6.0, y=start + sign * moved), carla.Rotation(yaw=yaw + angle))
        hero = mock.Mock(get_location=lambda: transform.location, get_transform=lambda: transform)
        reward.missed_turn = reward.crossed_red = reward.done_other_lane = False
        reward.last_location, reward.last_speed = None, 0.0
        with mock.patch.object(reward, "get_thesis_target", lambda *args: 20.0):
            terms, _ = reward.compute(mock.Mock(hero=hero, map=StraightRoad()), 15.0, 0.0, False, False, False, False)
        return terms

    def test_best_lean(self):
        """15 degrees at the old centre and 12.3 at the line, to the left and to the right, also in a curve"""
        for side in ("left", "right"):
            for yaw in (0.0, 40.0, -170.0):
                for moved, best in ((0.0, 15.0), (1.0, 15.0), (1.74, math.degrees(math.atan2(1.76, 8.0)))):
                    get = lambda degrees: self.get_heading_terms(LEAN, side, moved, degrees, yaw=yaw)["heading"]
                    self.assertAlmostEqual(get(best), 0.0, places=4)
                    self.assertAlmostEqual(get(best - 9), -6.0 * 9 / 180, places=4)
                    self.assertAlmostEqual(get(best + 9), -6.0 * 9 / 180, places=4)
                    self.assertLess(get(-10), get(0))

    def test_only_until_the_line(self):
        """After the line, or without the setting, the angle to the lane counts. All other parts never change"""
        for side in ("left", "right"):
            for moved, degrees, crossed in ((0.5, 12, False), (1.8, 12, False), (2.5, 5, True), (1.0, 5, True)):
                new, old = (self.get_heading_terms(s, side, moved, degrees, crossed) for s in (LEAN, OFF_AT_LINE))
                self.assertAlmostEqual(old["heading"], -degrees / 180, places=4)
                if crossed or moved > 1.75:
                    self.assertAlmostEqual(new["heading"], old["heading"], places=6)
                else:
                    self.assertGreater(new["heading"], -6.0 * 3.1 / 180)
                self.assertEqual({**new, "heading": 0}, {**old, "heading": 0})


class TestMoreRandom(unittest.TestCase):
    """More random actions only for the layers that learn"""

    def test_settings(self):
        new = copy.deepcopy(MORE_RANDOM)
        self.assertEqual(new.pop("start_from"), {"extra_log_std": 0.5})
        self.assertEqual(new, {k: v for k, v in LEAN.items() if k != "start_from"})

    def test_only_layers_that_learn(self):
        """A signal for a lane change: more random. Without one, the actions stay the same"""
        model = TestNewInputs.make(MORE_RANDOM, 0)
        for name, case in TestSignalLayers.CASES.items():
            obs = TestSignalLayers.get_obs(*case)
            with torch.no_grad():
                before = model._forward({"obs": obs})["action_dist_inputs"]
                model.raise_randomness(0.5)
                after = model._forward({"obs": obs})["action_dist_inputs"]
                model.raise_randomness(-0.5)
            more = 0.5 if name >= 3 else 0.0
            self.assertTrue(torch.allclose(after - before, torch.tensor([[0, 0, more, more]]), atol=1e-5), name)


class TestDriveOn(unittest.TestCase):
    """The layer that follows the lane learns what comes before and after a lane change"""

    def test_settings(self):
        others = DRIVE_ON["env_config"]["experiment"]["others"]
        old = LEAN_BACK["env_config"]["experiment"]["others"]
        names = ("lane_change_share", "signal_off_at_line", "new_lane_after_line", "change_heading")
        self.assertEqual({k: v for k, v in others.items() if k not in names}, old)
        self.assertEqual(others["change_heading"], LEAN["env_config"]["experiment"]["others"]["change_heading"])
        self.assertEqual(DRIVE_ON["training"], LEAN_BACK["training"])
        reward = PPOExperiment(DRIVE_ON["env_config"]["experiment"]).reward_v2
        self.assertTrue(reward.has_signals)
        self.assertEqual((reward.lane_change_share, reward.steps_after_change), (0, None))
        self.assertFalse(PPOExperiment(LEAN_BACK["env_config"]["experiment"]).reward_v2.has_signals)

    def test_signals_only_from_the_start_points(self):
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < 100)):
            for side in (None, "right"):
                plans = [LaneChangeArea(StraightRoad(), carla.Location(x=5, y=0), share=0.0, later_side=side).plan
                         for _ in range(50)]
                self.assertEqual({plan and plan[0] for plan in plans}, {side})

    def test_start_network(self):
        """It drives exactly like the network of the lane changes, and only the layer without a signal learns"""
        old, new = TestNewInputs.make(MORE_RANDOM, 0), TestNewInputs.make(DRIVE_ON, 1)
        new.load_with_new_inputs(old)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(old.state_dict().values(), new.state_dict().values())))
        learning = {name.split(".")[1] for name, weights in new.policy_net.named_parameters() if weights.requires_grad}
        self.assertEqual(learning, {"0"})

    def test_decisions_that_count(self):
        """The mirror image of the training of the lane changes: only the decisions without a signal"""
        signal = torch.tensor([[1, 0], [0, 0], [0, 0], [0, 0], [0, 0.0]])
        batch = {"obs": {"lane_change": signal}, "loss_mask": torch.tensor([True, True, True, True, False]),
                 "advantages": torch.tensor([50.0, 1, 2, 3, 70])}
        self.assertEqual(get_signal_rows(batch, False).tolist(), [False, True, True, True, False])
        SignalAdvantages(False)(rl_module=None, batch={"default_policy": batch}, episodes=[])
        size = math.sqrt(1.5)
        self.assertTrue(torch.allclose(batch["advantages"], torch.tensor([0, -size, 0, size, 0])))

    def test_heading_after_the_line(self):
        """Towards the new lane until the line, and then back to the centre of that lane"""
        setting = {"look_ahead": 8.0, "max_angle": 15.0}
        with mock.patch.object(RoadPoint, "is_junction", property(lambda point: not 0 <= point.x < 100)):
            area = LaneChangeArea(StraightRoad(), carla.Location(x=5, y=0), share=0.0, side="right",
                                  off_at_line=True, new_lane_after_line=True)
            leans = []
            for x, y in ((5, 1.0), (6, 2.5), (7, 4.5)):
                area.update(carla.Location(x=float(x), y=y), np.array([1.0, 0.0]))
                leans.append((area.get_lean(**setting) is not None, area.get_lean_back(**setting) > 0))
        self.assertEqual(leans, [(True, True), (False, True), (False, False)])


class TestLaneHeading(unittest.TestCase):
    """Beside the centre of the lane, the best heading is a lean back to it"""

    def test_settings(self):
        new = copy.deepcopy(LEAN_BACK)
        self.assertEqual(new["env_config"]["experiment"]["others"].pop("lane_heading"),
                         {"cost": 6.0, "look_ahead": 8.0, "max_angle": 15.0})
        self.assertEqual(new, ALL_LAYERS)
        self.assertIsNone(PPOExperiment(ALL_LAYERS["env_config"]["experiment"]).reward_v2.lane_heading)
        new["env_config"]["experiment"]["others"].update(lane_heading={}, one_lane=False, between_junctions=False)
        with self.assertRaises(ValueError):
            PPOExperiment(new["env_config"]["experiment"])

    @staticmethod
    def get_terms(settings, y, degrees, yaw=0.0):
        """One step at 'y' meters to the right of the centre, 'degrees' to the right"""
        reward = PPOExperiment(settings["env_config"]["experiment"]).reward_v2
        reward.rules = {**reward.rules, "obstacles": False}
        turn = math.radians(yaw)
        road = carla.Transform(carla.Location(x=6.0, y=0.0), carla.Rotation(yaw=yaw))
        place = carla.Location(x=6.0 - y * math.sin(turn), y=y * math.cos(turn))
        area = OneLaneArea(StraightRoad(), carla.Location(x=5, y=0), between_junctions=True)
        area.lane = SimpleNamespace(transform=road, lane_width=3.5)
        area.last, area.outside_area = np.array([place.x, place.y]), 0.0
        area.direction = np.array([math.cos(turn), math.sin(turn)])
        area.measure(area.last)
        reward.route, reward.green_area, reward.outside, reward.returned = None, area, area.outside, 0.0
        transform = carla.Transform(place, carla.Rotation(yaw=yaw + degrees))
        hero = mock.Mock(get_location=lambda: transform.location, get_transform=lambda: transform)
        reward.missed_turn = reward.crossed_red = reward.done_other_lane = False
        reward.last_location, reward.last_speed = None, 0.0
        with mock.patch.object(reward, "get_thesis_target", lambda *args: 20.0):
            return reward.compute(mock.Mock(hero=hero, map=StraightRoad()), 15.0, 0.0, False, False, False, False)[0]

    def test_best_heading(self):
        """To the left on the right side and the other way round, 0 in the centre, also in a curve"""
        for yaw in (0.0, 40.0, -170.0):
            for y in (-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0):
                best = -math.copysign(min(15.0, math.degrees(math.atan2(abs(y), 8.0))), y)
                self.assertAlmostEqual(self.get_terms(LEAN_BACK, y, best, yaw)["heading"], 0.0, places=4)
                for more in (-9, 9):
                    self.assertAlmostEqual(
                        self.get_terms(LEAN_BACK, y, best + more, yaw)["heading"], -6.0 * 9 / 180, places=4)

    def test_only_the_heading(self):
        """All other parts of the reward stay the same"""
        for y, degrees in ((0.0, 5), (1.0, -8), (-1.5, 3), (2.0, -10)):
            new, old = (self.get_terms(settings, y, degrees) for settings in (LEAN_BACK, ALL_LAYERS))
            self.assertAlmostEqual(old["heading"], -abs(degrees) / 180, places=4)
            self.assertEqual({**new, "heading": 0}, {**old, "heading": 0})

    def test_with_a_lane_change(self):
        """Before the line, the lean of the lane change counts, and after it the one of the lane"""
        settings = copy.deepcopy(LEAN)
        settings["env_config"]["experiment"]["others"]["lane_heading"] = {
            "cost": 3.0, "look_ahead": 8.0, "max_angle": 15.0}
        get = TestChangeHeading.get_heading_terms
        self.assertAlmostEqual(get(settings, "right", 0.5, 15)["heading"], 0.0, places=4)
        self.assertAlmostEqual(get(settings, "right", 0.5, 6)["heading"], -6.0 * 9 / 180, places=4)
        lean = math.degrees(math.atan2(1.0, 8.0))
        for side in ("left", "right"):
            self.assertAlmostEqual(get(settings, side, 2.5, lean, crossed=True)["heading"], 0.0, places=4)


class TestCalmSteering(unittest.TestCase):
    """Near the centre of the lane, the car should steer as the bend needs it"""

    SETTING = {"cost": 20.0, "max_side": 0.5, "max_angle": 5.0}

    def get_cost(self, steer, side=0.0, degrees=0.0, bend=0.0, lean=None, **area):
        reward = PPOExperiment(LEAN_BACK["env_config"]["experiment"]).reward_v2
        reward.calm_steering = self.SETTING
        reward.green_area = SimpleNamespace(**{"lane": True, "side": side, "get_curvature": lambda length: bend, **area})
        return reward.get_calm_steering(steer, math.radians(degrees), lean)

    def test_settings(self):
        settings = copy.deepcopy(LEAN_BACK)["env_config"]["experiment"]
        self.assertIsNone(PPOExperiment(settings).reward_v2.calm_steering)
        settings["others"]["calm_steering"] = self.SETTING
        self.assertEqual(PPOExperiment(settings).reward_v2.calm_steering, self.SETTING)
        del settings["others"]["lane_heading"]
        settings["others"].update(one_lane=False, between_junctions=False)
        with self.assertRaises(ValueError):
            PPOExperiment(settings)

    def test_cost(self):
        self.assertEqual(self.get_cost(0.0), 0.0)
        self.assertAlmostEqual(self.get_cost(0.1), -0.2)
        self.assertAlmostEqual(self.get_cost(-0.1), -0.2)
        self.assertAlmostEqual(self.get_cost(0.0388, bend=0.02), 0.0)  # as much as a bend to the right needs
        self.assertAlmostEqual(self.get_cost(-0.0388, bend=0.02), -20 * 0.0776 ** 2)

    def test_free_places(self):
        """No cost to catch the car, during a signal or inside a junction"""
        for place in ({"side": 0.6}, {"degrees": 6.0}, {"degrees": -6.0}, {"signal": "left"}, {"lane": None},
                      {"degrees": 0.0, "lean": math.radians(6.0)}):
            self.assertEqual(self.get_cost(0.5, **place), 0.0, place)
        self.assertLess(self.get_cost(0.5, degrees=6.0, lean=math.radians(3.0)), 0.0)

    def test_only_this_part(self):
        """All other parts of the reward stay the same, and without the setting this one is 0"""
        new = copy.deepcopy(LEAN_BACK)
        new["env_config"]["experiment"]["others"]["calm_steering"] = self.SETTING
        with mock.patch.object(OneLaneArea, "get_curvature", lambda area, length: 0.05):
            for y in (0.0, 0.3, 1.0):
                costly, usual = (TestLaneHeading.get_terms(settings, y, 0.0) for settings in (new, LEAN_BACK))
                self.assertEqual(usual["calm_steering"], 0.0)
                self.assertAlmostEqual(costly["calm_steering"], 0.0 if y > 0.5 else -20 * 0.097 ** 2)
                self.assertEqual({**costly, "calm_steering": 0}, {**usual, "calm_steering": 0})

    def test_curvature(self):
        area = OneLaneArea(StraightRoad(), carla.Location(x=5, y=0), between_junctions=True)
        point = lambda yaw, is_junction=False: SimpleNamespace(
            transform=carla.Transform(carla.Location(), carla.Rotation(yaw=yaw)), is_junction=is_junction)
        for before, after, degrees in ((0, 10, 10), (175, -175, 10), (-175, 175, -10), (350, 0, 10)):
            area.lane = SimpleNamespace(transform=point(before).transform, next=lambda length: [point(after)])
            self.assertAlmostEqual(area.get_curvature(5.0), math.radians(degrees) / 5, places=5)
        area.lane.next = lambda length: [point(40, True)]
        self.assertEqual(area.get_curvature(5.0), 0.0)


class TestSmoothSteering(unittest.TestCase):
    """The network learns to take smaller steps with its steering from one decision to the next"""

    @staticmethod
    def get_obs(signals, has_next):
        """One decision after the other, with other pictures and numbers at the next one"""
        now, after = ({name: torch.cat([TestSignalLayers.get_obs([1, 0, 0, 0], signal, 1)[name] for signal in signals])
                       for name in ("image", "command", "light", "speed", "lane_change")} for _ in range(2))
        generator = torch.Generator().manual_seed(1)
        for obs in (now, after):
            obs["image"] = torch.randint(0, 4096, obs["image"].shape, dtype=torch.int16, generator=generator)
        after["lane_change"] = torch.cat([now["lane_change"][1:], now["lane_change"][-1:]])
        return {**now, **{"next_" + name: value for name, value in after.items()}, "has_next": torch.tensor(has_next)}

    def test_settings(self):
        for name in ("v40", "v41"):
            settings = load("ppo_config_local_{}.yaml".format(name))
            self.assertEqual(settings["env_config"], DRIVE_ON["env_config"])
            self.assertEqual(settings["training"], DRIVE_ON["training"])
            self.assertEqual({k: v for k, v in settings["model"].items() if k != "smooth_steering"}, DRIVE_ON["model"])
            self.assertEqual(settings["start_from"]["extra_log_std"], 0.0)
        self.assertIsNone(TestNewInputs.make(DRIVE_ON, 0).smooth_steering)  # off by default
        settings = copy.deepcopy(SMOOTH)
        settings["model"]["train_only_follow"] = False
        with self.assertRaises(ValueError):
            TestNewInputs.make(settings, 0)

    def test_ramp(self):
        self.assertEqual([get_ramp(n, 8000) for n in (0, 400, 4000, 8000, 20000)], [0, 0.05, 0.5, 1, 1])
        self.assertEqual(get_ramp(0, 0), 1)

    def test_steps(self):
        """By hand: only decisions with a next one, without a signal at both, and that count for the training"""
        model = TestNewInputs.make(SMOOTH, 0)
        none, left = [0, 0], [1, 0]
        obs = self.get_obs([none, none, left, none, none, none], [True, True, True, True, True, False])
        batch = {"obs": obs, "loss_mask": torch.tensor([True, True, True, True, False, True])}
        with torch.no_grad():
            now = model.run(model.policy_net, obs)
            after = model.run(model.policy_net, {name[5:]: v for name, v in obs.items() if name.startswith("next_")})
            steps = model.get_steering_steps(batch, now)
            squares = (now[:, 1] - after[:, 1]) ** 2
            self.assertGreater(float(squares.min()), 0)
            self.assertTrue(torch.allclose(steps, (squares[0] + squares[3]) / 2))  # 1 and 2 have a signal on one side
            batch["loss_mask"][:] = False
            self.assertEqual(float(model.get_steering_steps(batch, now)), 0)

    def test_only_the_follow_layer_learns(self):
        """The steps get smaller, only with weights of the layer that follows the lane"""
        model = TestNewInputs.make(SMOOTH, 0)
        with torch.no_grad():  # the hidden part starts with 0, as in a new network
            model.policy_net.outputs[0].hidden_output.weight.normal_(0, 0.01)
        obs = self.get_obs([[0, 0]] * 4, [True] * 4)
        optimiser = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        seen = []
        for _ in range(3):
            optimiser.zero_grad()
            out = model._forward_train({"obs": obs})
            steps = model.get_steering_steps({"obs": obs}, out["action_dist_inputs"])
            steps.backward()
            learned = {name for name, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
            self.assertTrue(learned and all(name.startswith("policy_net.outputs.0.") for name in learned), learned)
            optimiser.step()
            seen.append(float(steps.detach()))
        self.assertGreater(seen[0], seen[-1])

    def test_next_decision(self):
        """Two parts of drives in one table: the next pictures and numbers, never from the other part"""
        def make_part(length, first, value):  # 'first' older observations, then 'length' decisions with the extra one
            images = value + np.arange(first + length + 1, dtype=np.int16)[:, None, None, None]
            numbers = np.asarray(images[:, 0, 0], dtype=np.float32)

            class Part:
                observations = SimpleNamespace(lookback=first, data={"image": images, "speed": numbers})

                def __len__(self):
                    return length
            return Part()

        parts, seen = [make_part(5, 0, 100), make_part(4, 3, 200)], []
        for smooth in (None, {"cost": 1.0}):
            module, batch = SimpleNamespace(smooth_steering=smooth, class_table=torch.zeros(1)), []
            connector = StackPictures(num_frames=3, for_update=True)
            connector.add_batch_item = connector.add_n_batch_items = lambda b, column, items, n, episode: b.append(items)
            connector.add_table(module, batch, parts)
            seen.append((module.pictures.flatten().tolist(), batch))
        for plain, items in zip(seen[0][1], seen[1][1]):
            self.assertEqual(set(plain), {"image", "speed"})
            self.assertTrue(all(np.array_equal(plain[name], items[name]) for name in plain))  # off: nothing changes
        self.assertEqual([items["has_next"].tolist() for items in seen[1][1]], [[1, 1, 1, 0, 0], [1, 1, 0, 0]])
        table = seen[1][0]
        for items in seen[1][1]:
            for i in np.flatnonzero(items["has_next"]):
                self.assertEqual(items["next_speed"][i], items["speed"][i] + 1)
                self.assertEqual(table[items["next_image"][i][-1]], table[items["image"][i][-1]] + 1)
                self.assertEqual(items["next_image"][i].tolist(), items["image"][i + 1].tolist())
                self.assertEqual(table[items["next_image"][i][-1]], items["next_speed"][i])


class TestDeepLayers(unittest.TestCase):
    """Last layers with a hidden part"""

    def test_settings(self):
        self.assertEqual({k: v for k, v in DEEP_LAYERS["model"].items() if k != "signal_hidden_size"}, ONLY_SIGNALS["model"])
        self.assertEqual([DEEP_LAYERS[k] for k in ("training", "env_config")], [ONLY_SIGNALS[k] for k in ("training", "env_config")])
        settings = copy.deepcopy(BETWEEN)
        settings["model"]["signal_hidden_size"] = 128
        with self.assertRaises(ValueError):
            TestNewInputs.make(settings, 0)

    def test_starts_like_the_trained_network(self):
        """Exactly the same outputs as with plain last layers, and the same weights after a save"""
        old, plain, deep = TestNewInputs.make(BETWEEN, 0), TestNewInputs.make(ONLY_SIGNALS, 1), TestNewInputs.make(DEEP_LAYERS, 1)
        plain.load_with_new_inputs(old)
        deep.load_with_new_inputs(old)
        with torch.no_grad():
            for case in TestSignalLayers.CASES.values():
                obs = TestSignalLayers.get_obs(*case)
                for name in ("policy_net", "value_net"):
                    self.assertTrue(torch.equal(plain.run(getattr(plain, name), obs), deep.run(getattr(deep, name), obs)))
        again = TestNewInputs.make(DEEP_LAYERS, 2)
        again.load_with_new_inputs(deep)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(deep.state_dict().values(), again.state_dict().values())))

    def test_only_two_learn(self):
        """After three steps of the optimiser, only the two layers for a lane change drive in a different way"""
        model = TestNewInputs.make(DEEP_LAYERS, 0)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        cases = [TestSignalLayers.get_obs(*case) for case in TestSignalLayers.CASES.values()]
        obs = {name: torch.cat([case[name] for case in cases]) for name in cases[0]}
        optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(3):
            optimiser.zero_grad()
            out = model._forward_train({"obs": obs})
            values = model.run_after_first(model.value_net, obs, out["embeddings"])
            (out["action_dist_inputs"].square().sum() + values.square().sum()).backward()
            optimiser.step()
        changed = {name for name, value in model.state_dict().items() if not torch.equal(value, before[name])}
        self.assertEqual({name for name in changed if name.startswith("policy_net")},
                         {"policy_net.outputs.{}.{}{}".format(i, layer, part) for i in (3, 4)
                          for layer in ("", "hidden.", "hidden_output.") for part in ("weight", "bias")})
        self.assertIn("value_net.outputs.3.hidden.weight", changed)


class TestMirror(unittest.TestCase):
    def make(self):
        torch.manual_seed(0)
        space = Dict({"image": Box(0, 4095, (3, 36, 36), np.int16), "command": Box(0.0, 1.0, (4,), np.float32),
                      "lane_change": Box(0.0, 1.0, (2,), np.float32)})
        settings = {"conv_filters": [[4, [5, 5], 4], [8, [5, 5], 4], [16, [3, 3], 1]], "num_frames": 4,
                    "class_layers": True, "mirror_loss": 0.1, "mirror_cameras": [1, 0, 2]}
        model = PPOModel(observation_space=space, action_space=Box(-1.0, 1.0, (2,), float), model_config=settings)
        obs = {"image": torch.randint(0, 4096, (2, 4, 3, 36, 36), dtype=torch.int16),
               "command": torch.eye(4)[[1, 3]], "lane_change": torch.tensor([[1.0, 0.0], [0.0, 0.0]])}
        return model, obs

    def test_settings(self):
        self.assertEqual(PPOExperiment(MIRROR["env_config"]["experiment"]).cameras,
                         ["cam_sem_seg_right", "cam_sem_seg_left", "cam_sem_seg_front"])
        self.assertEqual(MIRROR["model"]["mirror_cameras"], [1, 0, 2])
        self.assertNotIn("mirror_loss", BETWEEN["model"])

    def test_picture(self):
        image = np.random.default_rng(0).integers(0, 29, (3, 20, 30))
        expected = pack_classes(image[..., ::-1])
        self.assertTrue(np.array_equal(mirror_packed(torch.from_numpy(pack_classes(image))).numpy(), expected))

    def test_two_mirrors_change_nothing(self):
        model, obs = self.make()
        once = model.mirror(obs)
        self.assertTrue(torch.equal(once["image"][:, :, 0], mirror_packed(obs["image"][:, :, 1])))
        self.assertEqual(once["command"].argmax(1).tolist(), [2, 3])  # right instead of left, and still straight on
        self.assertEqual(once["lane_change"].tolist(), [[0.0, 1.0], [0.0, 0.0]])
        twice = model.mirror(once)
        for name in obs:
            self.assertTrue(torch.equal(twice[name], obs[name]))

    def test_loss(self):
        model, obs = self.make()
        with torch.no_grad():
            mirrored = model.mirror(obs)
            outputs, values = model.run(model.policy_net, obs), model.run(model.value_net, obs).squeeze(-1)
            other = model.run(model.policy_net, mirrored) * torch.tensor([1.0, -1.0, 1.0, 1.0])
            other_values = model.run(model.value_net, mirrored).squeeze(-1)
            actions, value = model.get_mirror_loss(obs, outputs, values)
            expected = ((outputs - other)[:, :2] / outputs[:, 2:].exp()) ** 2 + (outputs - other)[:, 2:] ** 2
            self.assertAlmostEqual(float(actions), float(expected.sum(1).mean()), places=5)
            self.assertAlmostEqual(float(value), float(((values - other_values) ** 2).mean()), places=5)
            for part in model.get_mirror_loss(obs, other, other_values):
                self.assertLess(float(part), 1e-9)  # nothing, when both situations have the same action

    def test_learning_makes_both_sides_equal(self):
        model, obs = self.make()
        optimizer = torch.optim.Adam(model.parameters(), 0.001)
        parts = []
        for _ in range(30):
            loss = sum(model.get_mirror_loss(
                obs, model.run(model.policy_net, obs), model.run(model.value_net, obs).squeeze(-1)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            parts.append(float(loss))
        self.assertLess(parts[-1], 0.2 * parts[0])


if __name__ == "__main__":
    unittest.main()
