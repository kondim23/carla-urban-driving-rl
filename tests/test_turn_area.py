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
from ppo_implementation.ppo_model import ALL_LAYERS, JUNCTION_LAYERS
from ppo_implementation.ppo_navigator import NEXT_TURNS, plan_turn
from ppo_implementation.ppo_reward import RewardV2
from ppo_implementation.ppo_route import COMMANDS
from ppo_implementation.ppo_trainer import CustomPPOLearner, SignalAdvantages, get_signal_rows
from ppo_implementation.ppo_turn_area import TurnArea
from ppo_implementation.ppo_turn_drives import TurnDrives
from rllib_integration.carla_core import CarlaCore
from tests.driving import load
from tests.test_navigator import make_lane
from tests.test_stages import TestNewInputs, TestSignalLayers

DRIVE_ON = load("ppo_config_local_v38.yaml")
LEFT, RIGHT = (load("ppo_config_local_v{}.yaml".format(number)) for number in (42, 46))
LATER, LINE = (load("ppo_config_local_v{}.yaml".format(number)) for number in (43, 45))
EDGE, JUNCTIONS = (load("ppo_config_local_v{}.yaml".format(number)) for number in (44, 47))
EYES = load("ppo_config_local_v48.yaml")
NEAREST = load("ppo_config_local_v49.yaml")
BY_LANE = load("ppo_config_local_v50.yaml")
CALMER = load("ppo_config_local_v51.yaml")
EYES_RIGHT = load("ppo_config_local_v52.yaml")
MIRROR = load("ppo_config_local_v53.yaml")
TIGHTER = load("ppo_config_local_v54.yaml")
FROM_END = load("ppo_config_local_v55.yaml")
PUSH = load("ppo_config_local_v56.yaml")
NO_EYES = load("ppo_config_local_v57.yaml")
RIGHT_PUSH = load("ppo_config_local_v58.yaml")
WHOLE = load("ppo_config_local_v59.yaml")
SWEEP = load("ppo_config_local_v60.yaml")
WIDE = load("ppo_config_local_v61.yaml")
WHEEL = copy.deepcopy(WHOLE)
WHEEL["env_config"]["experiment"]["others"].update(wheel_input=True, wheel_speed=1.5)
TURNS = copy.deepcopy(LEFT)
TURNS["model"]["train_only_turns"] = True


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

        def plan(lane, side, next_side=None, map_=None, is_near=False):
            number, own = next(key for key, value in lanes.items() if value is lane)
            if side != own:
                return None
            turn = plan_turn(lane, side, next_side, is_near=is_near)
            if map_ is not None:
                turn = turn._replace(number_after=turn.wanted)  # as if it had an own way
            turn.way[0].get_junction = lambda: SimpleNamespace(id=number)
            return turn._replace(before=lane)
        with mock.patch.object(TurnDrives, "get_last_points", staticmethod(lambda map_: list(lanes.values()))), \
                mock.patch("ppo_implementation.ppo_turn_drives.plan_turn", plan), \
                mock.patch.object(TurnDrives, "get_length_before", staticmethod(lambda turn: 15)):
            drives = TurnDrives("map", **options)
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

    def test_backward(self):
        """The starts move from the turn back to the road before it"""
        drives, _ = self.make(sides=["left"], backward_rounds=[20, 60])
        with mock.patch.object(drives, "add_next_turn", lambda turn: turn):
            length = len(drives.turns["left"][0].way)
            for rounds, earliest in ((0, 0.5 * length), (20, 0.5 * length), (40, 0.25 * length - 7.5), (59, -14.4)):
                chosen = [drives.choose(rounds) for _ in range(500)]
                places = np.array([place for _, place in chosen])
                self.assertEqual({turn.side for turn, _ in chosen}, {"left"})
                self.assertAlmostEqual(places.min(), earliest, delta=0.6)
                self.assertAlmostEqual(places.max(), 0.8 * length, delta=0.6)
            places = np.array([drives.choose(60)[1] for _ in range(500)])
        self.assertAlmostEqual((places == -15).mean(), 0.5, delta=0.1)

    def test_both_lanes(self):
        """Half to each lane, on each side. The next turn always tells which one"""
        with mock.patch("ppo_implementation.ppo_turn_drives.get_next_turns", lambda turn: ["left", "right", "straight"]):
            _, chosen = self.make(own_ways=True, blocked_ways=[[1, 9]])
            for side, other in (("left", "right"), ("right", "left")):
                turns = [turn for turn, _ in chosen if turn.side == side]
                self.assertEqual(sum(turn.wanted == 2 for turn in turns), 50)
                self.assertTrue(all((turn.wanted == 2) == (turn.next_turn == other) for turn in turns))
                self.assertEqual({turn.next_turn for turn in turns}, {"left", "right", "straight"})
            _, chosen = self.make(own_ways=True, blocked_ways=[[1, -1]])  # the lane of these turns
        self.assertEqual({turn.wanted for turn, _ in chosen}, {1})
        self.assertFalse(any(turn.next_turn == {"left": "right", "right": "left"}[turn.side] for turn, _ in chosen))

    def test_only_lane(self):
        """All drives lead to this lane, and the next turn always fits to it"""
        new = copy.deepcopy(NEAREST)
        self.assertEqual(new["env_config"]["experiment"]["hero"]["random_start"]["turn_drives"].pop("only_lane"), "nearest")
        self.assertEqual(new, EYES)
        with mock.patch("ppo_implementation.ppo_turn_drives.get_next_turns", lambda turn: ["left", "right", "straight"]):
            for name, wanted in (("nearest", {1}), ("farthest", {2})):
                _, chosen = self.make(own_ways=True, only_lane=name)
                self.assertEqual({turn.wanted for turn, _ in chosen}, wanted)
                self.assertTrue(all((turn.next_turn == {"left": "right", "right": "left"}[turn.side]) == (name == "farthest")
                                    for turn, _ in chosen))
        for wrong in ({"only_lane": "nearest"}, {"only_lane": "left", "own_ways": True}):
            with self.assertRaises(ValueError):
                self.make(**wrong)

    def test_mix(self):
        """v60: a side can come more than once, and two of three left turns lead to the nearest lane"""
        start = SWEEP["env_config"]["experiment"]["hero"]["random_start"]
        self.assertAlmostEqual(sum(start["drive_mix"].values()), 1)
        self.assertEqual({side: start["turn_drives"]["sides"].count(side) for side in ("left", "right", "straight")},
                         {"left": 3, "right": 2, "straight": 2})
        with mock.patch("ppo_implementation.ppo_turn_drives.get_next_turns", lambda turn: ["left", "right", "straight"]):
            drives, _ = self.make(own_ways=True, sides=["left", "right", "left"], nearest_shares={"left": 0.67})
            turns = [drives.choose()[0] for _ in range(3000)]
            self.assertEqual(sum(turn.side == "left" for turn in turns), 2000)
            for side, share, delta in (("left", 0.67, 0.05), ("right", 0.5, 0.001)):
                wanted = np.array([turn.wanted for turn in turns if turn.side == side])
                self.assertAlmostEqual((wanted == 1).mean(), share, delta=delta)
        for wrong in ({"nearest_shares": {"left": 0.5}}, {"nearest_shares": {"left": 2}, "own_ways": True},
                      {"nearest_shares": {"straight": 0.5}, "own_ways": True}):
            with self.assertRaises(ValueError):
                self.make(**wrong)
        experiment = PPOExperiment(SWEEP["env_config"]["experiment"])
        self.assertEqual((experiment.wheel_trend, experiment.wheel_speed, experiment.wheel_play), (0.5, 1.5, 0.0))

    def test_wide_starts(self):
        """v61: only the starts and the average of the steering are different. Each distance and angle comes equally often, and the car is on its lanes"""
        new = copy.deepcopy(WIDE)
        sizes = new["env_config"]["experiment"]["hero"]["random_start"]["turn_drives"].pop("wide_starts")
        others = new["env_config"]["experiment"]["others"]
        self.assertEqual((others["wheel_trend"], others["wheel_speed"]), (1.0, 1.5))
        others["wheel_trend"] = 0.5
        self.assertEqual(new, SWEEP)
        experiment = PPOExperiment(WIDE["env_config"]["experiment"])
        for steer in (0.2, -0.1, 0.3):
            self.assertAlmostEqual(experiment.get_calm_steering(steer), steer)
        self.assertIsNone(self.make()[0].wide_starts)  # off by default
        drives, _ = self.make(wide_starts=sizes)
        turn = drives.turns["left"][0]
        with mock.patch("ppo_implementation.ppo_turn_drives.stays_on_lanes", return_value=True) as fits:
            for place in (-15, -5, 0, 10):
                exact = TurnDrives.get_start(turn, place, exact=True)
                right, beside, angles = exact.get_right_vector(), [], []
                for _ in range(1000):
                    start = drives.get_wide_start(turn, place)
                    way = start.location - exact.location
                    beside.append(way.x * right.x + way.y * right.y)
                    angles.append(start.rotation.yaw - exact.rotation.yaw)
                    self.assertAlmostEqual(math.hypot(way.x, way.y), abs(beside[-1]), places=3)
                for values, size in ((beside, sizes[0]), (angles, sizes[1])):
                    self.assertLessEqual(np.abs(values).max(), size + 0.001)
                    self.assertGreater(np.abs(values).max(), 0.95 * size)
                    self.assertAlmostEqual(np.abs(values).mean(), size / 2, delta=0.06 * size)
                self.assertLess(abs(np.corrcoef(beside, angles)[0, 1]), 0.15)
            car = fits.call_args[0][1]
            self.assertAlmostEqual(np.linalg.norm(car[-1] - car[0]), 3.8, places=3)
            fits.return_value = False
            self.assertIsNone(drives.get_wide_start(turn, 0))
        for wrong in ([1.0], [0, 10], [2.0, 10.0], [1.0, 45.0]):
            with self.assertRaises(ValueError):
                self.make(wide_starts=wrong)

    def test_wide_start_without_space(self):
        """A place with a kerb or beside the lanes is tried again, and the start is near the line if there is none"""
        near, wide = object(), object()
        drives = SimpleNamespace(wide_starts=None, get_start=lambda turn, place: near, get_wide_start=lambda turn, place: next(tries))
        core = SimpleNamespace(turn_drives=drives, has_level_ground=lambda start: next(level))
        self.assertIs(CarlaCore.get_turn_start(core, "turn", 0), near)
        drives.wide_starts = [1.0, 10.0]
        tries, level = iter([None, wide, wide]), iter([False, True])
        self.assertIs(CarlaCore.get_turn_start(core, "turn", 0), wide)
        self.assertEqual((list(tries), list(level)), ([], []))
        tries, level = iter([wide] * 30), iter([False] * 30)
        self.assertIs(CarlaCore.get_turn_start(core, "turn", 0), near)

    def test_level_ground(self):
        """One corner of the car on a kerb of 0.15 m is enough to refuse the place"""
        for kerb, expected in ((None, True), (0.8, False), (1.5, True)):  # m to the right of the car
            def project(place, distance):
                return SimpleNamespace(location=carla.Location(place.x, place.y, 0.15 if kerb and place.y > kerb else 0.0))
            core = SimpleNamespace(world=SimpleNamespace(ground_projection=project), map=SimpleNamespace(
                get_waypoint=lambda place: SimpleNamespace(transform=carla.Transform(carla.Location(place.x, place.y, 0.0)))))
            self.assertEqual(CarlaCore.has_level_ground(core, carla.Transform(carla.Location(z=0.5))), expected)
        core.world.ground_projection = lambda place, distance: None
        self.assertFalse(CarlaCore.has_level_ground(core, carla.Transform()))

    def test_all_before(self):
        """v44: no drive starts in the turn, and the way to the junction is 10 to 15 m long"""
        _, chosen = self.make(later_share=0.0, meters_before=[10, 15])
        places = np.array([place for _, place in chosen])
        self.assertTrue(-15 <= places.min() < -14.5 and -10.5 < places.max() <= -10)
        with self.assertRaises(ValueError):
            self.make(meters_before=[10, 16])

    def test_start(self):
        turn = plan_turn(make_lane("left", 1, 2, {1: [1]}), "left")
        self.assertAlmostEqual(TurnDrives.get_start(turn, -15, exact=True).location.x, 35, delta=1.1)
        for place in (-15, -5, 0, 12):
            exact = TurnDrives.get_start(turn, place, exact=True)
            for _ in range(20):
                start = TurnDrives.get_start(turn, place)
                self.assertLessEqual(start.location.distance(exact.location), 0.51)
                self.assertLessEqual(abs(start.rotation.yaw - exact.rotation.yaw), 5.01)

    def test_edge(self):
        """v44: as v42, but the new layer starts at the junction, all drives start before it, with longer rounds"""
        edge = copy.deepcopy(EDGE)
        drives = edge["env_config"]["experiment"]["hero"]["random_start"]["turn_drives"]
        line = edge["env_config"]["experiment"]["others"]["turn_line"]
        self.assertEqual((drives["later_share"], drives.pop("meters_before"), line["command_before"]), (0, [10, 15], 0))
        line["command_before"], drives["later_share"] = 5, 0.5
        self.assertEqual(edge["env_config"], LEFT["env_config"])
        self.assertEqual((edge["model"], edge["start_from"]), (LEFT["model"], LEFT["start_from"]))
        self.assertEqual(edge["training"], {**LEFT["training"], "train_batch_size_per_learner": 1600})
        self.assertEqual(edge["env_runners"], {**LEFT["env_runners"], "rollout_fragment_length": 1600})
        area = make_area("left", before=20, command_before=0)
        start, end = area.junction
        for place, name in ((start - 1, 0), (start + 0.1, 1), (end - 0.5, 1), (end + 0.5, 0)):
            self.assertEqual(int(move(area, place).get_command_vector().argmax()), name, place)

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
        right = copy.deepcopy(RIGHT)
        self.assertEqual(right["env_config"]["experiment"]["hero"]["random_start"]["turn_drives"].pop("sides"), ["right"])
        self.assertEqual(starts["turn_drives"]["sides"], ["left"])
        right["env_config"]["experiment"]["hero"]["random_start"]["turn_drives"]["sides"] = ["left"]
        self.assertEqual((right["env_config"], right["training"]), (LINE["env_config"], LINE["training"]))
        line = copy.deepcopy(LINE)
        others = line["env_config"]["experiment"]["others"]
        self.assertTrue(others.pop("line_input"))
        self.assertEqual(others["turn_line"].pop("position_error"), [0, 0])
        self.assertEqual(line["env_config"], LATER["env_config"])
        self.assertEqual((line["model"], line["start_from"]), (LATER["model"], LATER["start_from"]))
        batch = [line["training"][name] for name in ("train_batch_size_per_learner", "minibatch_size")]
        self.assertEqual((batch, line["env_runners"]["rollout_fragment_length"]), ([1600, 128], 1600))
        later = copy.deepcopy(LATER)
        self.assertEqual(later["env_config"]["experiment"]["others"]["turn_line"].pop("command_before"), 0)
        self.assertEqual(later["start_from"], {**LEFT["start_from"], "extra_log_std": 0.0})
        later["env_config"]["experiment"]["others"]["turn_line"]["command_before"] = 5
        self.assertEqual((later["env_config"], later["model"]), (LEFT["env_config"], LEFT["model"]))
        wrong = copy.deepcopy(experiment)
        del wrong["others"]["turn_line"]
        with self.assertRaises(ValueError):
            PPOExperiment(wrong)


class TestLineInput(unittest.TestCase):
    def test_values(self):
        """On the straight road before the turn: to the right of the line and turned to the right are positive"""
        for side, sign in (("left", -1), ("right", 1)):
            area = make_area(side, before=20)
            self.assertTrue(np.allclose(move(area, 3).get_line_vector(), 0, atol=1e-5))
            values = move(area, 3.5, right=1).get_line_vector()
            self.assertTrue(np.allclose(values, [0.5, 0, -0.5, -0.2], atol=1e-5), values)
            start = area.junction[0]
            ahead = move(area, start).get_line_vector()
            self.assertTrue(sign * ahead[2] > 0.1 and sign * ahead[3] > 0.2, ahead)  # the line turns to this side
            self.assertLess(abs(ahead).max(), 1.5)

    def test_angle(self):
        area = move(make_area("left", before=20), 3)
        position, heading = area.car
        yaw = math.atan2(heading[1], heading[0]) + math.radians(10)
        area.car = position, np.array([math.cos(yaw), math.sin(yaw)])
        values = area.get_line_vector()  # turned to the right, so the line ahead is on the left
        self.assertTrue(np.allclose(values, [0, 0.5, -5 * math.sin(math.radians(10)) / 2,
                                             -10 * math.sin(math.radians(10)) / 5], atol=1e-4), values)

    def test_far(self):
        """After the end the line goes straight on, and far away the values stay inside the limits"""
        area = make_area("left")
        self.assertTrue(np.allclose(move(area, area.places[-1] - 1).get_line_vector(), 0, atol=1e-2))
        self.assertLessEqual(abs(move(area, area.places[-1] - 3, right=40).get_line_vector()).max(), 5)

    def test_position_error(self):
        """Changes only what the network gets, not the place that the reward uses"""
        area = move(make_area("left", before=20), 3)
        self.assertEqual(area.error, [0, 0])
        places = []
        for _ in range(200):
            area = move(make_area("left", before=20, position_error=(0.2, 2)), 3)
            self.assertAlmostEqual(area.offset, 0, places=5)
            places.append(area.get_line_vector()[:2])
        self.assertTrue((np.abs(places).max(axis=0) <= [0.1001, 0.1001]).all())
        self.assertTrue((np.abs(places).max(axis=0) > [0.08, 0.08]).all())

    def test_error_moves_all(self):
        """An error of 1 m gives the same values as a car that is 1 m further to the right"""
        area = move(make_area("left", before=20), 3)
        area.error = [1.0, 0.0]
        self.assertTrue(np.allclose(area.get_line_vector(), [0.5, 0, -0.5, -0.2], atol=1e-5))

    def test_network(self):
        """The line changes nothing at first. After a training only the layer for left turns uses it"""
        old, new = TestNewInputs.make(LEFT, 0), TestNewInputs.make(LINE, 1)
        self.assertEqual(new.extra_inputs[-2:], ["next_turn", "line"])
        new.load_with_new_inputs(old)
        cases = [TestSignalLayers.get_obs(command, signal) for command, signal in (
            ([1, 0, 0, 0], [0, 0]), ([0, 1, 0, 0], [0, 0]), ([0, 0, 1, 0], [0, 0]), ([1, 0, 0, 0], [1, 0]), ([1, 0, 0, 0], [0, 1]))]
        obs = {name: torch.cat([case[name] for case in cases]) for name in cases[0]}
        rows = len(obs["command"])
        obs["next_turn"], obs["line"] = torch.eye(4)[torch.arange(rows) % 4], torch.randn(rows, 4)
        with torch.no_grad():
            for name in ("policy_net", "value_net"):
                self.assertTrue(torch.allclose(old.run(getattr(old, name), obs), new.run(getattr(new, name), obs), atol=1e-6))
        optimiser = torch.optim.Adam([w for w in new.parameters() if w.requires_grad], lr=0.01)
        for _ in range(3):
            optimiser.zero_grad()
            new._forward_train({"obs": obs})["action_dist_inputs"].square().sum().backward()
            optimiser.step()
        for number, layer in enumerate(new.policy_net.outputs):
            used = [float(part.weight[:, -4:].detach().abs().sum()) for part in (layer, layer.hidden)]
            self.assertEqual([value > 0 for value in used], [number == 1] * 2, (number, used))

    def test_settings(self):
        space = PPOExperiment(LINE["env_config"]["experiment"]).get_observation_space().spaces
        self.assertEqual(space["line"].shape, (4,))
        wrong = copy.deepcopy(LINE["env_config"]["experiment"])
        wrong["others"]["next_turn_input"] = False
        with self.assertRaises(ValueError):
            PPOExperiment(wrong)


class TestLineTarget(unittest.TestCase):
    def test_values(self):
        for side, sign in (("left", -1), ("right", 1)):
            area = make_area(side, before=20)
            self.assertTrue(np.allclose(move(area, 3).get_line_target(), 0, atol=1e-4))
            self.assertTrue(np.allclose(move(area, 3.5, right=0.5).get_line_target(), [0.5, 0, 0], atol=1e-4))
            self.assertGreater(sign * move(area, area.junction[0] + 1).get_line_target()[2], 0.5)
            position, heading = move(area, 3).car
            yaw = math.atan2(heading[1], heading[0]) + math.radians(5)
            area.car = position, np.array([math.cos(yaw), math.sin(yaw)])
            self.assertTrue(np.allclose(area.get_line_target(), [0, 0.5, 0], atol=1e-3), area.get_line_target())


class TestJunctionNetwork(unittest.TestCase):
    """v47: a second network drives inside the junctions, and learns. The old one drives everywhere else"""
    FOLLOW = [([1, 0, 0, 0], [0, 0]), ([1, 0, 0, 0], [1, 0]), ([1, 0, 0, 0], [0, 1])]
    INSIDE = [([0, 1, 0, 0], [0, 0]), ([0, 0, 1, 0], [0, 0]), ([0, 0, 0, 1], [0, 0])]

    @staticmethod
    def get_obs(cases, count=1):
        cases = [TestSignalLayers.get_obs(*case, count) for case in cases]
        obs = {name: torch.cat([case[name] for case in cases]) for name in cases[0]}
        rows = len(obs["command"])
        torch.manual_seed(9)
        obs["image"] = torch.randint(0, 4096, obs["image"].shape, dtype=torch.int16)
        return {**obs, "next_turn": torch.eye(4)[torch.arange(rows) % 4], "line_target": torch.randn(rows, 3)}

    @staticmethod
    def make():
        """As after a training"""
        old, new = TestNewInputs.make(LATER, 0), TestNewInputs.make(JUNCTIONS, 1)
        with torch.no_grad():
            for weights in [*old.policy_net.outputs.parameters(), *old.value_net.outputs.parameters()]:
                weights += 0.05 * torch.randn_like(weights)
        new.load_with_new_inputs(old)
        return old, new

    def learn(self, model, obs, steps=3, exercise=True):
        optimiser = torch.optim.Adam([weights for weights in model.parameters() if weights.requires_grad], lr=0.01)
        for _ in range(steps):
            optimiser.zero_grad()
            out = model._forward_train({"obs": obs})
            loss = out["action_dist_inputs"].square().sum()
            (loss + out["line_error"].square().sum() if exercise else loss).backward()
            optimiser.step()

    def test_same_outside(self):
        """Exactly the same outside the junctions, also after a training and with new picture layers"""
        old, new = self.make()
        obs = [self.get_obs([case]) for case in self.FOLLOW]
        with torch.no_grad():
            before = [old._forward({"obs": o})["action_dist_inputs"] for o in obs]
        self.learn(new, self.get_obs(self.FOLLOW + self.INSIDE))
        new.junction_net.start_new_features()
        with torch.no_grad():
            for a, o in zip(before, obs):
                self.assertTrue(torch.equal(a, new._forward({"obs": o})["action_dist_inputs"]))
        for name, value in old.policy_net.state_dict().items():
            self.assertTrue(torch.equal(value, new.policy_net.state_dict()[name]), name)

    def test_start(self):
        """Left and right start as their old layers, and straight on as the one that follows the lane"""
        old, new = self.make()
        obs = self.get_obs(self.INSIDE)
        same = {**obs, "command": torch.tensor([[0.0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]])}
        with torch.no_grad():
            a, b = old._forward({"obs": same})["action_dist_inputs"], new._forward({"obs": obs})["action_dist_inputs"]
        self.assertTrue(torch.allclose(a, b, atol=1e-5))
        self.assertGreater(float((b[0] - b[1]).abs().max()), 1e-3)
        again = TestNewInputs.make(JUNCTIONS, 2)  # going on with a trained one does not copy again
        with torch.no_grad():
            new.junction_net.outputs[1].bias += 1
        again.load_with_new_inputs(new)
        for name, value in new.state_dict().items():
            self.assertTrue(torch.equal(value, again.state_dict()[name]), name)

    def test_training_is_driving(self):
        """A mixed batch gives the same outputs in the training as one decision after the other while driving"""
        _, new = self.make()
        obs = self.get_obs([self.INSIDE[0], self.FOLLOW[0], self.INSIDE[2], self.FOLLOW[1], self.INSIDE[1]])
        with torch.no_grad():
            single = torch.cat([new._forward({"obs": {name: value[i:i + 1] for name, value in obs.items()}})
                                ["action_dist_inputs"] for i in range(5)])
            mixed = new._forward({"obs": obs})["action_dist_inputs"]
            train = new._forward_train({"obs": obs})
            given = new._forward_train({"obs": obs, "action_dist_inputs": single})
            values = new.run(new.value_net, obs)
            self.assertTrue(torch.allclose(values, new.run_after_first(new.value_net, obs, train["embeddings"]), atol=1e-5))
        for outputs in (mixed, train["action_dist_inputs"], given["action_dist_inputs"]):
            self.assertTrue(torch.allclose(single, outputs, atol=1e-5))
        self.assertEqual(train["line_rows"].tolist(), [True, False, True, False, True])

    def test_exercise_never_drives(self):
        """Neither the right answer nor the guess changes what the car does. The guess knows the asked lane"""
        _, new = self.make()
        obs = self.get_obs(self.INSIDE)
        with torch.no_grad():
            before = new._forward({"obs": obs})["action_dist_inputs"]
            guess = new._forward_train({"obs": obs})["line_error"]
            self.assertTrue(torch.equal(before, new._forward({"obs": {**obs, "line_target": 9 * obs["line_target"]}})
                                        ["action_dist_inputs"]))
            other = {**obs, "next_turn": obs["next_turn"].flip(1)}
            self.assertFalse(torch.allclose(guess, new._forward_train({"obs": other})["line_error"]))
            for weights in new.junction_net.exercise.parameters():
                weights += 1
            self.assertTrue(torch.equal(before, new._forward({"obs": obs})["action_dist_inputs"]))
        self.assertNotIn("line_target", new.extra_inputs)

    def test_what_learns(self):
        _, new = self.make()
        before = {name: value.clone() for name, value in new.state_dict().items()}
        self.learn(new, self.get_obs(self.FOLLOW + self.INSIDE[:1]), exercise=False)
        changed = {name for name, value in new.state_dict().items() if not torch.equal(value, before[name])}
        self.assertTrue(all(name.startswith(("junction_net.features", "junction_net.outputs.0")) for name in changed))
        self.assertEqual(len([name for name in changed if "features" in name]),
                         len([name for name in before if name.startswith("junction_net.features")]))
        self.learn(new, self.get_obs(self.INSIDE))
        changed = {name.split(".")[2] for name, value in new.state_dict().items()
                   if name.startswith("junction_net.outputs") and not torch.equal(value, before[name])}
        self.assertEqual(changed, {"0", "1", "2"})
        self.learn(new, self.get_obs(self.FOLLOW[:1]), steps=0)  # a batch without a junction works too
        self.assertNotIn("line_error", new._forward_train({"obs": self.get_obs(self.FOLLOW)}))

    def test_exercise_learns(self):
        """Its error falls, and it reaches the picture layers"""
        _, new = self.make()
        obs = self.get_obs(self.INSIDE)
        first = float(new._forward_train({"obs": obs})["line_error"].detach().square().mean())
        new.zero_grad()
        new._forward_train({"obs": obs})["line_error"].square().mean().backward()
        self.assertGreater(float(new.junction_net.features[1].weight.grad.abs().sum()), 0)
        self.assertIsNone(new.junction_net.outputs[0].weight.grad)
        optimiser = torch.optim.Adam(new.junction_net.parameters(), lr=0.001)
        for _ in range(15):
            optimiser.zero_grad()
            error = new._forward_train({"obs": obs})["line_error"].square().mean()
            error.backward()
            optimiser.step()
        self.assertLess(float(error), 0.5 * first)

    def test_rows(self):
        batch = {"obs": {"command": torch.eye(4), "lane_change": torch.zeros(4, 2)}}
        self.assertEqual(get_signal_rows(batch, "junctions").tolist(), [False, True, True, True])
        new = TestNewInputs.make(JUNCTIONS, 0)
        self.assertEqual(CustomPPOLearner.get_rows(new), "junctions")
        before = [layer.bias.clone() for layer in new.junction_net.outputs]
        locked = new.policy_net.outputs[0].bias.clone()
        new.raise_randomness(0.3)
        for a, layer in zip(before, new.junction_net.outputs):
            self.assertTrue(torch.allclose(layer.bias - a, torch.tensor([0, 0, 0.3, 0.3]), atol=1e-6))
        self.assertTrue(torch.equal(locked, new.policy_net.outputs[0].bias))

    def test_new_weights_for_unused(self):
        """Results that are never above 0 get new weights, and the network still drives the same"""
        _, new = self.make()
        net = new.junction_net
        with torch.no_grad():
            last = [layer for layer in net.features if isinstance(layer, torch.nn.Conv2d)][-1]
            last.bias[:200] = -1e6
            obs = self.get_obs(self.INSIDE)
            seen = net.features(new.prepare(obs["image"])).flatten(1).max(0).values > 0
            before = new._forward({"obs": obs})["action_dist_inputs"]
            net.start_new_features(seen)
            self.assertTrue(torch.allclose(before, new._forward({"obs": obs})["action_dist_inputs"], atol=1e-5))
            now = net.features(new.prepare(obs["image"])).flatten(1).max(0).values > 0
        self.assertFalse(seen[:200].any())
        self.assertGreater(int(now[:200].sum()), 50)

    def test_renewed_once(self):
        """In the first update, without a change of the driving. Not again after that or after going on"""
        _, new = self.make()
        obs = self.get_obs(self.INSIDE)
        rows = {**obs, "image": torch.arange(12).reshape(3, 4)}
        with torch.no_grad():
            [layer for layer in new.junction_net.features if isinstance(layer, torch.nn.Conv2d)][-1].bias[:200] = -1e6
            before = new._forward({"obs": obs})["action_dist_inputs"]
            new._forward_train({"obs": obs})  # without the pictures of an update
            self.assertFalse(new.junction_net.is_renewed)
            new.pictures = obs["image"].flatten(0, 1)
            out = new._forward_train({"obs": rows})["action_dist_inputs"]
            self.assertTrue(new.junction_net.is_renewed)
            self.assertTrue(torch.allclose(before, out, atol=1e-5))
            self.assertTrue(torch.allclose(before, new._forward({"obs": obs})["action_dist_inputs"], atol=1e-5))
        again = TestNewInputs.make(JUNCTIONS, 2)
        again.load_with_new_inputs(new)
        again.pictures = new.pictures
        weights = {name: value.clone() for name, value in again.junction_net.state_dict().items()}
        with torch.no_grad():
            again._forward_train({"obs": rows})
        for name, value in again.junction_net.state_dict().items():
            self.assertTrue(torch.equal(value, weights[name]), name)

    def test_settings(self):
        others = copy.deepcopy(JUNCTIONS["env_config"])
        self.assertTrue(others["experiment"]["others"].pop("line_target"))
        drives = others["experiment"]["hero"]["random_start"]["turn_drives"]
        self.assertEqual(drives["sides"], ["left", "right", "straight"])
        drives["sides"] = ["left"]
        self.assertEqual(others, LATER["env_config"])
        self.assertEqual(JUNCTIONS["training"], LINE["training"])
        self.assertEqual(JUNCTION_LAYERS, ("left", "right", "straight"))
        for change in ({"train_only_turns": "left"}, {"signal_layers": False}):
            wrong = copy.deepcopy(JUNCTIONS)
            wrong["model"].update(change)
            with self.assertRaises(ValueError):
                TestNewInputs.make(wrong, 0)
        wrong = copy.deepcopy(JUNCTIONS)
        wrong["env_config"]["experiment"]["others"]["line_target"] = False
        with self.assertRaises(ValueError):
            TestNewInputs.make(wrong, 0)


class TestTurnEyes(unittest.TestCase):
    """The layer for left turns also sees the picture itself"""

    @staticmethod
    def make():
        old, new = TestNewInputs.make(DRIVE_ON, 0), TestNewInputs.make(EYES, 1)
        new.load_with_new_inputs(old)
        return new

    @staticmethod
    def make_table(model, count=8):
        """Pictures of one update and the decisions with them: half of them turn left"""
        generator = np.random.default_rng(3)
        model.pictures = torch.from_numpy(generator.integers(0, 4096, (count, 3, 150, 150), dtype=np.int16))
        rows = (torch.arange(count)[:, None] + torch.arange(-3, 1)).clamp(min=0)
        command = torch.zeros(count, 4)
        command[::2, COMMANDS.index("left")] = 1
        command[1::2, COMMANDS.index("follow")] = 1
        return {"image": rows, "command": command, "light": torch.zeros(count, 5), "speed": torch.rand(count, 1),
                "lane_change": torch.zeros(count, 2), "next_turn": torch.eye(4)[torch.arange(count) % 4]}

    def test_settings(self):
        new = copy.deepcopy(EYES)
        self.assertEqual(new["model"].pop("turn_eyes"), {"blocks": 5, "hidden_size": 128})
        self.assertEqual(new, EDGE)
        for name, value in (("train_only_turns", False), ("class_layers", False)):
            wrong = copy.deepcopy(EYES)
            wrong["model"][name] = value
            with self.assertRaises(ValueError):
                TestNewInputs.make(wrong, 0)

    def test_same_at_first(self):
        """Before and after the shares are measured, the car drives as without the eyes"""
        old, model, plain = TestNewInputs.make(DRIVE_ON, 0), self.make(), TestNewInputs.make(EDGE, 1)
        plain.load_with_new_inputs(old)
        obs = self.make_table(model)
        plain.pictures = model.pictures
        with torch.no_grad():
            expected = plain._forward_train({"obs": obs})["action_dist_inputs"]
            self.assertFalse(model.turn_eyes["left"].is_measured)
            self.assertTrue(torch.equal(model.run_policy(obs), plain.run_policy(obs)))
            self.assertTrue(torch.equal(model._forward_train({"obs": obs})["action_dist_inputs"], expected))
        self.assertTrue(model.turn_eyes["left"].is_measured)

    def test_only_in_turns(self):
        """Only the eyes and the layer for this side learn. Driving and training give the same, and only in the turn"""
        model = self.make()
        learning = {name.split(".")[0] + "." + name.split(".")[1] for name, weights in model.named_parameters()
                    if weights.requires_grad and not name.startswith("value_net")}
        self.assertEqual(learning, {"policy_net.outputs", "turn_eyes.left"})
        obs = self.make_table(model)
        with torch.no_grad():
            before = model._forward_train({"obs": obs})["action_dist_inputs"]
        usual = model.turn_eyes["left"].usual.clone()
        model.turn_eyes["left"].parts[0][2].weight.data.normal_()
        outputs = model._forward_train({"obs": obs})["action_dist_inputs"]
        self.assertTrue(torch.equal(outputs[1::2], before[1::2]))
        self.assertTrue(((outputs[::2] - before[::2]).abs().sum(1) > 0.01).all())
        with torch.no_grad():
            driving = {**obs, "image": model.pictures[obs["image"]]}
            self.assertTrue(torch.allclose(model.run_policy(driving), outputs, atol=1e-4))
            signal = {**driving, "lane_change": torch.eye(2)[torch.zeros(8, dtype=int)]}  # it is more important
            self.assertTrue(torch.equal(model.run_policy(signal), model.run(model.policy_net, signal)))
        outputs.sum().backward()
        self.assertGreater(model.turn_eyes["left"].parts[0][0].weight.grad.abs().sum(), 0)
        self.assertIsNone(model.policy_net.outputs[0].weight.grad)
        model.pictures = model.pictures.flip(0)
        model.measure_eyes()  # only once
        self.assertTrue(torch.equal(model.turn_eyes["left"].usual, usual))
        again = TestNewInputs.make(EYES, 5)  # a training that goes on keeps the eyes
        again.load_with_new_inputs(model)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, again.state_dict()[name]), name)

    def test_by_lane(self):
        """The next turn to the other side leads to the farthest lane, and chooses the second part"""
        self.assertEqual(CALMER, {**BY_LANE, "training": {**BY_LANE["training"], "minibatch_size": 128}})
        new = copy.deepcopy(BY_LANE)
        self.assertTrue(new["model"]["turn_eyes"].pop("by_lane"))
        self.assertEqual(new["start_from"], {**EYES["start_from"], "extra_log_std": 0.0})
        new["start_from"] = EYES["start_from"]
        self.assertEqual(new, EYES)
        model = TestNewInputs.make(BY_LANE, 1)
        model.load_with_new_inputs(TestNewInputs.make(LEFT, 0))
        obs = self.make_table(model)
        obs["command"][:] = torch.eye(4)[COMMANDS.index("left")]
        with torch.no_grad():
            before = model._forward_train({"obs": obs})["action_dist_inputs"]
            for number, part in enumerate(model.turn_eyes["left"].parts):
                part[2].bias += number + 1.0
            change = model._forward_train({"obs": obs})["action_dist_inputs"] - before
        is_far = obs["next_turn"][:, NEXT_TURNS.index("right")] == 1
        self.assertEqual(is_far.sum(), 2)
        self.assertTrue(torch.allclose(change, torch.where(is_far, 2.0, 1.0)[:, None].expand(-1, 4), atol=1e-4))

    def test_right_after_left(self):
        """Right turns learn after the left ones: the trained eyes for left stay, and the ones for right add 0 at first"""
        settings = copy.deepcopy(EYES_RIGHT)
        self.assertEqual(settings["model"].pop("train_only_turns"), "right")
        self.assertEqual(settings["model"]["turn_eyes"].pop("sides"), ["left", "right"])
        drives = settings["env_config"]["experiment"]["hero"]["random_start"]["turn_drives"]
        self.assertEqual(drives.pop("sides"), ["right"])
        drives["sides"] = ["left"]
        settings["model"]["train_only_turns"] = "left"
        settings["start_from"] = CALMER["start_from"]
        self.assertEqual(settings, CALMER)
        left, right = TestNewInputs.make(CALMER, 1), TestNewInputs.make(EYES_RIGHT, 2)
        left.load_with_new_inputs(TestNewInputs.make(LEFT, 0))
        obs = self.make_table(left)
        with torch.no_grad():
            left._forward_train({"obs": obs})
            left.turn_eyes["left"].parts[0][2].weight.normal_()
        right.load_with_new_inputs(left)
        right.pictures = left.pictures
        for name, value in left.state_dict().items():
            self.assertTrue(torch.equal(value, right.state_dict()[name]), name)
        turning = {**obs, "command": torch.eye(4)[torch.full((8,), COMMANDS.index("right"))]}
        with torch.no_grad():
            for inputs in (obs, turning):
                self.assertTrue(torch.equal(right.run_policy(inputs), left.run_policy(inputs)))
            usual = right.turn_eyes["left"].usual.clone()
        outputs = right._forward_train({"obs": turning})["action_dist_inputs"]
        self.assertTrue(right.turn_eyes["right"].is_measured)
        self.assertTrue(torch.equal(right.turn_eyes["left"].usual, usual))
        outputs.sum().backward()
        learning = {".".join(name.split(".")[:3 if name.startswith("policy") else 2]) for name, weights
                    in right.named_parameters() if weights.grad is not None and not name.startswith("value_net")}
        self.assertEqual(learning, {"policy_net.outputs.2", "turn_eyes.right"})
        wrong = copy.deepcopy(EYES_RIGHT)
        wrong["model"]["turn_eyes"]["sides"] = ["left"]
        with self.assertRaises(ValueError):
            TestNewInputs.make(wrong, 0)

    def test_mirror(self):
        """A right turn gives what the left layer gives in the mirrored situation, with the steering to the other side"""
        new = copy.deepcopy(MIRROR)
        self.assertTrue(new["model"].pop("mirror_right"))
        self.assertEqual(sorted(new["model"].pop("mirror_cameras")), [0, 1, 2])
        new["start_from"] = EYES_RIGHT["start_from"]
        self.assertEqual(new, EYES_RIGHT)
        left, model = TestNewInputs.make(CALMER, 1), TestNewInputs.make(MIRROR, 2)
        left.load_with_new_inputs(TestNewInputs.make(LEFT, 0))
        obs = self.make_table(left)
        with torch.no_grad():
            left._forward_train({"obs": obs})
            for weights in [*left.policy_net.outputs[1].parameters(), *left.value_net.outputs[1].parameters(),
                            *left.turn_eyes.parameters()]:
                weights += 0.05 * torch.randn_like(weights)
        model.load_with_new_inputs(left)
        model.pictures = left.pictures
        left.model_config = {**left.model_config, "mirror_cameras": MIRROR["model"]["mirror_cameras"]}
        turning = {**obs, "command": torch.eye(4)[torch.full((8,), COMMANDS.index("right"))]}
        mirrored = left.mirror(turning)
        self.assertTrue((mirrored["command"][:, COMMANDS.index("left")] == 1).all())
        with torch.no_grad():
            expected = left.run_policy(mirrored) * torch.tensor([1.0, -1.0, 1.0, 1.0])
            self.assertGreater(expected[:, 1].std(), 0.001)
            self.assertTrue(torch.allclose(model.run_policy(turning), expected, atol=1e-4))
            self.assertTrue(torch.allclose(model.compute_values({"obs": turning}),
                                           left.run(left.value_net, mirrored).squeeze(-1), atol=1e-4))
            self.assertTrue(torch.equal(model.run_policy(obs), left.run_policy(obs)))  # all other drives are the same
        result = model._forward_train({"obs": turning})
        self.assertTrue(torch.allclose(result["action_dist_inputs"], expected, atol=1e-4))
        targets = {"obs": turning, "value_targets": torch.zeros(8)}
        self.assertTrue(torch.allclose(model.compute_values(targets, result["embeddings"]), model.compute_values(targets),
                                       atol=1e-4))
        again = TestNewInputs.make(MIRROR, 3)  # going on does not copy again
        with torch.no_grad():
            model.policy_net.outputs[2].bias += 1
        again.load_with_new_inputs(model)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, again.state_dict()[name]), name)

    def test_right_steering(self):
        """Right turns start with more steering, also in the training, and nothing else changes. Going on keeps it"""
        new = copy.deepcopy(TIGHTER)
        factor = new["model"].pop("right_steering")
        self.assertEqual(new, MIRROR)
        left, once, more = (TestNewInputs.make(settings, 1) for settings in (CALMER, MIRROR, TIGHTER))
        left.load_with_new_inputs(TestNewInputs.make(LEFT, 0))
        obs = self.make_table(left)
        with torch.no_grad():
            left._forward_train({"obs": obs})
        for model in (once, more):
            model.load_with_new_inputs(left)
            model.pictures = left.pictures
        turning = {**obs, "command": torch.eye(4)[torch.full((8,), COMMANDS.index("right"))]}
        with torch.no_grad():
            expected = once.run_policy(turning) * torch.tensor([1.0, factor, 1.0, 1.0])
            self.assertTrue(torch.allclose(more.run_policy(turning), expected, atol=1e-5))
            self.assertTrue(torch.equal(more.run_policy(obs), once.run_policy(obs)))
        again = TestNewInputs.make(TIGHTER, 3)
        again.load_with_new_inputs(more)
        for name, value in more.state_dict().items():
            self.assertTrue(torch.equal(value, again.state_dict()[name]), name)
        self.assertTrue(torch.allclose(more._forward_train({"obs": turning})["action_dist_inputs"], expected, atol=1e-4))
        for settings, value in ((CALMER, 2.0), (TIGHTER, 0.0)):
            wrong = copy.deepcopy(settings)
            wrong["model"]["right_steering"] = value
            with self.assertRaises(ValueError):
                TestNewInputs.make(wrong, 0)

    def test_from_end(self):
        """Only the starts are different, and the network of the training before goes on as it is"""
        new = copy.deepcopy(FROM_END)
        drives = new["env_config"]["experiment"]["hero"]["random_start"]["turn_drives"]
        self.assertEqual(drives["later_share"], 0.5)
        drives["later_share"] = 0.0
        self.assertEqual(new, TIGHTER)

    def test_right_push(self):
        """The steering of right turns starts with a constant push, of its own for each lane. Nothing else changes"""
        new = copy.deepcopy(PUSH)
        push = new["model"].pop("right_push")
        new["model"]["right_steering"] = FROM_END["model"]["right_steering"]
        self.assertEqual(new, FROM_END)
        plain = copy.deepcopy(PUSH)
        del plain["model"]["right_push"]
        left, without, model = (TestNewInputs.make(settings, 1) for settings in (CALMER, plain, PUSH))
        left.load_with_new_inputs(TestNewInputs.make(LEFT, 0))
        obs = self.make_table(left)
        with torch.no_grad():
            left._forward_train({"obs": obs})
        for one in (without, model):
            one.load_with_new_inputs(left)
            one.pictures = left.pictures
        turning = {**obs, "command": torch.eye(4)[torch.full((8,), COMMANDS.index("right"))]}
        expected = torch.zeros(8, 4)
        expected[:, 1] = torch.where(obs["next_turn"][:, NEXT_TURNS.index("left")] > 0, push[1], push[0])
        with torch.no_grad():
            change = model.run_policy(turning) - without.run_policy(turning)
            self.assertTrue(torch.allclose(change, expected, atol=1e-5))
            self.assertTrue(torch.equal(model.run_policy(obs), without.run_policy(obs)))
        for settings in (CALMER, PUSH):
            wrong = copy.deepcopy(settings)
            wrong["model"]["right_push"] = [0.1]
            with self.assertRaises(ValueError):
                TestNewInputs.make(wrong, 0)

    def test_without_eyes(self):
        """The same as with the eyes, and only the layer for left turns learns"""
        self.assertIsNone(NO_EYES["model"]["turn_eyes"])
        new = copy.deepcopy(NO_EYES)
        new["model"]["turn_eyes"] = CALMER["model"]["turn_eyes"]
        self.assertEqual(new, CALMER)
        model = TestNewInputs.make(NO_EYES, 1)
        self.assertIsNone(model.turn_eyes)
        obs = self.make_table(model)
        model._forward_train({"obs": obs})["action_dist_inputs"].sum().backward()
        learning = {".".join(name.split(".")[:3]) for name, weights in model.named_parameters()
                    if weights.grad is not None and name.startswith("policy")}
        self.assertEqual(learning, {"policy_net.outputs.1"})

    def test_push_without_eyes(self):
        """The layer for right turns gets its push once, larger for the nearest lane. The other layers stay"""
        self.assertIsNone(RIGHT_PUSH["model"]["turn_eyes"])
        nearest, farthest = RIGHT_PUSH["model"]["right_push"]
        old, model = TestNewInputs.make(NO_EYES, 1), TestNewInputs.make(RIGHT_PUSH, 2)
        model.load_with_new_inputs(old)
        obs = self.make_table(old)
        model.pictures = old.pictures
        turning = {**obs, "command": torch.eye(4)[torch.full((8,), COMMANDS.index("right"))]}
        expected = torch.zeros(8, 4)
        expected[:, 1] = torch.where(obs["next_turn"][:, NEXT_TURNS.index("left")] > 0, farthest, nearest)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model.run_policy(turning) - old.run_policy(turning), expected, atol=1e-5))
            self.assertTrue(torch.equal(model.run_policy(obs), old.run_policy(obs)))
        again = TestNewInputs.make(RIGHT_PUSH, 3)
        again.load_with_new_inputs(model)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, again.state_dict()[name]), name)
        model._forward_train({"obs": turning})["action_dist_inputs"].sum().backward()
        learning = {".".join(name.split(".")[:3]) for name, weights in model.named_parameters()
                    if weights.grad is not None and name.startswith("policy")}
        self.assertEqual(learning, {"policy_net.outputs.2"})

    def test_shares(self):
        """Each number is the share of one class in one part of the newest picture"""
        eyes = self.make().turn_eyes["left"]
        layers = torch.zeros(1, 24, 150, 150)
        layers[0, 3, :30, 30:60] = 1  # the second part of the first row
        shares = eyes.get_shares(layers).reshape(24, 5, 5)
        self.assertAlmostEqual(float(shares[3, 0, 1]), 1, places=5)
        self.assertAlmostEqual(float(shares.sum()), 1, places=5)


class TestWholeNetwork(unittest.TestCase):
    """v59: the one network learns with all its layers, and its silent channels start again"""
    CASES = TestJunctionNetwork.FOLLOW + TestJunctionNetwork.INSIDE

    def make(self, silence=True):
        """Some channels of the trained network are silent, as after a long training"""
        old, new = TestNewInputs.make(RIGHT_PUSH, 1), TestNewInputs.make(WHOLE, 2)
        with torch.no_grad():
            for network in (old.policy_net, old.value_net):
                layers = [layer for layer in network.features if isinstance(layer, torch.nn.Conv2d)]
                for layer, count in ((layers[0], 13), (layers[-1], 300)) if silence else ():
                    layer.bias[:count] = -1e4
        new.load_with_new_inputs(old)
        obs = TestJunctionNetwork.get_obs(self.CASES)
        new.pictures = obs["image"].flatten(0, 1)
        rows = torch.arange(len(new.pictures)).view(obs["image"].shape[:2])
        return old, new, {**obs, "image": rows}

    def test_same_driving(self):
        """The network starts exactly as the old one, also after its silent channels have started again"""
        old, new, obs = self.make()
        pictures = {**obs, "image": new.pictures[obs["image"]]}
        with torch.no_grad():
            expected = old._forward({"obs": pictures})["action_dist_inputs"]
            values = old.run(old.value_net, pictures)
            self.assertTrue(torch.equal(new._forward({"obs": pictures})["action_dist_inputs"], expected))
            self.assertFalse(new.is_renewed)
            train = new._forward_train({"obs": obs})
            self.assertTrue(new.is_renewed)
            self.assertTrue(torch.allclose(train["action_dist_inputs"], expected, atol=1e-4))
            self.assertTrue(torch.allclose(new._forward({"obs": pictures})["action_dist_inputs"], expected, atol=1e-4))
            self.assertTrue(torch.allclose(new.run(new.value_net, pictures), values, atol=1e-4))
        for network in (new.policy_net, new.value_net):
            active = new.get_activity(network)
            self.assertGreater(int((active[0] > 0).sum()), 8)
            self.assertGreater(int((active[-1] > 0).sum()), 250)

    def test_push(self):
        """From a network that has only learned left turns, the layer for right turns gets its push, and no other one"""
        old, new = TestNewInputs.make(NO_EYES, 1), TestNewInputs.make(WHOLE, 2)
        new.load_with_new_inputs(old)
        obs = TestJunctionNetwork.get_obs(self.CASES)
        with torch.no_grad():
            pushed = new._forward({"obs": obs})["action_dist_inputs"] - old._forward({"obs": obs})["action_dist_inputs"]
        right = [case[0][COMMANDS.index("right")] for case in self.CASES].index(1)
        nearest, farthest = WHOLE["model"]["right_push"]
        expected = torch.zeros_like(pushed)
        expected[right, 1] = farthest if obs["next_turn"][right, NEXT_TURNS.index("left")] else nearest
        self.assertTrue(torch.allclose(pushed, expected, atol=1e-5))

    def test_wheel(self):
        """With the steering wheel as a new input, the network drives the same until it learns, and then uses it"""
        old, new = TestNewInputs.make(WHOLE, 1), TestNewInputs.make(WHEEL, 2)
        self.assertEqual(new.extra_inputs, old.extra_inputs + ["wheel"])
        new.load_with_new_inputs(old)
        obs = TestJunctionNetwork.get_obs(self.CASES)
        with torch.no_grad():
            before = old._forward({"obs": obs})["action_dist_inputs"]
            obs["wheel"] = torch.linspace(-1, 1, len(self.CASES))[:, None]
            self.assertTrue(torch.allclose(new._forward({"obs": obs})["action_dist_inputs"], before, atol=1e-5))
        new._forward_train({"obs": obs})["action_dist_inputs"].square().sum().backward()
        for layer in new.policy_net.outputs[:3]:
            self.assertGreater(float(layer.weight.grad[:, -1].abs().sum()), 0)

    def make_with_line(self):
        settings = copy.deepcopy(WHOLE)
        settings["model"]["whole_network"]["value_sees_line"] = True
        old, new = TestNewInputs.make(WHOLE, 1), TestNewInputs.make(settings, 2)
        new.load_with_new_inputs(old)
        return settings, old, new, TestJunctionNetwork.get_obs(self.CASES)

    def test_value_sees_line(self):
        """The value network gets the true place on the line. At first nothing changes, and the driving never uses it"""
        settings, old, new, obs = self.make_with_line()
        batch = {"obs": obs, "value_targets": torch.zeros(len(self.CASES))}
        with torch.no_grad():
            self.assertTrue(torch.allclose(new.compute_values(dict(batch)), old.compute_values(dict(batch)), atol=1e-5))
            drives = new._forward({"obs": obs})["action_dist_inputs"]
            self.assertTrue(torch.allclose(drives, old._forward({"obs": obs})["action_dist_inputs"], atol=1e-5))
        optimiser = torch.optim.Adam(new.value_net.parameters(), lr=1e-3)
        for _ in range(3):
            optimiser.zero_grad()
            (new.compute_values(dict(batch)) - 1).square().sum().backward()
            optimiser.step()
        moved = {**obs, "line_target": obs["line_target"] + 0.5}
        with torch.no_grad():
            values = [new.compute_values({**batch, "obs": o}) for o in (obs, moved)]
            self.assertTrue(((values[0] - values[1]).abs() > 1e-6).all())
            in_parts = new.compute_values({"obs": moved})  # as before an update
            out = new._forward_train({"obs": moved})
            in_training = new.compute_values({**batch, "obs": moved}, embeddings=out["embeddings"])
            for other in (in_parts, in_training):
                self.assertTrue(torch.allclose(other, values[1], atol=1e-4))
            for result in (out, new._forward({"obs": moved})):
                self.assertTrue(torch.allclose(result["action_dist_inputs"], drives, atol=1e-4))
        for network, place in ((old, obs), (new, moved)):  # a network that only drives has no value network
            driver = copy.deepcopy(network)
            del driver.value_net
            with torch.no_grad():
                self.assertTrue(torch.allclose(driver._forward({"obs": place})["action_dist_inputs"], drives, atol=1e-4))
        again = TestNewInputs.make(settings, 5)
        again.load_with_new_inputs(new)  # a training that goes on keeps what it has learned
        for name, value in new.state_dict().items():
            self.assertTrue(torch.equal(value, again.state_dict()[name]), name)

    def test_turn_randomness(self):
        """Only the steering in turns becomes more random, and the car steers the same"""
        _, old, new, obs = self.make_with_line()
        new.raise_turn_randomness([0.6, 0.95])
        with torch.no_grad():
            added = new._forward({"obs": obs})["action_dist_inputs"] - old._forward({"obs": obs})["action_dist_inputs"]
        expected = torch.zeros_like(added)
        for row, case in enumerate(self.CASES):
            if not obs["lane_change"][row].any():
                expected[row, 3] = {"left": 0.6, "right": 0.95}.get(COMMANDS[obs["command"][row].argmax()], 0.0)
        self.assertEqual(int((expected > 0).sum()), 2)
        self.assertTrue(torch.allclose(added, expected, atol=1e-5))

    def test_renews_once(self):
        """A training that goes on does not start them again"""
        _, new, obs = self.make()
        with torch.no_grad():
            new._forward_train({"obs": obs})
        again = TestNewInputs.make(WHOLE, 5)
        again.load_with_new_inputs(new)
        self.assertTrue(again.is_renewed)
        again.pictures = new.pictures
        with torch.no_grad():
            again._forward_train({"obs": obs})
        for name, value in new.state_dict().items():
            self.assertTrue(torch.equal(value, again.state_dict()[name]), name)

    def test_all_layers_learn(self):
        """The picture layers, all five last layers and the new channels"""
        _, new, obs = self.make()
        optimiser = torch.optim.Adam(new.parameters(), lr=1e-3)
        with torch.no_grad():
            new._forward_train({"obs": obs})
        before = {name: value.clone() for name, value in new.state_dict().items()}
        for _ in range(3):
            optimiser.zero_grad()
            out = new._forward_train({"obs": obs})
            (out["action_dist_inputs"].square().sum() + out["line_error"].square().sum()).backward()
            optimiser.step()
        for name, _ in new.policy_net.named_parameters():
            self.assertFalse(torch.equal(before["policy_net." + name], new.state_dict()["policy_net." + name]), name)
        first = new.policy_net.features[1].weight
        moved = (first - before["policy_net.features.1.weight"]).abs().amax((1, 2, 3))
        self.assertGreater(int((moved[:13] > 0).sum()), 8)

    def test_exercise(self):
        """Only for the decisions inside a junction. It teaches the picture layers, and the driving never reads its guess"""
        _, new, obs = self.make(silence=False)
        out = new._forward_train({"obs": obs})
        self.assertEqual(out["line_rows"].tolist(), [False] * 3 + [True] * 3)
        out["line_error"].square().sum().backward()
        self.assertGreater(float(new.policy_net.features[1].weight.grad.abs().max()), 0)
        self.assertTrue(all(weights.grad is None for weights in new.policy_net.outputs.parameters()))
        with torch.no_grad():
            for weights in new.line_exercise.parameters():
                weights += 1
            self.assertTrue(torch.equal(new._forward_train({"obs": obs})["action_dist_inputs"], out["action_dist_inputs"]))
            outside = new._forward_train({"obs": {name: value[:3] for name, value in obs.items()}})
        self.assertNotIn("line_error", outside)

    def test_learning_rates(self):
        """Each weight belongs to one optimiser: the picture layers that drive to the slow one"""
        model, groups = TestNewInputs.make(WHOLE, 3), {}
        model.unwrapped = lambda: model
        learner = SimpleNamespace(
            module={"car": model}, get_parameters=lambda module: list(module.parameters()),
            register_optimizer=lambda **given: groups.update({given["optimizer_name"]: given}))
        CustomPPOLearner.configure_optimizers_for_module(learner, "car", SimpleNamespace(lr=0.0003))
        self.assertEqual({name: group["lr_or_lr_schedule"] for name, group in groups.items()},
                         {"images": 0.0001, "others": 0.0003})
        images = {id(weights) for weights in model.policy_net.features.parameters()}
        self.assertEqual({id(weights) for weights in groups["images"]["params"]}, images)
        self.assertEqual(sorted(id(weights) for group in groups.values() for weights in group["params"]),
                         sorted(id(weights) for weights in model.parameters()))

    def test_drive_mix(self):
        """The shares are the ones of the driving time, also if the kinds have drives of a different length"""
        shares = WHOLE["env_config"]["experiment"]["hero"]["random_start"]["drive_mix"]
        core = SimpleNamespace(kind=None, kind_ticks={})
        for _ in range(600):
            kind = CarlaCore.choose_kind(core, shares)
            core.kind_ticks[kind] += {"follow": 400, "change": 300, "junction": 180}[kind]
        total = sum(core.kind_ticks.values())
        for kind, share in shares.items():
            self.assertAlmostEqual(core.kind_ticks[kind] / total, share, delta=0.02)
        for wrong in ({"follow": 1.0, "park": 1.0}, {"follow": 0.0, "junction": 1.0}):
            with self.assertRaises(ValueError):
                CarlaCore.choose_kind(core, wrong)

    def test_wrong_settings(self):
        for change in ({"train_only_turns": "left"}, {"signal_layers": False}, {"class_layers": False}):
            settings = copy.deepcopy(WHOLE)
            settings["model"].update(change)
            with self.assertRaises(ValueError):
                TestNewInputs.make(settings, 1)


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

    def test_one_side(self):
        """v42 and v46: only one layer learns. The second training keeps what the first one has learned"""
        old = TestNewInputs.make(DRIVE_ON, 0)
        left, right = TestNewInputs.make(LEFT, 1), TestNewInputs.make(RIGHT, 2)
        left.load_with_new_inputs(old)
        for model, number in ((left, 1), (right, 2)):
            learning = {name.split(".")[1] for name, w in model.policy_net.named_parameters() if w.requires_grad}
            self.assertEqual(learning, {str(number)})
        self.assertTrue(torch.equal(left.policy_net.outputs[2].bias, old.policy_net.outputs[4].bias))
        with torch.no_grad():
            left.policy_net.outputs[1].bias += 1
        right.load_with_new_inputs(left)
        for name, value in left.state_dict().items():
            new = right.state_dict()[name]
            if new.shape != value.shape:  # the line is a new input at the end, and changes nothing yet
                self.assertEqual(float(new[:, value.shape[1]:].abs().sum()), 0)
                new = new[:, :value.shape[1]]
            self.assertTrue(torch.equal(value, new), name)
        batch = {"obs": {"command": torch.eye(4), "lane_change": torch.zeros(4, 2)}}
        self.assertEqual([get_signal_rows(batch, side).tolist().index(True) for side in ("left", "right")], [1, 2])
        self.assertEqual([get_signal_rows(batch, side).sum() for side in ("left", "right")], [1, 1])
        self.assertEqual([CustomPPOLearner.get_rows(model) for model in (left, right, old)], ["left", "right", False])

    def test_rows(self):
        batch = {"obs": {"command": torch.eye(4), "lane_change": torch.zeros(4, 2)},
                 "advantages": torch.tensor([9.0, 1, 3, 9])}
        self.assertEqual(get_signal_rows(batch, "turns").tolist(), [False, True, True, False])
        SignalAdvantages("turns")(rl_module=None, batch={"default_policy": batch}, episodes=[])
        self.assertTrue(torch.allclose(batch["advantages"], torch.tensor([0.0, -1, 1, 0])))


if __name__ == "__main__":
    unittest.main()
