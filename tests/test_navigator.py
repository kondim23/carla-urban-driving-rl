#!/usr/bin/env python

"""Checks how the lanes of a turn are chosen. No simulator needed.

Use:  python -m unittest tests.test_navigator
"""
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import carla
import numpy as np

from ppo_implementation.ppo_navigator import (choose_numbers, get_even_points, get_lanes, get_line,
                                              get_needed_length,
                                              get_next_turns, get_smallest_radius, explain, go_to_junction,
                                              plan_straight, plan_turn)

RADIUS = 10


class FakeLane:
    """
    A road towards +x with a junction at x=50, where 'ways' lead to a new road: {lane before: [lanes after]}, all
    numbered from the side of the turn. The new road has the next junction after 'length' meters.
    """
    lane_type = carla.LaneType.Driving
    lane_width = 3.5

    def __init__(self, town, part, number, s, target=None):
        self.town, self.part, self.number, self.s, self.target = town, part, number, s, target
        self.is_junction = part in ("way", "straight", "end")
        self.road_id = {"before": 1, "after": 2}.get(part, 3)
        self.lane_id = -number
        sign = 1 if town["side"] == "right" else -1
        angle = {"before": 0.0, "way": min(s / RADIUS, math.pi / 2), "after": math.pi / 2}.get(part, 0.0)
        beside = 3.5 * (number - 1)
        x, y = (s, -sign * beside) if part in ("before", "straight") else (
            50 + RADIUS * math.sin(angle), sign * RADIUS * (1 - math.cos(angle)))
        if part in ("after", "end"):
            x, y = 50 + RADIUS + beside, sign * (RADIUS + s)
        self.transform = carla.Transform(carla.Location(x=x, y=y), carla.Rotation(yaw=sign * math.degrees(angle)))

    def make(self, part, number, s, target=None):
        return FakeLane(self.town, part, number, s, target)

    def next(self, distance):
        s, town = self.s + distance, self.town
        if self.part == "before" and s > 50:
            return ([self.make("way", self.number, 1, target) for target in town["ways"].get(self.number, [])]
                    + [self.make("straight", self.number, s)])
        if self.part == "way" and s > RADIUS * math.pi / 2:
            return [self.make("after", self.target, 0)]
        if self.part == "after" and s > town["length"]:
            return [self.make("end", self.number, s)]
        return [] if self.part in ("straight", "end") and s > 200 else [self.make(self.part, self.number, s, self.target)]

    def previous(self, distance):
        return [self.make(self.part, self.number, self.s - distance)] if self.s >= distance else []

    def get_beside(self, step):
        number = self.number + step
        total = self.town["before"] if self.part == "before" else self.town["after"]
        return self.make(self.part, number, self.s) if 1 <= number <= total else None

    def get_left_lane(self):
        return self.get_beside(-1 if self.town["side"] == "left" else 1)

    def get_right_lane(self):
        return self.get_beside(1 if self.town["side"] == "left" else -1)


class StraightLane(FakeLane):
    """Straight on, the road goes on after a junction of 20 m"""
    def next(self, distance):
        s = self.s + distance
        if self.part == "before" and s > 50 and self.number in self.town["ways"]:
            return [StraightLane(self.town, "straight", self.number, s)]
        if self.part == "straight" and s > 70:
            return [StraightLane(self.town, "on", self.number, s)]
        if self.part == "on" and s > 70 + self.town["length"]:
            return [StraightLane(self.town, "end", self.number, s)]
        return [StraightLane(self.town, self.part, self.number, s)]

    def get_beside(self, step):
        number = self.number + step
        return StraightLane(self.town, self.part, number, self.s) if 1 <= number <= self.town["before"] else None


def make_lane(side, before, after, ways, number=1, length=30):
    return FakeLane(dict(side=side, before=before, after=after, ways=ways, length=length), "before", number, 20)


class TestNumbers(unittest.TestCase):
    def test_next_turn(self):
        # turning lanes, lanes after, own lane, next turn: lane before and after. The next junction is near
        cases = [(1, 2, 1, "right", (1, 2)), (1, 2, 1, "left", (1, 1)), (1, 2, 1, None, (1, 1)),
                 (2, 3, 1, "right", (2, 3)), (2, 3, 2, "right", (2, 3)), (2, 3, 2, "left", (1, 1)),
                 (2, 3, 2, None, (2, 2)), (2, 3, 2, "straight", (2, 2)), (2, 2, 1, "right", (2, 2)),
                 (2, 1, 2, None, (1, 1)), (2, 1, 2, "right", (1, 1)), (3, 2, 3, "right", (2, 2))]
        for turning, after, own, following, expected in cases:
            with self.subTest(turning=turning, after=after, own=own, following=following):
                self.assertEqual(choose_numbers(turning, after, own, following, "left", 15), expected)
                mirrored = {"left": "right", "right": "left"}.get(following, following)
                self.assertEqual(choose_numbers(turning, after, own, mirrored, "right", 15), expected)

    def test_far(self):
        """The next turn only counts if its junction is near, so that its direction always tells the lane"""
        self.assertEqual([get_needed_length(n) for n in (0, 1, 2)], [0, 40, 60])
        for length, lane in ((15, 2), (80, 2), (81, 1)):
            self.assertEqual(choose_numbers(1, 2, 1, "right", "left", length), (1, lane))
            same = 1 if length <= 80 else 2
            self.assertEqual(choose_numbers(2, 2, 2, "left", "left", length), (same, same))


class TestTurns(unittest.TestCase):
    def test_lanes(self):
        for side in ("left", "right"):
            lane = make_lane(side, 3, 2, {1: [1]}, number=2)
            self.assertEqual([other.number for other in get_lanes(lane, side)], [1, 2, 3])
            self.assertEqual(go_to_junction(lane)[1], 30)

    def test_free_choice(self):
        """Two turning lanes and three after it: only the second one can choose"""
        for side, other in (("left", "right"), ("right", "left")):
            lane = make_lane(side, 3, 3, {1: [1], 2: [2, 3]}, number=1)
            turn = plan_turn(lane, side, other)
            self.assertEqual((turn.number_before, turn.number_after, turn.wanted), (2, 3, 3))
            self.assertEqual((turn.changes_before, turn.changes_after), (1 if side == "left" else -1, 0))
            self.assertTrue(turn.is_enough)
            turn = plan_turn(lane, side, side)
            self.assertEqual((turn.number_before, turn.number_after, turn.changes_before), (1, 1, 0))

    def test_missing_way(self):
        """The map only has the way to the nearest lane: a lane change after the junction, if there is enough road"""
        turn = plan_turn(make_lane("left", 2, 2, {1: [1]}, length=30), "left", "right")
        self.assertEqual((turn.number_after, turn.wanted, turn.changes_after, turn.is_enough), (1, 2, 0, False))
        turn = plan_turn(make_lane("left", 2, 2, {1: [1]}, length=90), "left", "right")
        self.assertEqual((turn.number_after, turn.wanted, turn.is_enough), (1, 1, True))
        turn = plan_turn(make_lane("left", 1, 3, {1: [2]}, length=50), "left")  # against the rule: lane 1 to lane 2
        self.assertEqual((turn.number_after, turn.wanted, turn.changes_after, turn.is_enough), (2, 1, -1, True))

    def test_wrong_lane(self):
        """From a lane that can't turn, the car first has to change to one that can"""
        turn = plan_turn(make_lane("right", 3, 2, {1: [1]}, number=3), "right")
        self.assertEqual((turn.number_before, turn.changes_before), (1, 2))
        self.assertIsNone(plan_turn(make_lane("right", 3, 2, {1: [1]}), "left"))

    def test_too_few_lanes(self):
        turn = plan_turn(make_lane("right", 2, 1, {1: [1], 2: [1]}, number=2), "right")
        self.assertEqual((turn.number_before, turn.number_after, turn.changes_before), (1, 1, 1))

    def test_line(self):
        for side, sign in (("left", -1), ("right", 1)):
            line = get_line(plan_turn(make_lane(side, 2, 2, {1: [1]}), side))
            steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
            self.assertTrue((steps > 0.2).all() and (steps < 1.5).all(), steps)
            self.assertAlmostEqual(line[0][0], 40, places=3)
            self.assertAlmostEqual(line[-1][1], sign * 25, places=3)


class Plane:
    """Lanes everywhere, or nowhere beyond the given y"""
    def __init__(self, junction, limit=1000):
        self.junction, self.limit = junction, limit

    def get_waypoint(self, location, lane_type=None):
        place = carla.Location(x=location.x, y=max(-self.limit, location.y))
        return SimpleNamespace(transform=carla.Transform(place), lane_width=3.5, is_junction=True, get_junction=lambda: self.junction)


class TestOwnWay(unittest.TestCase):
    def plan(self, limit=1000, **options):
        junction = SimpleNamespace(id=5)
        with mock.patch.object(FakeLane, "get_junction", lambda lane: junction, create=True):
            return plan_turn(make_lane("left", 1, 2, {1: [1]}, **options), "left", "right", map_=Plane(junction, limit))

    def test_way(self):
        turn = self.plan()
        self.assertEqual((turn.number_after, turn.wanted, turn.changes_after, turn.is_enough), (2, 2, 0, True))
        line = get_line(turn)
        steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
        self.assertTrue((steps > 0.2).all() and (steps < 1.7).all(), steps)
        self.assertAlmostEqual(line[-1][0], 50 + RADIUS + 3.5, places=3)  # the second lane
        yaw = [point.transform.rotation.yaw for point in turn.way]
        self.assertTrue(-15 < yaw[0] <= 0 and -91 < yaw[-1] < -75)
        self.assertGreaterEqual(get_smallest_radius(get_even_points(line, 0.5)), 0.95 * RADIUS)
        self.assertTrue(all(point.is_junction for point in turn.way) and not turn.after.is_junction)

    def test_only_if_needed(self):
        self.assertEqual(self.plan(length=90).number_after, 1)  # far away
        self.assertEqual(self.plan(limit=2).number_after, 1)  # the curve leaves the lanes


class TestNextTurn(unittest.TestCase):
    def test_sentences(self):
        short, long = ({"length": length} for length in (30, 300))
        lane = make_lane("left", 1, 2, {1: [1, 2]}, **short)
        self.assertEqual(explain(plan_turn(lane, "left", "right")),
                         "I turn left into lane 2 from the left, because I turn right in 30 m.")
        self.assertEqual(explain(plan_turn(lane, "left", "left")),
                         "I turn left into lane 1 from the left, because I turn left in 30 m.")
        far = plan_turn(make_lane("left", 1, 2, {1: [1, 2]}, **long), "left", "right")
        self.assertEqual((far.next_turn, get_next_turns(far)), ("far", ["far"]))
        self.assertIn("because the next junction is far away.", explain(far))
        missing = plan_turn(make_lane("left", 1, 2, {1: [1]}, **short), "left", "right")
        self.assertIn("I need lane 2 from the left, because I turn right in 30 m, but the road is too short", explain(missing))

    def test_straight(self):
        """The car keeps its lane, whatever comes next. The number of the lane counts from the left"""
        for number in (1, 2, 3):
            town = dict(side="left", before=3, after=3, ways={1: [], 2: [], 3: []}, length=30)
            for next_turn in ("left", "right", "straight"):
                turn = plan_straight(StraightLane(town, "before", number, 20), next_turn)
                self.assertEqual((turn.side, turn.number_before, turn.number_after, turn.wanted), ("straight",) + (number,) * 3)
                self.assertEqual((turn.changes_before, turn.changes_after, turn.next_turn), (0, 0, next_turn))
                self.assertEqual((len(turn.way), turn.num_after), (20, 3))
                self.assertTrue(all(point.is_junction for point in turn.way) and not turn.after.is_junction)
                self.assertEqual(explain(turn), "I drive straight on and keep my lane.")
        far = plan_straight(StraightLane({**town, "length": 300}, "before", 1, 20), "left")
        self.assertEqual(far.next_turn, "far")
        self.assertIsNone(plan_straight(make_lane("left", 2, 2, {1: [1]})))  # no way straight on that ends

    def test_next_turns(self):
        turn = plan_turn(make_lane("left", 1, 2, {1: [1]}, length=30), "left")
        self.assertEqual(turn.next_turn, "far")  # not known
        with mock.patch("ppo_implementation.ppo_navigator.get_ways", lambda lane: [
                [SimpleNamespace(transform=carla.Transform(carla.Location(), carla.Rotation(
                    yaw=lane.transform.rotation.yaw + angle)))] for angle in (0, 90)]):
            self.assertEqual(get_next_turns(turn), ["right", "straight"])


if __name__ == "__main__":
    unittest.main()
