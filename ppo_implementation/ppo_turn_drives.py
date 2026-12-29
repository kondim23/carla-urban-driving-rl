#!/usr/bin/env python

"""
The turns of a map as starts for the training, left and right in turns. A drive starts on the road before the junction, or
already in the turn. The turns at some junctions are only for the test, so that it shows places that are new to the car.
"""

import random

import carla
import numpy as np

from ppo_implementation.ppo_lane_starts import LaneStarts
from ppo_implementation.ppo_navigator import OTHER_SIDE, get_line_points, get_next_turns, go_to_junction, plan_turn

BEFORE = 15  # m before the junction
LAST_PLACE = 0.8  # share of the way through the junction, for the starts in the turn
MAX_SIDE = 0.5  # m beside the line
MAX_ANGLE = 5.0  # degrees
SPEED = 10.0, 18.0  # km/h


class TurnDrives:
    def __init__(self, map_, test_junctions=(), later_share=0.5, command_before=5):
        """
        'test_junctions': their turns are not for the training. 'later_share': of the drives that start between
        'command_before' meters before the junction and LAST_PLACE
        """
        self.later_share = later_share
        self.command_before = command_before
        self.turns = {"left": [], "right": []}
        self.test_turns = {"left": [], "right": []}
        self.last_side = random.choice(list(self.turns))
        for lane in self.get_last_points(map_):
            for side in self.turns:
                turn = plan_turn(lane, side)
                if turn is None or turn.changes_before or self.get_length_before(turn) < BEFORE:
                    continue
                is_test = turn.way[0].get_junction().id in test_junctions
                (self.test_turns if is_test else self.turns)[side].append(turn)

    @staticmethod
    def get_last_points(map_):
        """The last point of each lane before a junction, always in the same order"""
        points = {}
        for lane, _ in map_.get_topology():
            if not lane.is_junction and lane.lane_type == carla.LaneType.Driving:
                last, _ = go_to_junction(lane)
                if last is not None:
                    points[last.road_id, last.lane_id] = last
        return [points[key] for key in sorted(points)]

    @staticmethod
    def get_length_before(turn):
        return len(get_line_points(turn, BEFORE, 0)) - len(turn.way) - 2

    def choose(self):
        """A turn of the training and the meters from the junction to its start, negative before it. None without turns"""
        self.last_side = OTHER_SIDE[self.last_side]
        if not self.turns[self.last_side]:
            return None
        turn = self.add_next_turn(random.choice(self.turns[self.last_side]))
        if random.random() < self.later_share:
            return turn, random.uniform(-self.command_before, LAST_PLACE * len(turn.way))
        return turn, -BEFORE

    @staticmethod
    def add_next_turn(turn, next_turn=None):
        """The same turn, planned with one of the directions that the map allows at the junction after it"""
        return plan_turn(turn.before, turn.side, next_turn or random.choice(get_next_turns(turn)))

    @staticmethod
    def get_start(turn, place, exact=False):
        """The start point at this place of the line, a little beside it and turned. 'exact': on the line"""
        points = get_line_points(turn, BEFORE, 0)
        first = [point.is_junction for point in points].index(True)
        start = LaneStarts.get_start(points[int(np.clip(round(first + place), 0, len(points) - 1))])
        if exact:
            return start
        right, side = start.get_right_vector(), random.uniform(-MAX_SIDE, MAX_SIDE)
        return carla.Transform(
            start.location + carla.Location(right.x * side, right.y * side, 0.0),
            carla.Rotation(start.rotation.pitch, start.rotation.yaw + random.uniform(-MAX_ANGLE, MAX_ANGLE),
                           start.rotation.roll))
