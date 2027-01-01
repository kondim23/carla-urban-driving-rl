#!/usr/bin/env python

"""
The turns of a map as starts for the training, left, right and optionally straight on, one after the other. A drive starts on the road before the junction, or
already in the turn. The turns at some junctions are only for the test, so that it shows places that are new to the car.

With 'own_ways', half of the drives lead to the nearest lane of the new road and half to the farthest one, on a curve of
the navigator. The next turn tells which one, see ppo_navigator.py. The same turn is driven to both lanes.
"""

import math
import random

import carla
import numpy as np

from ppo_implementation.ppo_lane_starts import LaneStarts
from ppo_implementation.ppo_navigator import (OTHER_SIDE, get_line_points, get_next_turns, get_road, go_to_junction, plan_straight,
                                              plan_turn, stays_on_lanes)

BEFORE = 15  # m before the junction
FIRST_PLACE = 0.5  # share of the way through the junction, see 'backward_rounds'
LAST_PLACE = 0.8  # share of the way through the junction, for the starts in the turn
MAX_SIDE = 0.5  # m beside the line
MAX_ANGLE = 5.0  # degrees
SPEED = 10.0, 18.0  # km/h
CAR_LENGTH = 3.8  # m, for the space of a wide start


class TurnDrives:
    def __init__(self, map_, test_junctions=(), later_share=0.5, command_before=5, own_ways=False,
                 blocked_ways=(), sides=("left", "right"), backward_rounds=None, meters_before=(BEFORE, BEFORE),
                 only_lane=None, nearest_shares=None, wide_starts=None):
        """
        'test_junctions': their turns are not for the training. 'later_share': of the drives that start between
        'command_before' meters before the junction and LAST_PLACE. 'blocked_ways': [road, lane] before the junction, where
        the own way touches something that the map does not know, for example a kerb.
        'sides': of the drives, in turns. A side can be in this list more than once. Also "straight", where the car keeps
        its lane. 'backward_rounds': two rounds of the training. Until the first one, all drives start
        between FIRST_PLACE and LAST_PLACE of the way through the junction. From there on the earliest start moves back
        evenly, until it is 15 m before the junction in the second round. After it, 'later_share' counts
        'meters_before': the shortest and the longest way to the junction, for the drives that start before it. At most BEFORE
        'nearest_shares': for example {"left": 0.67}, with 'own_ways': the share of the drives to this side that lead to
        the nearest lane. Without it, every second one
        'only_lane': "nearest" or "farthest", with 'own_ways': all drives lead to this lane where the turn has both
        'wide_starts': the largest distance to the line (m) and angle to it (degrees) at the start, for example [1.0, 10.0].
        The whole car is on the lanes of the junction or of the own roads. Without it, MAX_SIDE and MAX_ANGLE
        """
        self.later_share = later_share
        self.meters_before = meters_before
        if not 0 < meters_before[0] <= meters_before[1] <= BEFORE:
            raise ValueError("Wrong 'meters_before': {}".format(meters_before))
        if only_lane not in (None, "nearest", "farthest") or only_lane and not own_ways:
            raise ValueError("Wrong 'only_lane': {}".format(only_lane))
        self.only_lane = only_lane
        self.nearest_shares = nearest_shares or {}
        if self.nearest_shares and not own_ways or not all(
                side in OTHER_SIDE and 0 <= share <= 1 for side, share in self.nearest_shares.items()):
            raise ValueError("Wrong 'nearest_shares': {}".format(nearest_shares))
        if wide_starts is not None and not (len(wide_starts) == 2 and 0 < wide_starts[0] <= 1.5 and 0 < wide_starts[1] <= 20):
            raise ValueError("Wrong 'wide_starts': {}".format(wide_starts))
        self.wide_starts = wide_starts
        self.lane_map = map_
        self.command_before = command_before
        names = ["left", "right"] + ["straight"] * ("straight" in sides)
        self.turns = {side: [] for side in names}
        self.test_turns = {side: [] for side in names}
        self.map = map_ if own_ways else None
        self.farther = {}  # with 'own_ways': the same turn to the farthest lane, by the lane before the junction and side
        self.sides = list(sides)
        self.place = random.randrange(len(self.sides))  # of the last drive, in 'sides'
        self.backward_rounds = backward_rounds
        self.to_farther = {side: random.random() < 0.5 for side in self.turns}  # the last drive to this side
        for lane in self.get_last_points(map_):
            for side in self.turns:
                turn = plan_straight(lane) if side == "straight" else plan_turn(lane, side)
                if turn is None or turn.changes_before or self.get_length_before(turn) < BEFORE:
                    continue
                is_test = turn.way[0].get_junction().id in test_junctions
                (self.test_turns if is_test else self.turns)[side].append(turn)
                if own_ways and side in OTHER_SIDE and turn.num_after > 1 and [lane.road_id, lane.lane_id] not in [list(way) for way in blocked_ways]:
                    farther = plan_turn(lane, side, OTHER_SIDE[side], map_=map_, is_near=True)
                    if farther.number_after == farther.wanted:
                        self.farther[self.get_key(turn)] = farther

    @staticmethod
    def get_key(turn):
        return turn.before.road_id, turn.before.lane_id, turn.side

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

    def get_earliest(self, length, rounds):
        """The earliest start after these rounds of the training, in meters from the junction. None after the last step"""
        if self.backward_rounds is None or rounds >= self.backward_rounds[1]:
            return None
        first, last = self.backward_rounds
        share = max(0.0, (rounds - first) / (last - first))
        return (1 - share) * FIRST_PLACE * length - share * BEFORE

    def choose(self, rounds=0):
        """
        A turn of the training and the meters from the junction to its start, negative before it. None without turns.
        'rounds': of the training until now
        """
        self.place = (self.place + 1) % len(self.sides)
        self.last_side = self.sides[self.place]
        if not self.turns[self.last_side]:
            return None
        turns = self.turns[self.last_side]
        self.to_farther[self.last_side] = not self.to_farther[self.last_side]
        if self.last_side in self.nearest_shares:
            self.to_farther[self.last_side] = random.random() >= self.nearest_shares[self.last_side]
        if self.only_lane:
            self.to_farther[self.last_side] = self.only_lane == "farthest"
        if self.map is not None and self.to_farther[self.last_side]:
            turns = [self.farther[self.get_key(turn)] for turn in turns if self.get_key(turn) in self.farther] or turns
        turn = random.choice(turns)
        if turn.next_turn == "far":  # not planned with a next turn yet
            turn = self.add_next_turn(turn)
        earliest = self.get_earliest(len(turn.way), rounds)
        if earliest is not None:
            return turn, random.uniform(earliest, LAST_PLACE * len(turn.way))
        if random.random() < self.later_share:
            return turn, random.uniform(-self.command_before, LAST_PLACE * len(turn.way))
        return turn, -random.uniform(*self.meters_before)

    def add_next_turn(self, turn, next_turn=None, choose=random.choice):
        """
        The same turn, planned with one of the directions that the map allows at the junction after it. With 'own_ways'
        only the ones that lead to the nearest lane
        """
        names = get_next_turns(turn)
        if turn.side == "straight":  # any of them, the lane is always the same
            return turn._replace(next_turn=next_turn or choose(names))
        if self.map is not None:
            names = [name for name in names if name != OTHER_SIDE[turn.side]] or ["straight"]
        next_turn = next_turn or choose(names)
        return plan_turn(turn.before, turn.side, next_turn, is_near=next_turn != "far")

    def get_wide_start(self, turn, place):
        """A start up to 'wide_starts' beside the line and turned, each value equally often. None if the car does not fit there"""
        exact = TurnDrives.get_start(turn, place, exact=True)
        side, angle = (random.uniform(-size, size) for size in self.wide_starts)
        right = exact.get_right_vector()
        start = carla.Transform(
            exact.location + carla.Location(right.x * side, right.y * side, 0.0),
            carla.Rotation(exact.rotation.pitch, exact.rotation.yaw + angle, exact.rotation.roll))
        yaw = math.radians(start.rotation.yaw)
        car = np.array([start.location.x, start.location.y]) + np.linspace(
            -CAR_LENGTH / 2, CAR_LENGTH / 2, 5)[:, None] * [math.cos(yaw), math.sin(yaw)]
        roads = {get_road(point) for point in get_line_points(turn, BEFORE + 3, 1) if not point.is_junction}
        fits = stays_on_lanes(self.lane_map, car, start.location.z, turn.way[0].get_junction().id, roads)
        return start if fits else None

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
