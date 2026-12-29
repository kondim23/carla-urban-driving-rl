#!/usr/bin/env python

"""Start points between two junctions, on roads with more than one lane in the direction of the car"""

import math
import random

import carla

LONGEST = 400  # points of 1 m. More than a car drives in one episode
NEAR = (3, 10)  # m after the junction, where most drives start
BEFORE_END = 25  # m that are always left
HEIGHT = 0.5  # m above the road
SHARP_BEND = 20.0  # degrees within 10 m
BEFORE_BEND = (15, 45)  # m before the sharpest place of a road
EDGE_DISTANCE = (1.0, 1.7)  # m from the centre of the lane. The line is at 1.75 m on most roads
EDGE_ANGLE = (-5, 20)  # degrees towards the centre
EDGE_SPEED = (5, 20)  # km/h


class LaneStarts:
    def __init__(self, map_, shortest=40, near_share=0.7, wide_share=None):
        self.wide_share = wide_share  # of the starts on roads with three or more lanes. None: each lane equally often
        self.near_share = near_share  # of the starts shortly after a junction. The others are anywhere on the road
        self.lanes = {True: [], False: []}  # without and with another lane to the left: the points of each lane
        self.sharp_bends = {True: [], False: []}  # of the roads with a sharp bend: the points where a drive can start
        found = set()
        for before, first in map_.get_topology():
            key = (first.road_id, first.section_id, first.lane_id)
            if (not before.is_junction or first.is_junction or first.lane_type != carla.LaneType.Driving
                    or key in found):
                continue
            found.add(key)
            has_left, has_right = (self.is_same_direction(first, lane)
                                   for lane in (first.get_left_lane(), first.get_right_lane()))
            points = self.get_points(first)
            if (has_left or has_right) and len(points) >= shortest:
                self.lanes[not has_left].append(points)
                before_bend = self.get_points_before_bend(points)
                if before_bend:
                    self.sharp_bends[not has_left].append(before_bend)

    @staticmethod
    def get_points_before_bend(points):
        """The points shortly before the sharpest place of a lane. None of them if there is no sharp bend"""
        yaws = [point.transform.rotation.yaw for point in points]
        turns = [abs(math.remainder(after - before, 360)) for before, after in zip(yaws, yaws[10:])]
        if not turns or max(turns) < SHARP_BEND:
            return []
        place = turns.index(max(turns))
        return points[max(NEAR[0], place - BEFORE_BEND[1]):max(0, place - BEFORE_BEND[0] + 1)]

    @classmethod
    def is_wide(cls, lane):
        """Whether the road has at least three lanes in the direction of this one"""
        count = 1
        for side in ("get_left_lane", "get_right_lane"):
            other = getattr(lane, side)()
            while cls.is_same_direction(lane, other):
                count += 1
                other = getattr(other, side)()
        return count > 2

    @staticmethod
    def is_same_direction(lane, other):
        return (other is not None and other.lane_type == carla.LaneType.Driving
                and other.lane_id * lane.lane_id > 0)

    @staticmethod
    def get_points(first, longest=LONGEST):
        """Points of 1 m until the next junction"""
        points = [first]
        while len(points) < longest:
            following = [point for point in points[-1].next(1.0) if not point.is_junction]
            if not following:
                break
            points.append(following[0])
        return points

    def choose(self, no_left_lane):
        """A start point in this kind of lane, or None"""
        lanes = self.lanes[no_left_lane]
        if not lanes:
            return None
        if self.wide_share is not None:
            wide = random.random() < self.wide_share
            lanes = [points for points in lanes if self.is_wide(points[0]) == wide] or lanes
        points = random.choice(lanes)  # not more often on long roads, where the drives already take longer
        last = NEAR[1] if random.random() < self.near_share else len(points) - BEFORE_END
        return self.get_start(points[random.randint(NEAR[0], last)])

    def choose_before_bend(self, no_left_lane):
        """A start point shortly before a sharp bend in this kind of lane, or None"""
        lanes = self.sharp_bends[no_left_lane]
        return self.get_start(random.choice(random.choice(lanes))) if lanes else None

    def choose_at_edge(self, map_, side):
        """A start point with another lane on this side, or None"""
        for _ in range(100):
            start = self.choose(random.random() < 0.5)
            if start is not None:
                lane = map_.get_waypoint(start.location)
                other = lane.get_left_lane() if side == "left" else lane.get_right_lane()
                if self.is_same_direction(lane, other):
                    return start
        return None

    @staticmethod
    def move_to_edge(start, side, distance=None, angle=None):
        """Like a car that has just come over the line on this side: near it, and turned a little to the centre"""
        distance = random.uniform(*EDGE_DISTANCE) if distance is None else distance
        angle = random.uniform(*EDGE_ANGLE) if angle is None else angle
        sign = 1 if side == "right" else -1
        right = start.get_right_vector()
        return carla.Transform(
            start.location + carla.Location(sign * right.x * distance, sign * right.y * distance, 0.2),
            carla.Rotation(start.rotation.pitch, start.rotation.yaw - sign * angle, start.rotation.roll))

    @staticmethod
    def get_start(point):
        location = point.transform.location
        return carla.Transform(
            carla.Location(location.x, location.y, location.z + HEIGHT), point.transform.rotation)
