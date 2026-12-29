#!/usr/bin/env python

"""
The part of the road where the car may drive: every lane with its direction, and every way through each
junction. It does not depend on the route.

It starts at the lane of the start point and grows with the car, along the lanes and to the lanes next to them.
Because it only grows in the direction of the lanes, oncoming lanes are never part of it.
"""

import math

import numpy as np

import carla

from ppo_implementation.ppo_route import flat, get_command

LENGTH_AHEAD = 30.0  # m around the car where the area is known
LONGEST_WAY = 40  # points of about 1 m in front of the car, so that no way leads around a block
LENGTH_KEPT = 45.0  # m around the car. Points further away are forgotten
EDGE = 2.5  # m, more than the distance between two points
HALF_POINT = 1.05  # m, half the length of the road that belongs to one point
JUNCTION_TOLERANCE = 1.5  # m. The lanes inside a junction do not cover its whole surface
JUNCTION_LANES = 1.5  # lane widths from a way through the junction, for the space between two ways
LONGEST_JUNCTION = 200  # points of about 1 m
DRIVABLE = carla.LaneType.Driving | carla.LaneType.Parking


class GreenArea:
    def __init__(self, map_, location):
        self.map = map_
        self.points = {}  # by lane and metre: position, direction, half width, is in a junction, number on its way
        self.waypoints = {}
        self.ends = []  # points where the area can still grow: key and waypoint
        self.arrays = None
        self.number = 0  # of the point next to the car
        self.last = None
        self.outside = 0.0  # m
        self.progress = 0.0  # m along the lanes since the last update
        self.direction = None  # of the lane, or of the way through the junction that fits the heading best
        self.side, self.width = 0.0, 1.0  # m from the lane centre, and width of the lane. Here every place is the same
        self.in_other_lane = False
        self.at_end = False
        start = map_.get_waypoint(location, lane_type=carla.LaneType.Driving)
        self.add(start, 0)
        while start.is_junction and start.previous(1.0):  # from the road before it, to know every way
            start = start.previous(1.0)[0]
        self.add(start, 0, self.get_key(start))
        self.grow(flat(location))

    @staticmethod
    def get_key(waypoint):
        return waypoint.road_id, waypoint.section_id, waypoint.lane_id, math.floor(waypoint.s)

    def add(self, waypoint, number, parent=None):
        """Adds a point and the lanes next to it with the same direction"""
        found = [waypoint]
        if not waypoint.is_junction:
            for side in ("get_left_lane", "get_right_lane"):
                lane = getattr(waypoint, side)()
                while (lane is not None and lane.lane_type == carla.LaneType.Driving
                       and lane.lane_id * waypoint.lane_id > 0):
                    found.append(lane)
                    lane = getattr(lane, side)()
        for lane in found:
            key = self.get_key(lane)
            if key in self.points and key != parent:
                continue
            forward = flat(lane.transform.get_forward_vector())
            forward = forward / np.linalg.norm(forward)
            self.points[key] = (*flat(lane.transform.location), *forward, lane.lane_width / 2, lane.is_junction, number)
            self.waypoints[key] = lane
            self.ends.append((key, lane, number))
            self.arrays = None

    def grow(self, position):
        waiting, self.ends = self.ends, []
        while waiting:
            key, waypoint, number = waiting.pop()
            distance = np.linalg.norm(flat(waypoint.transform.location) - position)
            if distance > LENGTH_AHEAD or number > self.number + LONGEST_WAY:
                self.ends.append((key, waypoint, number))
                continue
            kept, self.ends = self.ends, []
            for following in waypoint.next(1.0):
                self.add(following, number + 1, key)
            waiting += self.ends
            self.ends = kept

    def forget(self, position):
        """Removes the points far away. The area can grow again from the last ones that stay"""
        distances = {key: math.hypot(point[0] - position[0], point[1] - position[1])
                     for key, point in self.points.items()}
        if max(distances.values()) < LENGTH_KEPT:
            return
        self.points = {key: point for key, point in self.points.items() if distances[key] < LENGTH_KEPT}
        self.waypoints = {key: self.waypoints[key] for key in self.points}
        ends = {end[0]: end for end in self.ends if end[0] in self.points}
        for key, point in self.points.items():
            if distances[key] > LENGTH_KEPT - EDGE and key not in ends:
                ends[key] = (key, self.waypoints[key], point[-1])
        self.ends = list(ends.values())

    def update(self, location, heading):
        """Call it once per step. 'heading' has the length 1"""
        position = flat(location)
        self.grow(position)
        if self.arrays is None:
            self.forget(position)
            self.arrays = np.array(list(self.points.values()), dtype=float)
        places, directions = self.arrays[:, :2], self.arrays[:, 2:4]
        half_width, is_junction, numbers = self.arrays[:, 4], self.arrays[:, 5] > 0, self.arrays[:, 6]

        offset = position - places
        distance = np.linalg.norm(offset, axis=1)
        along = np.abs((offset * directions).sum(1))
        side = np.abs(directions[:, 0] * offset[:, 1] - directions[:, 1] * offset[:, 0])
        beside = np.hypot(np.maximum(0, along - HALF_POINT), np.maximum(0, side - half_width))
        self.outside = float(beside.min())
        if is_junction.any() and self.outside > 0:
            self.outside = min(self.outside, self.get_outside_junction(
                location, position, (distance - 2 * JUNCTION_LANES * half_width)[is_junction].min()))

        fitting = np.flatnonzero((along <= HALF_POINT) & (side <= half_width + JUNCTION_TOLERANCE * is_junction))
        if len(fitting) == 0:
            fitting = np.array([distance.argmin()])
        best = fitting[(directions[fitting] @ heading).argmax()]
        self.direction = directions[best]
        self.number = int(numbers[distance.argmin()])
        self.progress = 0.0 if self.last is None else float((position - self.last) @ self.direction)
        self.last = position

    def get_outside_junction(self, location, position, too_far):
        """Inside a junction, the space between the ways also belongs to the area"""
        waypoint = self.map.get_waypoint(location, lane_type=DRIVABLE)
        if waypoint is None or not waypoint.is_junction:
            return math.inf
        distance = float(np.linalg.norm(position - flat(waypoint.transform.location)))
        return max(0.0, distance - waypoint.lane_width / 2 - JUNCTION_TOLERANCE, too_far)


class OneLaneArea(GreenArea):
    """
    Only one lane of the green area: the one of the start point, until the next junction. Inside a junction every
    way is right, and after it the lane where the car comes out is the next one.

    With 'same_lane', a car that drives straight on has to come out in the lane that its lane leads to. After a turn
    every lane is still right. 'at_end' tells that the car has reached a junction where its lane only goes to the
    left or to the right.

    With 'between_junctions', its lane never changes, and 'at_end' tells that it has reached the next junction.
    """

    def __init__(self, map_, location, same_lane=False, between_junctions=False):
        super().__init__(map_, location)
        self.same_lane = same_lane
        self.between_junctions = between_junctions
        self.next_lanes = []  # first points of the lanes after this junction
        self.road_before = None  # the road that led to this junction
        self.yaw_before = 0.0  # degrees
        start = map_.get_waypoint(location, lane_type=carla.LaneType.Driving)
        self.lane = None if start.is_junction else start  # the point of the lane next to the car

    def update(self, location, heading):
        super().update(location, heading)
        self.side, self.width, self.in_other_lane = 0.0, 1.0, False
        position = flat(location)
        nearest = self.map.get_waypoint(location, lane_type=carla.LaneType.Driving)
        if self.between_junctions and self.lane is not None:
            self.at_end = self.at_end or self.is_lane_over(position)
        elif nearest is None or nearest.is_junction:
            if self.same_lane and self.lane is not None:
                self.road_before = self.lane.road_id
                self.yaw_before = self.lane.transform.rotation.yaw
                self.next_lanes = self.get_lanes_straight_on(self.lane)
                self.at_end = not self.next_lanes
            self.lane = None
            return
        if self.lane is None and self.next_lanes:
            if (nearest.road_id == self.road_before != self.next_lanes[0].road_id
                    or self.get_distance(nearest, position) > nearest.lane_width / 2 + HALF_POINT):
                return  # still at the start of the junction, or between its ways
            if self.has_turned(nearest, heading):
                self.lane = nearest
            else:
                self.lane = min(self.next_lanes, key=lambda lane: self.get_distance(lane, position))
            self.next_lanes = []
        if self.lane is None or not self.follow_lane(position):
            self.lane = self.get_nearest_lane(position)
            if self.lane is None:
                return
        self.outside_area = self.outside
        self.measure(position)

    def measure(self, position):
        """Where the car is in its lane, or next to it"""
        self.side = self.get_side(self.lane, position)
        self.width = self.lane.lane_width
        self.beside = max(0.0, self.side - self.width / 2)
        self.in_other_lane = self.beside > 0 and self.outside_area == 0
        self.outside = max(self.outside_area, self.beside)

    @staticmethod
    def get_side(lane, position):
        """Meters from the centre of the lane"""
        forward = flat(lane.transform.get_forward_vector())
        offset = position - flat(lane.transform.location)
        return abs(float(forward[0] * offset[1] - forward[1] * offset[0])) / float(np.linalg.norm(forward))

    def get_lean_back(self, look_ahead, max_angle):
        """
        The best angle (radians) to the direction of the road, to the right if positive: towards the point 'look_ahead'
        meters further on the centre of the lane. At most 'max_angle' degrees. None inside a junction
        """
        if self.lane is None:
            return None
        forward = flat(self.lane.transform.get_forward_vector())
        offset = self.last - flat(self.lane.transform.location)
        is_right = forward[0] * offset[1] - forward[1] * offset[0] > 0
        angle = min(math.atan2(self.side, look_ahead), math.radians(max_angle))
        return -angle if is_right else angle

    def get_curvature(self, length):
        """How much the lane bends (radians per meter) in the next 'length' meters, positive to the right"""
        following = [lane for lane in self.lane.next(length) if not lane.is_junction]
        if not following:
            return 0.0
        turn = math.radians(following[0].transform.rotation.yaw - self.lane.transform.rotation.yaw)
        return math.remainder(turn, 2 * math.pi) / length

    @staticmethod
    def get_distance(waypoint, position):
        return float(np.linalg.norm(flat(waypoint.transform.location) - position))

    def is_lane_over(self, position):
        """Whether the car is next to the last point of its lane before a junction, or has passed it"""
        return self.follow_lane(position) and all(lane.is_junction for lane in self.lane.next(1.0))

    def has_turned(self, lane, heading):
        """Whether both the car and the lane next to it have gone to the same side since the road before the junction"""
        turn = get_command(self.yaw_before, math.degrees(math.atan2(heading[1], heading[0])))
        return turn != "straight" and turn == get_command(self.yaw_before, lane.transform.rotation.yaw)

    @staticmethod
    def get_lanes_straight_on(lane):
        """The first points after the junction in front of this lane, without the ways to the left or to the right"""
        found, points = [], [lane]
        for _ in range(LONGEST_JUNCTION):
            following = {}
            for point in points:
                for option in point.next(1.0):
                    if point.is_junction and not option.is_junction:
                        if get_command(lane.transform.rotation.yaw, option.transform.rotation.yaw) == "straight":
                            found.append(option)
                    else:
                        following[GreenArea.get_key(option)] = option
            points = list(following.values())
            if not points:
                break
        return found

    def get_nearest_lane(self, position):
        """The nearest lane with the direction of the car"""
        lanes = [lane for lane in self.waypoints.values() if not lane.is_junction]
        return min(lanes, key=lambda lane: self.get_distance(lane, position), default=None)

    def follow_lane(self, position):
        """Moves along the lane with the car. False when the lane has ended without a junction"""
        while True:
            following = self.lane.next(1.0)
            if not following:
                return self.get_distance(self.lane, position) < EDGE + self.lane.lane_width
            options = [lane for lane in following if not lane.is_junction]
            if not options:
                return True
            ahead = min(options, key=lambda lane: self.get_distance(lane, position))
            if self.get_distance(ahead, position) >= self.get_distance(self.lane, position):
                return True
            self.lane = ahead
