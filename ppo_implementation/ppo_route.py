#!/usr/bin/env python

"""A random route for one episode: which lane to follow and where to turn"""

import math
import random

import numpy as np

import carla

COMMANDS = ("follow", "left", "right", "straight")
LENGTH_AHEAD = 60  # m of route that are always planned in front of the car
COMMAND_DISTANCE = 20  # m before a junction where the network gets the direction
TURN_ANGLE = 30  # degrees
NEAR = 30  # m of route before and after the car
TURN_DISTANCE = 10  # m after a junction where the car has to be back in the lane of the route


def flat(vector):
    return np.array([vector.x, vector.y])


def project(path, points):
    """
    Position of points [n, 2] relative to a path [m, 2]: the distance along the path and the
    sideways distance to it. Both ends of the path are extended.
    """
    start, step = path[:-1], np.diff(path, axis=0)
    length = np.linalg.norm(step, axis=1)
    direction = step / length[:, None]
    before = np.concatenate([[0.0], np.cumsum(length)[:-1]])

    offset = points[:, None, :] - start[None, :, :]
    along = np.einsum("nmk,mk->nm", offset, direction)
    low, high = np.zeros(len(length)), length.copy()
    low[0], high[-1] = -np.inf, np.inf
    clipped = np.clip(along, low, high)
    distance = np.linalg.norm(offset - clipped[:, :, None] * direction[None, :, :], axis=2)
    nearest = distance.argmin(axis=1)
    rows = np.arange(len(points))
    nearest_direction, nearest_offset = direction[nearest], offset[rows, nearest]
    side = nearest_direction[:, 0] * nearest_offset[:, 1] - nearest_direction[:, 1] * nearest_offset[:, 0]
    return before[nearest] + clipped[rows, nearest], np.copysign(distance[rows, nearest], side)


def get_command(yaw_before, yaw_after):
    """Direction of a junction, from the heading before and after it (degrees, right is positive)"""
    turn = (yaw_after - yaw_before + 180) % 360 - 180
    if abs(turn) < TURN_ANGLE:
        return "straight"
    return "right" if turn > 0 else "left"


class Route:
    """
    Points of about 1 m, planned while the car drives. The direction at each junction is random, or with
    'prefer_straight' straight on where the road allows it.
    """

    def __init__(self, map_, location, prefer_straight=False):
        self.prefer_straight = prefer_straight
        self.last = map_.get_waypoint(location, lane_type=carla.LaneType.Driving)
        self.points = [flat(self.last.transform.location)]
        self.directions = [self.unit(self.last)]
        self.widths = [self.last.lane_width]
        self.commands = ["follow"]
        self.junctions = [self.last.is_junction]
        self.roads = [self.last.road_id]
        self.turns = []  # planned junctions: index of the first and the last point, and the direction
        self.current_turn = None  # the junction that the car has entered and not finished yet
        self.last_turn_end = -1  # last point of the junction before it
        self.is_complete = False  # True when the road ends
        self.index = 0  # last point that the car passed
        self.rest = 0.0  # m from that point
        self.progress = 0.0  # m since the last update
        self.side = 0.0  # m from the centre of the lane
        self.extend()
        self.update(location)
        self.progress = 0.0

    @staticmethod
    def unit(waypoint):
        direction = flat(waypoint.transform.get_forward_vector())
        return direction / np.linalg.norm(direction)

    def add(self, waypoint, command="follow"):
        point = flat(waypoint.transform.location)
        if np.linalg.norm(point - self.points[-1]) > 0.05:
            self.points.append(point)
            self.directions.append(self.unit(waypoint))
            self.widths.append(waypoint.lane_width)
            self.commands.append(command)
            self.junctions.append(waypoint.is_junction)
            self.roads.append(waypoint.road_id)
        self.last = waypoint

    def extend(self):
        while not self.is_complete and len(self.points) - self.index < LENGTH_AHEAD:
            options = self.last.next(1.0)
            if not options:
                self.is_complete = True
                break
            following = random.choice(options)
            if not following.is_junction or self.last.is_junction:
                self.add(following)
                continue

            if self.prefer_straight:
                straight = [option for option in options
                            if option.is_junction and self.plan_junction(option)[1] == "straight"]
                following = random.choice(straight) if straight else following
            junction, command, self.is_complete = self.plan_junction(following)

            for i in range(max(0, len(self.commands) - COMMAND_DISTANCE), len(self.commands)):
                if self.commands[i] == "follow":
                    self.commands[i] = command
            first = len(self.points)
            for waypoint in junction[:-1]:
                self.add(waypoint, command)
            self.turns.append((first, len(self.points) - 1, command))
            self.add(junction[-1])

    def plan_junction(self, first):
        """
        The points of a whole junction and the first one after it, because its direction is only known at
        its end. Also returns the direction, and whether the road ends there
        """
        junction, is_end = [first], False
        while junction[-1].is_junction and len(junction) < 200:
            options = junction[-1].next(1.0)
            if not options:
                is_end = True
                break
            junction.append(options[0])
        command = get_command(self.last.transform.rotation.yaw, junction[-1].transform.rotation.yaw)
        return junction, command, is_end

    def update(self, location):
        """Moves along the route with the car. Only looks near the last position"""
        first = max(0, self.index - 3)
        path = np.array(self.points[first:self.index + 12])
        if len(path) < 2:
            self.progress = 0.0
            return
        along, side = project(path, flat(location)[None])
        lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        self.progress = float(along[0] - lengths[self.index - first] - self.rest)
        self.side = float(side[0])

        nearest = int(np.clip(np.searchsorted(lengths, along[0], side="right") - 1, 0, len(path) - 1))
        self.index = first + nearest
        self.rest = float(along[0] - lengths[nearest])
        self.extend()

    def get_direction(self):
        return self.directions[self.index]

    def get_width(self):
        return self.widths[self.index]

    def is_in_junction(self):
        return self.junctions[self.index]

    def get_near_roads(self):
        """Roads of the route around the car. A road can have several parts without a junction in between"""
        return set(self.roads[max(0, self.index - NEAR):self.index + NEAR])

    def get_next_turn(self):
        """
        The next planned junction, or the one where the car is: its first point, which is different for
        each junction, its direction and the meters until it. None if there is none in the planned part
        """
        for first, last, command in self.turns:
            if self.index <= last:
                return first, command, max(0, first - self.index)  # the points are 1 m apart
        return None

    def finish_turn(self):
        """
        Call it once per step, after 'update'. Returns the direction of a junction, once, when the car is
        back in the lane of the route at most TURN_DISTANCE after it. Otherwise None
        """
        done = None
        if self.current_turn is not None:
            _, last, command = self.current_turn
            if self.index > last and abs(self.side) <= self.get_width() / 2:
                done = command
            if done or self.index > last + TURN_DISTANCE:
                self.current_turn, self.last_turn_end = None, last
        if self.current_turn is None:
            for turn in self.turns:
                if turn[0] <= self.index <= turn[1] and turn[1] > self.last_turn_end:
                    self.current_turn = turn
        return done

    def get_command_vector(self):
        """The current direction as numbers: one value for each of COMMANDS"""
        vector = np.zeros(len(COMMANDS), dtype=np.float32)
        vector[COMMANDS.index(self.commands[self.index])] = 1.0
        return vector

    def get_path(self, length):
        """Points from the car on, for the next meters"""
        path = np.array(self.points[self.index:self.index + int(length) + 2])
        if len(path) < 2:
            path = np.array([path[0], path[0] + self.get_direction()])
        return path
