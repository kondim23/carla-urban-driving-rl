#!/usr/bin/env python

"""
One turn at a junction. The navigator (ppo_navigator.py) gives its line: the lane before the junction, the way through it
and the lane after it. Only the band around this line is the lane of the car, also inside the junction. The network does
not get the line, only the direction.
"""

import math

import numpy as np

from ppo_implementation.ppo_green_area import GreenArea
from ppo_implementation.ppo_navigator import NEXT_TURNS, get_line_points
from ppo_implementation.ppo_route import COMMANDS, flat, project

MAX_SPEED = 20.0  # km/h
BEND_LENGTH = 4.0  # m of the line that tell how much it bends at a place
STEP = 0.5  # m between the places with a speed limit


class TurnArea(GreenArea):
    def __init__(self, map_, location, turn, before=20, after=20, command_before=15, sideways=2.5, slowest=12.0,
                 braking=1.5, too_fast=1.0):
        """
        'turn': see Turn in ppo_navigator.py. 'before', 'after': meters of the line on the two roads. The drive ends at
        its end. 'command_before': meters before the junction where the network gets the direction. The best speed gives
        at most 'sideways' (m/s2) in the bend, but it is not below 'slowest' (km/h), and it falls with 'braking' (m/s2).
        'too_fast': how many times more a km/h above the best speed costs than one below it
        """
        points = get_line_points(turn, before, after)
        super().__init__(map_, points[0].transform.location)  # the way of the car may cross others at 'location'
        self.lane = None  # only the line counts
        self.command = turn.side
        self.next_turn = turn.next_turn
        self.line = np.array([flat(point.transform.location) for point in points])
        directions = np.array([flat(point.transform.get_forward_vector()) for point in points])
        self.directions = directions / np.linalg.norm(directions, axis=1)[:, None]
        self.widths = np.array([point.lane_width for point in points])
        self.places = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.line, axis=0), axis=1))])
        inside = [i for i, point in enumerate(points) if point.is_junction]
        self.junction = self.places[inside[0]], self.places[inside[-1] + 1]  # m along the line, from its first point
        self.command_before = command_before
        self.too_fast = too_fast
        self.limits = self.get_limits(sideways, slowest, braking)
        self.index, self.along, self.offset = None, None, 0.0  # nearest point, m along the line, m to its right
        self.has_left = False

    def get_limits(self, sideways, slowest, braking):
        """The best speed (km/h) at every STEP meters of the line"""
        places = np.arange(0.0, self.places[-1] + STEP, STEP)
        yaw = np.unwrap(np.arctan2(self.directions[:, 1], self.directions[:, 0]))
        bend = np.abs(np.interp(places + BEND_LENGTH / 2, self.places, yaw)
                      - np.interp(places - BEND_LENGTH / 2, self.places, yaw)) / BEND_LENGTH
        limits = np.clip(3.6 * np.sqrt(sideways / np.maximum(bend, 1e-6)), slowest, MAX_SPEED) / 3.6
        for i in range(len(limits) - 2, -1, -1):  # early enough to brake gently
            limits[i] = min(limits[i], math.sqrt(limits[i + 1] ** 2 + 2 * braking * STEP))
        return 3.6 * limits

    def get_speed_limit(self):
        return float(np.interp(self.along, np.arange(len(self.limits)) * STEP, self.limits))

    def update(self, location, heading):
        super().update(location, heading)
        outside_area, position = self.outside, flat(location)
        first, end = (0, len(self.line)) if self.index is None else (max(0, self.index - 3), self.index + 12)
        along, side = project(self.line[first:end], position[None])
        last, self.along = self.along, float(self.places[first] + along[0])
        self.progress = 0.0 if last is None else self.along - last
        self.index = int(np.abs(self.places - self.along).argmin())
        self.offset, self.side = float(side[0]), abs(float(side[0]))
        self.width = float(self.widths[self.index])
        direction = np.array([np.interp(self.along, self.places, self.directions[:, i]) for i in (0, 1)])
        self.direction = direction / np.linalg.norm(direction)
        beside = max(0.0, self.side - self.width / 2)
        self.in_other_lane = beside > 0 and outside_area == 0
        self.outside = max(outside_area, beside) if beside > 0 else 0.0
        self.has_left = self.has_left or self.outside > 0
        self.at_end = self.at_end or (self.outside == 0 and self.along >= self.places[-1] - 1.0)

    def get_lean(self, look_ahead, max_angle):
        return None  # there are no lane changes

    def get_lean_back(self, look_ahead, max_angle):
        """See OneLaneArea: the best angle to the line, towards the point 'look_ahead' meters further on it"""
        angle = min(math.atan2(self.side, look_ahead), math.radians(max_angle))
        return -angle if self.offset > 0 else angle

    def get_next_vector(self):
        """The direction at the junction after this one"""
        return np.array([name == self.next_turn for name in NEXT_TURNS], dtype=np.float32)

    def get_command_vector(self):
        """The direction from 'command_before' meters before the junction until its end. Before and after: follow"""
        start, end = self.junction
        name = self.command if start - self.command_before <= self.along < end else "follow"
        return np.array([name == command for command in COMMANDS], dtype=np.float32)
