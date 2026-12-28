#!/usr/bin/env python

"""
Lane changes between two junctions. In some drives the car gets a signal, left or right, and the lane on that side
becomes its lane. For a few seconds the old lane still pays too, so that there is time to change. The signal stays on
until the car has been near the centre of its new lane for a moment.
"""

import random

import numpy as np

from ppo_implementation.ppo_green_area import OneLaneArea
from ppo_implementation.ppo_lane_starts import LaneStarts
from ppo_implementation.ppo_route import flat

SIDES = ("left", "right")
FIRST_SIGNAL = 5  # m after the start
LAST_SIGNAL = 25  # m after the start
ROOM = 45  # m that are left until the junction when the signal comes
BOTH_LANES_STEPS = 100  # 5 seconds
NEAR_CENTRE = 0.5  # m
DONE_STEPS = 20  # 1 second


class LaneChangeArea(OneLaneArea):
    def __init__(self, map_, location, share=2 / 3):
        super().__init__(map_, location, between_junctions=True)
        self.signal = None  # one of SIDES
        self.old_lane = None  # as long as it still pays
        self.signal_steps = 0
        self.near_steps = 0
        self.changed = False  # whether the car has finished a lane change
        self.driven = 0.0  # m
        self.plan = None  # side and distance (m) of the signal
        room = self.get_room(ROOM + LAST_SIGNAL) - ROOM
        sides = self.get_sides()
        if room >= FIRST_SIGNAL and sides and random.random() < share:
            self.plan = random.choice(sides), random.uniform(FIRST_SIGNAL, room)

    def get_sides(self):
        """The sides with another lane in the same direction"""
        if self.lane is None:
            return []
        return [side for side in SIDES if LaneStarts.is_same_direction(self.lane, self.get_next_lane(side))]

    def get_next_lane(self, side):
        return self.lane.get_left_lane() if side == "left" else self.lane.get_right_lane()

    def get_room(self, longest):
        """Meters from here to the next junction, up to 'longest'"""
        if self.lane is None:
            return 0
        return len(LaneStarts.get_points(self.lane, longest + 1)) - 1

    def update(self, location, heading):
        super().update(location, heading)
        self.driven += self.progress
        if self.lane is None or self.at_end:
            return
        position = flat(location)
        if self.plan is not None and self.driven >= self.plan[1] and self.outside == 0:
            side, self.plan = self.plan[0], None
            if side in self.get_sides() and self.get_room(ROOM) >= ROOM:
                self.signal, self.old_lane = side, self.lane
                self.lane = self.get_next_lane(side)
                self.measure(position)
        if self.signal is None:
            return
        self.signal_steps += 1
        if self.signal_steps > BOTH_LANES_STEPS:
            self.old_lane = None
        self.near_steps = self.near_steps + 1 if self.side <= NEAR_CENTRE else 0
        if self.near_steps >= DONE_STEPS:
            self.signal, self.old_lane, self.changed = None, None, True

    def measure(self, position):
        super().measure(position)
        if self.old_lane is None:
            return
        # The old lane also pays. The centre of the new one is the best place, and each step towards it is better
        new_lane, self.lane = self.lane, self.old_lane
        self.follow_lane(position)
        self.old_lane, self.lane = self.lane, new_lane
        beside_old = max(0.0, self.get_side(self.old_lane, position) - self.old_lane.lane_width / 2)
        if beside_old < self.beside:
            self.outside = max(self.outside_area, beside_old)
            self.in_other_lane = beside_old > 0 and self.outside_area == 0
        self.width = 3 * self.lane.lane_width  # the cost is highest at the far edge of the old lane

    def get_vector(self):
        return np.array([self.signal == side for side in SIDES], dtype=np.float32)
