#!/usr/bin/env python

"""
Lane changes between two junctions. In some drives the car gets a signal, left or right, and the lane on that side
becomes its lane. For a few seconds the old lane still pays too, so that there is time to change. The signal stays on
until the car has been near the centre of its new lane for a moment.
"""

import math
import random
from collections import deque

import numpy as np

import carla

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
FARTHEST_START = 3.0  # m towards the new lane, for the starts in the middle of a lane change
FIRST_NEAREST_START = 1.5
STARTS_TO_WIDEN = 20  # the last ones that count
FINISHED_TO_WIDEN = 0.7  # the share of them


class SignalStarts:
    """
    Starts in the middle of a lane change, with the signal already on. At first they are 1.5 to 3 m towards the new
    lane. When the car has finished most of them, they also begin 0.5 m nearer to the centre of its old lane, down to
    0 m. So it learns a lane change from its end to its start.
    """

    def __init__(self, nearest=FIRST_NEAREST_START, farthest=FARTHEST_START):
        self.nearest = nearest
        self.farthest = farthest
        self.results = deque(maxlen=STARTS_TO_WIDEN)
        self.last_side = random.choice(SIDES)
        self.clear()

    def clear(self):
        """No signal at the start of the next drive"""
        self.side = None
        self.later_side = None  # for a signal some meters after the start
        self.area = None

    def count_last(self):
        """Call it before the next drive. Whether the car finished the last lane change that started here"""
        if self.area is None:
            return
        self.results.append(self.area.changed)
        if (self.nearest > 0 and len(self.results) == STARTS_TO_WIDEN
                and sum(self.results) >= FINISHED_TO_WIDEN * STARTS_TO_WIDEN):
            self.nearest = max(0.0, self.nearest - 0.5)
            self.results.clear()
            print("Signal at the start: now from {} m".format(self.nearest))

    def choose_side(self):
        """Left and right in turns"""
        self.last_side = SIDES[1 - SIDES.index(self.last_side)]
        return self.last_side

    @staticmethod
    def fits(lane, side, room=ROOM):
        """Whether there is a lane on this side, and enough room until the junction"""
        other = lane.get_left_lane() if side == "left" else lane.get_right_lane()
        return LaneStarts.is_same_direction(lane, other) and len(LaneStarts.get_points(lane, room + 1)) > room

    def choose_start(self, lane_starts, map_, side, room=ROOM):
        """A start point with a lane on this side and enough room, or None"""
        for _ in range(100):
            # A signal to the right starts in the left lane, or sometimes in one in the middle
            start = lane_starts.choose(side == "right" and random.random() < 0.7)
            if start is not None and self.fits(map_.get_waypoint(start.location), side, room):
                return start
        return None

    def get_start(self, start, side, distance=None):
        """The start point, moved towards the new lane and turned a little"""
        distance = random.uniform(self.nearest, self.farthest) if distance is None else distance
        right = start.get_right_vector()
        sideways = distance if side == "right" else -distance
        return carla.Transform(
            start.location + carla.Location(right.x * sideways, right.y * sideways, 0.2),
            carla.Rotation(start.rotation.pitch, start.rotation.yaw + random.uniform(-10, 10), start.rotation.roll))


class LaneChangeArea(OneLaneArea):
    def __init__(self, map_, location, share=2 / 3, side=None, later_side=None, steps_after=None,
                 off_at_line=False, new_lane_after_line=False):
        """
        'side': the signal is on from the start, see SignalStarts. 'later_side': the signal comes for sure, to this
        side, if there is enough room. 'steps_after': the drive ends this many steps after a finished lane change.
        'off_at_line': the network sees the signal only until the centre of the car is in the new lane.
        'new_lane_after_line': from there on, the old lane does not pay any more, also when the car comes back to it
        """
        super().__init__(map_, location, between_junctions=True)
        self.signal = None  # one of SIDES
        self.old_lane = None  # as long as it still pays
        self.signal_steps = 0
        self.near_steps = 0
        self.asked = None  # the side of the signal of this drive, also when it is over
        self.from_start = side is not None
        self.changed = False  # whether the car has finished a lane change
        self.steps_left = steps_after
        self.off_at_line = off_at_line
        self.new_lane_after_line = new_lane_after_line
        self.crossed = False  # whether the centre of the car has been in the new lane
        self.driven = 0.0  # m
        self.plan = None  # side and distance (m) of the signal
        if side is not None:
            self.give_signal(side)
            return
        room = self.get_room(ROOM + LAST_SIGNAL) - ROOM
        sides = self.get_sides()
        if room >= FIRST_SIGNAL and sides and (later_side in sides or random.random() < share):
            self.plan = later_side if later_side in sides else random.choice(sides), random.uniform(FIRST_SIGNAL, room)

    def give_signal(self, side):
        self.signal = self.asked = side
        self.old_lane, self.lane = self.lane, self.get_next_lane(side)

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
        if self.changed and self.steps_left is not None:
            self.steps_left -= 1
            self.at_end = self.at_end or self.steps_left <= 0
        if self.lane is None or self.at_end:
            return
        position = flat(location)
        if self.plan is not None and self.driven >= self.plan[1] and self.outside == 0:
            side, self.plan = self.plan[0], None
            if side in self.get_sides() and self.get_room(ROOM) >= ROOM:
                self.give_signal(side)
                self.measure(position)
        if self.signal is None:
            return
        self.signal_steps += 1
        self.crossed = self.crossed or self.side <= self.lane.lane_width / 2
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
        if beside_old < self.beside and not (self.new_lane_after_line and self.crossed):
            self.outside = max(self.outside_area, beside_old)
            self.in_other_lane = beside_old > 0 and self.outside_area == 0
        self.width = 3 * self.lane.lane_width  # the cost is highest at the far edge of the old lane

    def get_lean(self, look_ahead, max_angle):
        """
        The best angle (radians) to the direction of the road, to the right if positive: towards the point 'look_ahead'
        meters further on the centre of the new lane. At most 'max_angle' degrees. None without a signal and after the line
        """
        if self.signal is None or self.crossed:
            return None
        angle = min(math.atan2(self.side, look_ahead), math.radians(max_angle))
        return angle if self.signal == "right" else -angle

    def get_vector(self):
        hidden = self.off_at_line and self.crossed
        return np.array([self.signal == side and not hidden for side in SIDES], dtype=np.float32)
