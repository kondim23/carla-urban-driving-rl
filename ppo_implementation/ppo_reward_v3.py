#!/usr/bin/env python

"""The v3 reward. Choose it with 'reward: "v3"' in the 'others' section of the experiment settings.

The car has to stay in the lane of its route. Speed and progress only pay there, and a car that leaves
the lane has 10 seconds to come back, also when another lane is closer.

The settings hold the weight of each part ('reward_weights') and how the position in the lane counts
('lane_penalty'):

  subtract  progress + speed, minus a penalty for the distance to the lane centre and one for the angle
  multiply  (progress + speed) x lane factor x angle factor. Both are 1 in the centre and along the lane,
            and 0 at the edge of the lane and across it
"""

import math

import numpy as np

import carla

from ppo_implementation.ppo_reward import (
    JUNCTION_TOLERANCE, LOOK_AHEAD, MAX_OUTSIDE, MAX_SPEED, OFF_ROUTE_LANES, RECOVERY_STEPS, RewardV2, target_speed)
from ppo_implementation.ppo_route import Route, flat, project

LANE_PENALTIES = ("subtract", "multiply")
WEIGHTS = (
    "progress",  # per m along the route
    "speed",  # per step at the target speed, and less for each km/h above or below it
    "lane_centre",  # per step at the edge of the lane. Only for "subtract"
    "heading",  # per step against the direction of the lane. Only for "subtract"
    "outside",  # per step outside the lane
    "outside_metre",  # per step and m outside the lane
    "returning",  # per m closer to the lane. The same is lost for each m further away
    "missed_turn",
    "red_light",  # crossing the stop line at red
    "crash",
    "off_road",
    "standing_still",
    "falling",
)
MAX_OUTSIDE_PENALTY = 3.0  # m. Further outside, the penalty per step does not grow
WAITING_DISTANCE = 10.0  # m. Closer to a red light or a vehicle, standing still is waiting


class RewardV3(RewardV2):
    """The light and vehicle detection and the time to come back are the same as in v2"""

    def __init__(self, weights, lane_penalty="subtract"):
        super().__init__()
        if set(weights) != set(WEIGHTS):
            raise ValueError("Missing or unknown reward weights: {}".format(sorted(set(weights) ^ set(WEIGHTS))))
        if lane_penalty not in LANE_PENALTIES:
            raise ValueError("Unknown lane penalty: {}".format(lane_penalty))
        self.weights = weights
        self.lane_penalty = lane_penalty

    def reset(self):
        super().reset()
        self.free_space = math.inf  # m to the next vehicle, or to the stop line of a red or yellow light
        self.crossed_red = False
        self.red_lights = set()  # stop lines that were crossed at red in this episode
        self.line_positions = {}  # m that the front of the car is past each stop line of the route

    def is_waiting(self):
        return self.free_space <= WAITING_DISTANCE

    def get_half_width(self):
        """From the lane centre to the edge. Inside a junction there is more space"""
        return self.route.get_width() / 2 + (JUNCTION_TOLERANCE if self.route.is_in_junction() else 0.0)

    def get_outside_distance(self, core):
        """Meters outside the lane of the route, even if the car is in another lane"""
        return max(0.0, abs(self.route.side) - self.get_half_width())

    def is_off_road(self, core):
        """
        As in v2, but a wrong way through a junction can lead further away from the route. It does not end
        the episode: the car gets a new route after the junction.
        """
        is_off_road = super().is_off_road(core)
        if is_off_road and self.outside > MAX_OUTSIDE and self.outside_steps < RECOVERY_STEPS:
            return not self.is_inside_junction(core)
        return is_off_road

    @staticmethod
    def is_inside_junction(core):
        location = core.hero.get_location()
        waypoint = core.map.get_waypoint(location, lane_type=carla.LaneType.Driving)
        if waypoint is None or not waypoint.is_junction:
            return False
        distance = np.linalg.norm(flat(location) - flat(waypoint.transform.location))
        return bool(distance <= waypoint.lane_width / 2 + JUNCTION_TOLERANCE)

    def update_route(self, core):
        """
        Moves along the route. Plans a new one only after a missed turn, when the car has left the junction
        on a road that is not part of its route. Another lane of the same road is not a missed turn.
        """
        location = core.hero.get_location()
        self.route.update(location)
        self.missed_turn = False
        if abs(self.route.side) <= OFF_ROUTE_LANES * self.route.get_width():
            return
        waypoint = core.map.get_waypoint(location, project_to_road=False, lane_type=carla.LaneType.Driving)
        if waypoint is None or waypoint.is_junction or waypoint.road_id in self.route.get_near_roads():
            return
        heading = flat(core.hero.get_transform().get_forward_vector())
        if np.dot(heading, flat(waypoint.transform.get_forward_vector())) > 0.5:
            self.route = Route(core.map, location)
            self.missed_turn = True

    def find_obstacles(self, core):
        super().find_obstacles(core)
        self.free_space = self.obstacle_gap
        self.crossed_red = self.is_crossing_red(core)

    def is_crossing_red(self, core):
        """Whether the front of the car has just passed a stop line of its route at red. Once for each line"""
        self.load_stop_lines(core)
        hero = core.hero
        position = flat(hero.get_location())
        front = position + hero.bounding_box.extent.x * flat(hero.get_transform().get_forward_vector())
        near = np.flatnonzero(
            (np.linalg.norm(self.stop_lines - position, axis=1) < LOOK_AHEAD)
            & (self.stop_directions @ self.route.get_direction() > 0.5))

        last, self.line_positions = self.line_positions, {}
        if len(near) == 0:
            return False
        crossed = False
        _, sides = project(self.route.get_path(LOOK_AHEAD), self.stop_lines[near])
        for index in near[np.abs(sides) < 1.5]:
            passed = float(np.dot(front - self.stop_lines[index], self.stop_directions[index]))
            self.line_positions[index] = passed
            if (last.get(index, 0.0) < 0 <= passed and index not in self.red_lights
                    and self.stop_lights[index].get_state() == carla.TrafficLightState.Red):
                self.red_lights.add(index)
                crossed = True
        return crossed

    def get_end_reward(self, collision, off_road, idle, falling):
        if collision:
            return -self.weights["crash"]
        ends = {"off_road": off_road, "standing_still": idle, "falling": falling}
        return -max((self.weights[name] for name, ended in ends.items() if ended), default=0.0)

    def compute(self, core, speed, steer, collision, off_road, idle, falling, time_limit=False):
        """Returns the parts of the reward and the angle to the lane"""
        weights = self.weights
        terms = dict.fromkeys(("progress", "speed", "lane_centre", "heading", "outside"), 0.0)

        heading, lane = flat(core.hero.get_transform().get_forward_vector()), self.route.get_direction()
        angle = -math.atan2(heading[0] * lane[1] - heading[1] * lane[0], np.dot(heading, lane))
        self.target = target_speed(self.free_space)

        if self.outside:
            terms["outside"] = -(weights["outside"]
                                 + weights["outside_metre"] * min(self.outside, MAX_OUTSIDE_PENALTY))
        else:
            terms["progress"] = weights["progress"] * self.route.progress
            terms["speed"] = weights["speed"] * (1 - abs(speed - self.target) / MAX_SPEED)
            sideways = min(1.0, abs(self.route.side) / self.get_half_width())
            if self.lane_penalty == "subtract":
                terms["lane_centre"] = -weights["lane_centre"] * sideways
                terms["heading"] = -weights["heading"] * abs(angle) / math.pi
            else:
                factor = (1 - sideways) * max(0.0, 1 - abs(angle) / (math.pi / 2))
                terms["progress"] *= factor
                terms["speed"] *= factor

        terms["returning"] = weights["returning"] * self.returned
        terms["missed_turn"] = -weights["missed_turn"] if self.missed_turn else 0.0
        terms["red_light"] = -weights["red_light"] if self.crossed_red else 0.0
        terms["end"] = self.get_end_reward(collision, off_road, idle, falling)
        return terms, angle
