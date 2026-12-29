#!/usr/bin/env python

"""The v2 reward. The thesis reward is in ppo_experiment.py, and the v3 reward in ppo_reward_v3.py.

Choose it with 'reward: "v2"' in the 'others' section of the experiment settings. Its rules can be
switched off in 'reward_rules', to measure how much each one helps:

  endings    the same penalty for each bad ending, no bonus at the time limit and no reward for speeding up
  obstacles  slow down only for vehicles on the path of the car, and for red or yellow lights
  lane       stay near the centre of the lane, and come back to it in time after leaving it

Without any of them, the reward is the same as in the thesis.

'turn_bonus' is a reward for each junction that the car passes in the direction of its route.

With 'own_lane_only', only the lane of the route counts as inside. Without it, the next lane does too.
"""

import math

import numpy as np

import carla

from ppo_implementation.ppo_green_area import DRIVABLE, JUNCTION_TOLERANCE, GreenArea, OneLaneArea
from ppo_implementation.ppo_lane_change import LaneChangeArea
from ppo_implementation.ppo_route import Route, flat, project
from ppo_implementation.ppo_turn_area import TurnArea

MAX_SPEED = 20.0  # km/h, on a free road
LOOK_AHEAD = 20.0  # m
STOP_GAP = 2.0  # m, free space that should be left to an obstacle or a stop line
BRAKING = 3.0  # m/s2, comfortable braking
LONGEST_VEHICLE = 20.0  # m, more than any vehicle of CARLA. Only skips the ones far away
CORRIDOR_MARGIN = 0.3  # m, added on each side of the car
STEP_SECONDS = 0.05
RECOVERY_STEPS = 200  # 10 seconds to come back to the lane
STEADY_STEPS = 20  # 1 second in the lane, then the time starts again
MISSED_TURN_PENALTY = -10.0
GAMMA = 0.99  # the discount of the training
MAX_OUTSIDE = 8.0  # m from the lane, or from the route: too far to come back
OFF_ROUTE_LANES = 1.5  # lane widths. A wrong turn, or driving in another lane
END_PENALTY = -100.0  # once, for each bad ending
STEERING_PER_CURVATURE = 1.94  # measured: steering (-1 to 1) that follows a bend with a curvature of 1 per meter
BEND_POINTS = 5.0  # m of the lane that tell how much the road bends


def target_speed(gap):
    """Speed (km/h) from which the car can still stop STOP_GAP meters before an obstacle"""
    return min(MAX_SPEED, 3.6 * math.sqrt(2 * BRAKING * max(0.0, gap - STOP_GAP)))


RULES = ("endings", "obstacles", "lane")
LIGHTS = ("none", "Green", "Yellow", "Red")


class RewardV2:
    """Computes each part of the reward separately"""

    def __init__(self, rules=None, find_red_lights=False, turn_bonus=0.0, prefer_straight=False,
                 own_lane_only=False, recovery_seconds=RECOVERY_STEPS * STEP_SECONDS, change_lanes=False,
                 crash_penalty=-END_PENALTY, idle_cost=0.0, driving_bonus=0.0, lane_centre_cost=1.0,
                 all_ways=False, one_lane=False, other_lane_seconds=RECOVERY_STEPS * STEP_SECONDS,
                 other_lane_penalty=-END_PENALTY, same_lane=False, between_junctions=False, lane_change_share=None,
                 seconds_after_change=None, signal_off_at_line=False, new_lane_after_line=False,
                 change_heading=None, lane_heading=None, calm_steering=None, turn_line=None):
        rules = rules or {}
        unknown = set(rules) - set(RULES)
        if unknown:
            raise ValueError("Unknown reward rules: {}".format(sorted(unknown)))
        self.rules = {name: rules.get(name, True) for name in RULES}
        self.find_red_lights = find_red_lights  # whether to look for crossings of stop lines at red
        self.turn_bonus = turn_bonus
        self.prefer_straight = prefer_straight  # see ppo_route.py
        self.own_lane_only = own_lane_only
        self.change_lanes = change_lanes  # whether the route moves to the lane where the car is
        self.crash_penalty = crash_penalty  # for a collision, leaving the road or falling
        self.idle_cost = idle_cost  # at each step of standing still
        self.driving_bonus = driving_bonus  # at each step of driving along the lane
        self.lane_centre_cost = lane_centre_cost  # at each step at the edge of the lane, 0: every place is the same
        self.all_ways = all_ways  # whether every lane and every way through a junction pays, see ppo_green_area.py
        self.one_lane = one_lane  # with 'all_ways': only the lane of the start pays, until the next junction
        self.same_lane = same_lane  # with 'one_lane': also straight on through a junction, see ppo_green_area.py
        self.between_junctions = between_junctions  # with 'one_lane': the episode ends at the next junction
        # With 'between_junctions': the share of the drives that get a signal, see ppo_lane_change.py. With 0, only the
        # start points choose which drives get one. None: there are no signals
        self.has_signals = lane_change_share is not None
        self.lane_change_share = lane_change_share or 0.0
        self.change_heading = change_heading  # 'cost', 'look_ahead' and 'max_angle': the car should lean to the new lane
        self.lane_heading = lane_heading  # the same for a car beside the centre of its lane: it should lean back to it
        # 'cost', 'max_side' (m) and 'max_angle' (degrees): near the centre of the lane and along it, the car should steer
        # as the bend needs it. Everywhere else, and during a signal, it can steer freely
        self.calm_steering = calm_steering
        self.turn_line = turn_line  # settings of TurnArea: the drive is one turn, on the line of the navigator (core.turn)
        self.new_lane_after_line = new_lane_after_line  # then the old lane does not pay any more
        self.signal_off_at_line = signal_off_at_line  # then the last layer that follows the lane drives in the new lane
        # with 'lane_change_share': the drive ends this long after a finished lane change. None: it goes on
        self.steps_after_change = None if seconds_after_change is None else round(seconds_after_change / STEP_SECONDS)
        self.other_lane_penalty = other_lane_penalty  # after too much time in another lane of the direction
        self.other_lane_limit = round(other_lane_seconds / STEP_SECONDS)
        self.recovery_steps = round(recovery_seconds / STEP_SECONDS)
        self.stop_lines = None
        self.stop_lines_map = None  # they are read again in another town

    def reset(self):
        self.last_location = None
        self.last_speed = 0.0
        self.outside = None  # m outside the lanes
        self.returned = 0.0  # m closer to the lane than in the last step
        self.outside_steps = 0
        self.other_lane_steps = 0
        self.done_other_lane = False
        self.steady_steps = 0
        self.missed_turn = False
        self.route = None  # optional, see ppo_route.py
        self.green_area = None
        self.obstacle_gap = None
        self.target = MAX_SPEED
        self.crossed_red = False
        self.red_lights = set()  # stop lines that were crossed at red in this episode
        self.line_positions = {}  # m that the front of the car is past each stop line of the route

    def is_waiting(self):
        """Whether the car has to stand still, at a red light or behind a vehicle"""
        return self.target < 1.0

    def is_at_end(self):
        """Whether the episode ends here without a cost, see ppo_green_area.py"""
        return self.green_area is not None and self.green_area.at_end

    def get_outside_distance(self, core):
        """Meters outside the lanes, or too far from the route. 0 where the car is allowed to drive"""
        if self.green_area is not None:
            return self.green_area.outside
        location = core.hero.get_location()
        waypoint = core.map.get_waypoint(location, lane_type=DRIVABLE)
        if waypoint is None:
            return math.inf
        distance = float(np.linalg.norm(flat(location) - flat(waypoint.transform.location)))
        outside = distance - waypoint.lane_width / 2 - (JUNCTION_TOLERANCE if waypoint.is_junction else 0)
        if self.route is not None:
            # Inside a junction, the car can cut the corner or drive a wider turn
            only_this_lane = self.own_lane_only and not self.route.is_in_junction()
            limit = 0.5 if only_this_lane else OFF_ROUTE_LANES
            outside = max(outside, abs(self.route.side) - limit * self.route.get_width())
        return max(0.0, outside)

    def plan_route(self, core, location):
        self.route = Route(core.map, location, self.prefer_straight)
        if self.all_ways and self.green_area is None:
            if self.turn_line is not None and core.turn is not None:
                self.green_area = TurnArea(core.map, location, core.turn, **self.turn_line)
            elif self.has_signals:
                self.green_area = LaneChangeArea(
                    core.map, location, self.lane_change_share, core.signal_starts.side,
                    core.signal_starts.later_side, self.steps_after_change,
                    self.signal_off_at_line, self.new_lane_after_line)
                if core.signal_starts.side is not None:
                    core.signal_starts.area = self.green_area
            elif self.one_lane:
                self.green_area = OneLaneArea(core.map, location, self.same_lane, self.between_junctions)
            else:
                self.green_area = GreenArea(core.map, location)
            self.update_green_area(core)

    def update_green_area(self, core):
        heading = flat(core.hero.get_transform().get_forward_vector())
        self.green_area.update(core.hero.get_location(), heading / np.linalg.norm(heading))

    def update_route(self, core):
        """Moves along the route. After a missed turn, it plans a new one from the lane of the car"""
        location = core.hero.get_location()
        self.route.update(location)
        self.missed_turn = False
        if self.green_area is not None:
            self.update_green_area(core)
        if self.change_lanes and self.is_in_next_lane(core):
            progress = self.route.progress
            self.plan_route(core, location)
            self.route.progress = progress  # the meters of this step also count
            return
        if abs(self.route.side) <= OFF_ROUTE_LANES * self.route.get_width():
            return
        waypoint = core.map.get_waypoint(location, project_to_road=False, lane_type=carla.LaneType.Driving)
        if self.own_lane_only and waypoint is not None and waypoint.road_id in self.route.get_near_roads():
            return  # another lane of the same road is not a missed turn
        heading = flat(core.hero.get_transform().get_forward_vector())
        if waypoint is not None and np.dot(heading, flat(waypoint.transform.get_forward_vector())) > 0.5:
            self.plan_route(core, location)
            self.missed_turn = True

    def is_in_next_lane(self, core):
        """Whether the car is in another lane of the same road, with the direction of the route"""
        if abs(self.route.side) <= self.route.get_width() / 2 or self.route.is_in_junction():
            return False
        waypoint = core.map.get_waypoint(
            core.hero.get_location(), project_to_road=False, lane_type=carla.LaneType.Driving)
        return (waypoint is not None and not waypoint.is_junction
                and waypoint.road_id in self.route.get_near_roads()
                and np.dot(self.route.get_direction(), flat(waypoint.transform.get_forward_vector())) > 0.5)

    def is_off_road(self, core):
        """
        Call it once per step. Outside the lanes, or off the route, the car gets time to come back:
        the episode only ends after 'recovery_steps' outside, or very far away. The time starts again
        when the car has been back for STEADY_STEPS.
        """
        if not self.rules["lane"]:
            return False
        last, self.outside = self.outside, self.get_outside_distance(core)
        # Potential-based: leaving and coming back earns nothing in total
        self.returned = 0.0 if last is None or math.isinf(last + self.outside) else last - GAMMA * self.outside
        if self.outside == 0:
            self.steady_steps += 1
            if self.steady_steps >= STEADY_STEPS:
                self.outside_steps = 0
                self.other_lane_steps = 0
            return False
        self.steady_steps = 0
        if self.green_area is not None and self.green_area.in_other_lane:
            self.other_lane_steps += 1
            self.done_other_lane = self.outside > MAX_OUTSIDE or self.other_lane_steps >= self.other_lane_limit
            return self.done_other_lane
        self.outside_steps += 1
        return self.outside > MAX_OUTSIDE or self.outside_steps >= self.recovery_steps

    @staticmethod
    def get_path(location, heading, waypoint):
        """
        Points in front of the car: along its lane until the next junction, and then straight on.
        Inside a junction, off the lanes or in the wrong direction: straight along its heading.
        """
        position = flat(location)
        if (waypoint is None or waypoint.is_junction
                or np.dot(heading, flat(waypoint.transform.get_forward_vector())) < 0):
            return np.array([position, position + LOOK_AHEAD * heading])

        points = [flat(waypoint.transform.location)]
        for _ in range(int(LOOK_AHEAD)):
            following = waypoint.next(1.0)
            if not following or following[0].is_junction:
                break
            waypoint = following[0]
            points.append(flat(waypoint.transform.location))
        direction = flat(waypoint.transform.get_forward_vector())
        points.append(points[-1] + LOOK_AHEAD * direction / np.linalg.norm(direction))
        return np.array(points)

    def find_obstacles(self, core):
        """Optional: the slowest part of the reward of this step, while the images are still on their way"""
        if self.rules["obstacles"]:
            path = self.route.get_path(LOOK_AHEAD)
            self.obstacle_gap = min(self.get_vehicle_gap(core, path), self.get_red_light_gap(core, path))
        if self.find_red_lights:
            self.crossed_red = self.is_crossing_red(core)

    def get_vehicle_gap(self, core, path):
        """Free space in front of the car until the nearest vehicle on its path"""
        hero = core.hero
        position = flat(hero.get_location())
        half_width = hero.bounding_box.extent.y + CORRIDOR_MARGIN
        start = project(path, position[None])[0][0]
        gap = math.inf

        for vehicle in core.npc_vehicles:
            location = vehicle.get_location()
            if math.hypot(location.x - position[0], location.y - position[1]) > LOOK_AHEAD + LONGEST_VEHICLE:
                continue
            location = flat(location)
            extent = vehicle.bounding_box.extent
            if np.linalg.norm(location - position) > LOOK_AHEAD + 2 * extent.x:
                continue
            transform = vehicle.get_transform()
            forward, right = flat(transform.get_forward_vector()), flat(transform.get_right_vector())
            corners = np.array([location + i * extent.x * forward + j * extent.y * right
                                for i in (-1, 1) for j in (-1, 1)] + [location])
            along, side = project(path, corners)
            if along[-1] <= start or side.min() > half_width or side.max() < -half_width:
                continue
            gap = min(gap, max(0.0, along.min() - start - hero.bounding_box.extent.x))
        return gap

    def load_stop_lines(self, core):
        """Reads the stop lines of all traffic lights, once for each town"""
        if self.stop_lines is None or self.stop_lines_map is not core.map:
            self.stop_lines_map = core.map
            lights = core.world.get_actors().filter("traffic.traffic_light*")
            lines = [(light, stop.transform) for light in lights for stop in light.get_stop_waypoints()]
            self.stop_lights = [light for light, _ in lines]
            self.stop_lines = np.array([flat(t.location) for _, t in lines]).reshape(-1, 2)
            self.stop_directions = np.array([flat(t.get_forward_vector()) for _, t in lines]).reshape(-1, 2)

    def get_light(self, core, path):
        """State of the next traffic light on the path, and the free space until its stop line"""
        self.load_stop_lines(core)
        hero = core.hero
        position, transform = flat(hero.get_location()), hero.get_transform()
        near = np.flatnonzero(
            (np.linalg.norm(self.stop_lines - position, axis=1) < LOOK_AHEAD + 5)
            & (self.stop_directions @ flat(transform.get_forward_vector()) > 0.5))
        if len(near) == 0:
            return None, math.inf

        start = project(path, position[None])[0][0]
        along, side = project(path, self.stop_lines[near])
        state, gap = None, math.inf
        for index, distance, offset in zip(near, along - start, side):
            space = max(0.0, distance - hero.bounding_box.extent.x)
            if distance > 0 and abs(offset) < 1.5 and space < gap:
                state, gap = self.stop_lights[index].get_state(), space
        return state, gap

    def get_red_light_gap(self, core, path):
        """Free space until the stop line of a red or yellow light. Green lights do not count"""
        state, gap = self.get_light(core, path)
        if state in (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow):
            return gap
        return math.inf

    def get_light_vector(self, core):
        """The next light of the route as numbers: one for each of LIGHTS, and the distance (1: far)"""
        vector = np.zeros(len(LIGHTS) + 1, dtype=np.float32)
        state, gap = self.get_light(core, self.route.get_path(LOOK_AHEAD))
        name = str(state) if gap <= LOOK_AHEAD else "none"
        vector[LIGHTS.index(name) if name in LIGHTS else 0] = 1.0
        vector[-1] = min(1.0, gap / LOOK_AHEAD)
        return vector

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

    @staticmethod
    def get_thesis_target(core, location, heading):
        """Target speed of the thesis: any vehicle or traffic light within 6 m in front counts"""
        position = flat(location)
        ahead = position + 6 * heading
        nearest = math.inf
        light = core.hero.get_traffic_light()
        if light is not None:
            nearest = float(np.linalg.norm(flat(light.get_location()) - position))
        for vehicle in core.npc_vehicles:
            other = flat(vehicle.get_location())
            distance = float(np.linalg.norm(other - position))
            if distance < 6 and np.linalg.norm(other - ahead) < 6:
                nearest = min(nearest, distance)
        if nearest > 6:
            return MAX_SPEED
        return 0.0 if nearest < 1 else 4 * nearest - 4

    def get_end_reward(self, collision, off_road, idle, falling, time_limit):
        if self.rules["endings"]:
            if idle or self.crossed_red:
                return END_PENALTY
            if self.done_other_lane and not collision and not falling:
                return -self.other_lane_penalty
            return -self.crash_penalty if collision or off_road or falling else 0.0
        return float(100 * time_limit - 100 * (collision + self.crossed_red + off_road + idle) - 40 * falling)

    def get_lean(self):
        """The setting for the best heading and its angle to the lane. None: along the lane"""
        lean, setting = None, self.change_heading
        if setting is not None:
            lean = self.green_area.get_lean(setting["look_ahead"], setting["max_angle"])
        if lean is None and self.lane_heading is not None:
            setting = self.lane_heading
            lean = self.green_area.get_lean_back(setting["look_ahead"], setting["max_angle"])
        return setting, lean

    def get_calm_steering(self, steer, angle, lean):
        """The cost of steering more or less than the bend needs. 'angle' and 'lean' in radians"""
        setting, area = self.calm_steering, self.green_area
        if setting is None or area.lane is None or getattr(area, "signal", None):
            return 0.0
        off_heading = math.degrees(abs(math.remainder(angle - (lean or 0.0), 2 * math.pi)))
        if area.side > setting["max_side"] or off_heading > setting["max_angle"]:
            return 0.0
        return -setting["cost"] * (steer - STEERING_PER_CURVATURE * area.get_curvature(BEND_POINTS)) ** 2

    def compute(self, core, speed, steer, collision, off_road, idle, falling, time_limit=False,
                is_idling=False):
        """
        Returns the parts of the reward and the angle to the lane (None inside a junction). 'idle' ends the
        episode, 'is_idling' is every step of standing still
        """
        hero = core.hero
        location = hero.get_location()
        heading = flat(hero.get_transform().get_forward_vector())
        flat_heading = heading  # not normalized: a little shorter than 1 on a slope. For the thesis rules
        heading = heading / np.linalg.norm(heading)
        if self.rules["lane"]:
            waypoint = core.map.get_waypoint(location, project_to_road=False, lane_type=DRIVABLE)
        else:
            # The thesis rule: the nearest lane of any type has to be a driving or parking lane
            waypoint = core.map.get_waypoint(location, project_to_road=False, lane_type=carla.LaneType.Any)
            if waypoint is not None and waypoint.lane_type not in (carla.LaneType.Driving, carla.LaneType.Parking):
                waypoint = None

        terms = dict.fromkeys(
            ("distance", "speed", "heading", "wrong_way", "steering", "lane_centre", "outside",
             "returning", "missed_turn", "turn_bonus", "speed_change", "idling", "driving",
             "calm_steering", "end"), 0.0)
        if self.green_area is not None:
            terms["distance"] = self.green_area.progress
        elif self.route is not None:
            terms["distance"] = self.route.progress
        elif self.last_location is not None:
            terms["distance"] = float(np.linalg.norm(flat(location) - self.last_location))
        self.last_location = flat(location)

        if not self.rules["endings"] and speed < MAX_SPEED:
            terms["speed_change"] = 0.05 * (speed - self.last_speed)
        self.last_speed = speed

        path = (self.get_path(location, heading, waypoint) if self.route is None
                else self.route.get_path(LOOK_AHEAD))
        if self.rules["obstacles"]:
            gap, self.obstacle_gap = self.obstacle_gap, None
            if gap is None:
                gap = min(self.get_vehicle_gap(core, path), self.get_red_light_gap(core, path))
            self.target = target_speed(gap)
        else:
            self.target = self.get_thesis_target(core, location, flat_heading)
        if isinstance(self.green_area, TurnArea):
            self.target = min(self.target, self.green_area.get_speed_limit())

        angle = None
        terms["returning"] = self.returned
        terms["missed_turn"] = MISSED_TURN_PENALTY if self.missed_turn and not self.all_ways else 0.0
        if self.turn_bonus and self.route.finish_turn():
            terms["turn_bonus"] = self.turn_bonus
        is_outside = bool(self.outside)
        is_on_lane = waypoint is not None or self.green_area is not None
        if is_outside:
            terms["outside"] = -0.5 - 0.1 * min(self.outside, MAX_OUTSIDE)
            terms["distance"] = 0.0
        elif not is_on_lane:
            terms["outside"] = -0.5
        if is_on_lane:
            if not is_outside:
                terms["speed"] = 1 - abs(speed - self.target) / MAX_SPEED
                if speed > self.target and isinstance(self.green_area, TurnArea):
                    terms["speed"] = 1 - self.green_area.too_fast * (speed - self.target) / MAX_SPEED
            if self.route is not None or not waypoint.is_junction:
                if self.green_area is not None:
                    lane, sideways, width = self.green_area.direction, self.green_area.side, self.green_area.width
                elif self.route is not None:
                    lane, sideways, width = self.route.get_direction(), abs(self.route.side), self.route.get_width()
                else:
                    lane = flat(waypoint.transform.get_forward_vector())
                    lane = lane / np.linalg.norm(lane)
                    offset = flat(location) - flat(waypoint.transform.location)
                    sideways = abs(lane[0] * offset[1] - lane[1] * offset[0])
                    width = waypoint.lane_width
                angle = -math.atan2(heading[0] * lane[1] - heading[1] * lane[0], np.dot(heading, lane))
                terms["heading"] = -abs(angle) / math.pi
                setting, lean = self.get_lean()
                if lean is not None:
                    off = math.remainder(angle - lean, 2 * math.pi)
                    terms["heading"] = -setting["cost"] * abs(off) / math.pi
                if not is_outside:
                    terms["calm_steering"] = self.get_calm_steering(steer, angle, lean)
                if np.dot(heading, lane) < 0:
                    terms["wrong_way"] = -0.5
                elif abs(math.sin(angle)) > 0.4 and steer * math.sin(angle) >= 0:
                    terms["steering"] = -0.05
                if self.rules["lane"] and not (is_outside and self.green_area is not None):
                    terms["lane_centre"] = -self.lane_centre_cost * min(1.0, sideways / (width / 2))

        if is_idling:
            terms["idling"] = -self.idle_cost
        elif is_on_lane and not is_outside and (angle is None or abs(angle) < math.pi / 2):
            terms["driving"] = self.driving_bonus
        terms["end"] = self.get_end_reward(collision, off_road, idle, falling, time_limit)
        return terms, angle
