#!/usr/bin/env python

"""Scripted drives on simple roads, with the real experiment, reward and settings. No simulator needed"""

import contextlib
import copy
import io
import math
import os
import random
from types import SimpleNamespace
from unittest import mock

import carla
import numpy as np

from ppo_implementation.ppo_experiment import PPOExperiment
from ppo_implementation.ppo_settings import load_settings



def load(name):
    return load_settings(os.path.join(os.path.dirname(__file__), "..", "ppo_implementation", name))


SETTINGS = load("ppo_config_local_v4.yaml")
SMALL_ENDS = load("ppo_config_local_v5.yaml")  # the same small cost for every bad end
V2_RED_LIGHT = load("ppo_config_local_v7.yaml")  # the v2 reward, and a red light ends the episode
STEP = SETTINGS["env_config"]["carla"]["timestep"]  # seconds
LANE = 3.5  # m, width of a lane


# ---------- Roads

class RoadPoint:
    """
    A road towards +x with two lanes, y=0 and y=3.5, and an oncoming lane at y=-3.5. The number of
    the road changes at x=200, without a junction.
    """
    lane_width = LANE
    lane_type = carla.LaneType.Driving
    is_junction = False

    def __init__(self, x, lane):
        self.x, self.lane = x, lane
        self.road_id = 1 if x < 200 else 2
        self.section_id, self.s, self.lane_id = 0, x, -1 - lane if lane >= 0 else 1
        self.transform = carla.Transform(
            carla.Location(x=x, y=lane * LANE), carla.Rotation(yaw=180 if lane < 0 else 0))

    def next(self, distance):
        return [RoadPoint(self.x + (distance if self.lane >= 0 else -distance), self.lane)]

    def get_left_lane(self):
        return RoadPoint(self.x, {1: 0, 0: -1, -1: 0}[self.lane])

    def get_right_lane(self):
        return RoadPoint(self.x, 1) if self.lane == 0 else None


class StraightRoad:
    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        lane = math.floor(location.y / LANE + 0.5)
        if not -1 <= lane <= 1 and not project_to_road:
            return None
        return RoadPoint(location.x, min(1, max(-1, lane)))


class JunctionPoint:
    """One lane towards +x. A junction starts at x=50, where the car can turn left or drive straight on"""
    lane_width = LANE
    lane_type = carla.LaneType.Driving
    radius = 12.0  # m, of the left turn
    end = 50 + radius * math.pi / 2 + 1

    def __init__(self, meters, turn):
        self.meters, self.turn = meters, turn
        self.is_junction = 50 < meters <= self.end
        self.road_id = "before" if meters <= 50 else turn + (" inside" if self.is_junction else "")
        x, y, yaw = meters, 0.0, 0.0
        if turn == "left" and meters > 50:
            angle = min((meters - 50) / self.radius, math.pi / 2)
            beyond = max(0.0, meters - 50 - self.radius * math.pi / 2)
            x = 50 + self.radius * math.sin(angle)
            y = -self.radius * (1 - math.cos(angle)) - beyond
            yaw = -math.degrees(angle)
        self.transform = carla.Transform(carla.Location(x=x, y=y), carla.Rotation(yaw=yaw))

    def next(self, distance):
        meters = self.meters + distance
        turns = ["left", "straight"] if self.turn is None and meters > 50 else [self.turn]
        return [JunctionPoint(meters, turn) for turn in turns]


class Junction:
    def __init__(self):
        self.points = [JunctionPoint(meters, turn if meters > 50 else None)
                       for turn in ("left", "straight") for meters in np.arange(0, 200, 0.5)]
        self.places = np.array([[p.transform.location.x, p.transform.location.y] for p in self.points])

    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        distances = np.hypot(self.places[:, 0] - location.x, self.places[:, 1] - location.y)
        nearest = int(distances.argmin())
        if not project_to_road and distances[nearest] > LANE / 2 + 0.05:
            return None
        return self.points[nearest]


class CrossingPoint:
    """
    A road towards +x with one lane, a junction from x=50 on, and up to three roads behind it. Each road also has
    an oncoming lane (side -1) at its left. 'turn' is None before the junction.
    """
    lane_width = LANE
    lane_type = carla.LaneType.Driving
    section_id = 0
    radius = {"left": 12.0, "right": 6.0}  # m
    turns = ("left", "straight", "right")

    def __init__(self, meters, turn=None, side=1):
        self.meters, self.turn, self.side, self.s = meters, turn, side, meters
        self.is_junction = 50 < meters <= self.get_end(turn)
        self.road_id = "{}{}".format(turn, self.is_junction)
        self.lane_id = -side
        x, y, yaw = meters, 0.0, 0.0
        if turn in self.radius and meters > 50:
            radius, sign = self.radius[turn], 1 if turn == "right" else -1
            angle = min((meters - 50) / radius, math.pi / 2)
            x = 50 + radius * math.sin(angle)
            y = sign * (radius * (1 - math.cos(angle)) + max(0.0, meters - 50 - radius * math.pi / 2))
            yaw = sign * math.degrees(angle)
        if side < 0:  # to the left of the lane
            x, y = x + LANE * math.sin(math.radians(yaw)), y - LANE * math.cos(math.radians(yaw))
        self.transform = carla.Transform(carla.Location(x=x, y=y), carla.Rotation(yaw=yaw if side > 0 else yaw + 180))

    @classmethod
    def get_end(cls, turn):
        return 50 + cls.radius.get(turn, 12.0) * math.pi / 2

    def next(self, distance):
        meters = self.meters + distance * self.side
        turns = self.turns if self.turn is None and meters > 50 else [self.turn]
        return [type(self)(meters, turn, self.side) for turn in turns]

    def previous(self, distance):
        meters = self.meters - distance * self.side
        return [type(self)(meters, self.turn if meters > 50 else None, self.side)]

    def get_left_lane(self):
        return type(self)(self.meters, self.turn, -self.side)

    def get_right_lane(self):
        return None


class EndPoint(CrossingPoint):
    """The road ends at the junction: only to the left or to the right"""
    turns = ("left", "right")


class Crossing:
    point = CrossingPoint

    def __init__(self):
        self.points = [self.point(meters) for meters in np.arange(0, 50, 0.5)]
        for turn in self.point.turns:
            self.points += [self.point(meters, turn) for meters in np.arange(50.25, 150, 0.5)]
        self.points += [self.point(p.meters, p.turn, -1) for p in self.points if not p.is_junction]
        self.places = np.array([[p.transform.location.x, p.transform.location.y] for p in self.points])

    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        distances = np.hypot(self.places[:, 0] - location.x, self.places[:, 1] - location.y)
        nearest = int(distances.argmin())
        return self.points[nearest] if project_to_road or distances[nearest] <= LANE / 2 + 0.05 else None


class TCrossing(Crossing):
    point = EndPoint


# ---------- Movements: functions of the time in seconds

def always(value):
    return lambda time: value


def move(start, end, begin, finish):
    """Smoothly from one value to another, between two times"""
    def value(time):
        share = min(1.0, max(0.0, (time - begin) / (finish - begin)))
        return start + (end - start) * share ** 2 * (3 - 2 * share)
    return value


def there_and_back(side, begin=1.0, change=1.5, stay=1.0):
    there = move(0, side, begin, begin + change)
    back = move(0, side, begin + change + stay, begin + 2 * change + stay)
    return lambda time: there(time) - back(time)


def stop_after(meters, go_at=math.inf):
    """Speed (km/h): 20, then normal braking to stop after these meters, and driving on at 'go_at' seconds"""
    speed, braking = 20 / 3.6, 2.5
    begin = (meters - speed ** 2 / braking / 2) / speed

    def value(time):
        if time >= go_at:
            return min(20.0, 7.2 * (time - go_at))
        return 3.6 * min(speed, max(0.0, speed - braking * (time - begin)))
    return value


def on_road(side=always(0.0), speed=always(20.0)):
    """Moves along the straight road, at this distance to the side of the lane centre (right is positive)"""
    x, yaw = 0.0, 0.0

    def place(time):
        nonlocal x, yaw
        meters, sideways = speed(time) / 3.6 * STEP, side(time) - side(time - STEP)
        forward = math.sqrt(max(0.0, meters ** 2 - sideways ** 2))
        x += forward
        if meters > 0:
            yaw = math.degrees(math.atan2(sideways, forward))
        return carla.Transform(carla.Location(x=x, y=side(time)), carla.Rotation(yaw=yaw)), speed(time)
    return place


def through_junction(turn, side=always(0.0), speed=20.0):
    """Starts 30 m before the junction"""
    def place(time):
        meters = 20 + speed / 3.6 * time
        transform = JunctionPoint(meters, turn if meters > 50 else None).transform
        right = transform.get_right_vector()
        offset = carla.Location(right.x * side(time), right.y * side(time))
        return carla.Transform(transform.location + offset, transform.rotation), speed
    return place


def through_crossing(turn, side=always(0.0), speed=20.0):
    """Starts 40 m before the junction"""
    def place(time):
        meters = 10 + speed / 3.6 * time
        transform = CrossingPoint(meters, turn if meters > 50 else None).transform
        right = transform.get_right_vector()
        offset = carla.Location(right.x * side(time), right.y * side(time))
        return carla.Transform(transform.location + offset, transform.rotation), speed
    return place


# ---------- The drive

class Light:
    """A traffic light with its stop line at x"""
    def __init__(self, x, green_at=math.inf):
        self.green_at, self.time = green_at, 0.0
        self.stop = SimpleNamespace(transform=carla.Transform(carla.Location(x=x)))

    def get_stop_waypoints(self):
        return [self.stop]

    def get_state(self):
        return carla.TrafficLightState.Green if self.time >= self.green_at else carla.TrafficLightState.Red


class Car:
    def __init__(self, x=0.0, y=0.0):
        self.transform, self.speed = carla.Transform(carla.Location(x=x, y=y)), 0.0
        self.bounding_box = carla.BoundingBox(carla.Location(), carla.Vector3D(2.0, 0.9, 0.8))

    def get_transform(self):
        return self.transform

    def get_location(self):
        return self.transform.location

    def get_velocity(self):
        return carla.Vector3D(x=self.speed / 3.6)


def drive(place, road=StraightRoad, start_x=0.0, light=None, cars=(), crash_at=math.inf, seconds=40.0,
          lane_penalty="subtract", print_route=False, settings=SETTINGS, start_y=0.0, way=0):
    """
    Drives until the end of the episode, or for these seconds. The route starts at (start_x, start_y), and
    always takes the first way through a junction, or the way with this number. Returns the parts of the reward at each step, the experiment and its output.
    """
    config = copy.deepcopy(settings["env_config"]["experiment"])
    config["others"].update(lane_penalty=lane_penalty, print_route=print_route)
    experiment = PPOExperiment(config)
    experiment.reset()
    lights = [light] if light else []
    core = SimpleNamespace(
        hero=Car(), npc_vehicles=[Car(*car) for car in cars], map=road(), start_location=carla.Location(x=start_x, y=start_y),
        world=SimpleNamespace(get_actors=lambda: SimpleNamespace(filter=lambda name: lights)))

    steps, output = [], io.StringIO()
    with mock.patch.object(random, "choice", lambda options: options[min(way, len(options) - 1)]), contextlib.redirect_stdout(output):
        for count in range(1, round(seconds / STEP) + 1):
            time = count * STEP
            if light:
                light.time = time
            core.hero.transform, core.hero.speed = place(time)
            experiment.update(core)
            experiment.collision = time >= crash_at
            done = experiment.get_done_status(None, core)
            experiment.compute_reward(None, core)
            steps.append(experiment.reward_terms)
            if done:
                break
    return steps, experiment, output.getvalue()


def get_total(steps):
    """The value of a drive for the training: later decisions count less"""
    others = SETTINGS["env_config"]["experiment"]["others"]
    rewards = [others["reward_scale"] * sum(terms.values()) for terms in steps]
    ticks = others["ticks_per_decision"]
    return sum(SETTINGS["training"]["gamma"] ** (index // ticks) * reward for index, reward in enumerate(rewards))
