#!/usr/bin/env python

"""Start points shortly before the junctions where the road only goes to the left or to the right"""

import random

import carla

from ppo_implementation.ppo_route import get_command

TURNS = ("left", "right")
NEAREST, FURTHEST = 10, 30  # m before the junction
HEIGHT = 0.5  # m above the road


class TurnStarts:
    def __init__(self, map_):
        self.lanes = {turn: [] for turn in TURNS}  # last point of each lane from where this turn is possible
        self.counts = {turn: 0 for turn in TURNS}  # starts so far
        roads = {}  # one side of a road before a junction: its lanes, and the directions of each one
        for first, _ in map_.get_topology():
            if not first.is_junction or first.lane_type != carla.LaneType.Driving:
                continue
            for before in first.previous(1.0):
                if before.is_junction or before.lane_type != carla.LaneType.Driving:
                    continue
                road = roads.setdefault((before.road_id, before.lane_id > 0), {})
                _, commands = road.setdefault(before.lane_id, (before, set()))
                commands.add(self.get_turn(before, first))
        for road in roads.values():
            if any("straight" in commands for _, commands in road.values()):
                continue
            for lane, commands in road.values():
                if len(self.get_road_before(lane)) < NEAREST:
                    continue
                for turn in commands:
                    self.lanes[turn].append(lane)

    @staticmethod
    def get_turn(before, first):
        last = first
        for _ in range(200):
            if not last.is_junction:
                break
            following = last.next(1.0)
            if not following:
                break
            last = following[0]
        return get_command(before.transform.rotation.yaw, last.transform.rotation.yaw)

    @staticmethod
    def get_road_before(point):
        """Points of 1 m from the junction backwards, until the junction before it"""
        points = []
        while len(points) < FURTHEST:
            previous = [option for option in point.previous(1.0) if not option.is_junction]
            if not previous:
                break
            point = random.choice(previous)
            points.append(point)
        return points

    def choose(self):
        """A start point in a lane of the direction with less starts so far, or None"""
        turns = [turn for turn in TURNS if self.lanes[turn]]
        if not turns:
            return None
        turn = min(random.sample(turns, len(turns)), key=self.counts.get)
        self.counts[turn] += 1
        points = self.get_road_before(random.choice(self.lanes[turn]))
        point = random.choice(points[NEAREST - 1:] or points)
        location = point.transform.location
        return carla.Transform(
            carla.Location(location.x, location.y, location.z + HEIGHT), point.transform.rotation)
