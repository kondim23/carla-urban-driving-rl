#!/usr/bin/env python

"""
Chooses the lanes of a turn, like a driver who knows the way. Only the setting 'turn_line' uses it, see ppo_turn_area.py.

The lanes are numbered from the side of the turn: from the left for a left turn, from the right for a right turn.
The turning lanes are the ones that the map lets turn to this side, to the same road.

- Turning lane i leads to lane i of the new road. Only the last turning lane may choose any lane from there on
- Turning lanes without a lane of their own on the new road are not used
- The next turn decides. To the other side: the last turning lane, and the farthest lane of the new road. To the same
  side: lane 1 before and after. Straight on, no turn, or enough road for a lane change before it: the lane keeps its number
- Only ways of the map. If the wanted lane has none, the car takes the nearest one that has, and gets a signal for a
  lane change after the junction, if there is enough road
"""

from collections import namedtuple

import numpy as np

import carla

from ppo_implementation.ppo_route import flat, get_command

LANE_CHANGE_LENGTH = 20  # m of road for each lane change
CHANGE_MARGIN = 10  # m without a signal after a junction, and before the next one
LONGEST_WAY = 200  # m, of a junction
LONGEST_ROAD = 400  # m, no need to look farther
OTHER_SIDE = {"left": "right", "right": "left"}
NEXT_TURNS = ("left", "right", "straight", "far")  # at the junction after a turn, as input of the network
FAR = 80  # m of road. Enough for three lane changes, so the junction after it does not change the lane any more

# before, after: the last point before the junction and the first one after it. number_before, number_after: their lanes.
# way: the points of 1 m between them. wanted: the best lane of the new road. changes_before: lane changes that the car
# needs before the junction, positive to the right. changes_after: the same after it, 0 if there is not enough road.
# is_enough: whether the car gets to the wanted lane. next_turn: one of NEXT_TURNS. length_after: m to the next junction
Turn = namedtuple("Turn", "side before after way number_before number_after wanted num_turning num_after "
                          "changes_before changes_after is_enough next_turn length_after", defaults=("far", LONGEST_ROAD))


def get_road(lane):
    """The road and the direction on it"""
    return lane.road_id, lane.lane_id > 0


def get_lanes(lane, side="left"):
    """The lanes with the same direction next to each other, from this side on"""
    lanes = [lane]
    for name, place in (("get_left_lane", 0), ("get_right_lane", None)):
        other = getattr(lane, name)()
        while (other is not None and other.lane_type == carla.LaneType.Driving
               and other.lane_id * lane.lane_id > 0):
            lanes.insert(len(lanes) if place is None else place, other)
            other = getattr(other, name)()
    return lanes if side == "left" else lanes[::-1]


def get_number(lane, lanes):
    """From 1 on"""
    return [other.lane_id for other in lanes].index(lane.lane_id) + 1


def go_to_junction(lane, longest=LONGEST_ROAD):
    """The last point of the lane before the next junction, and the meters until it. None if there is no junction"""
    for length in range(longest):
        following = lane.next(1.0)
        if not following:
            return None, length
        if all(option.is_junction for option in following):
            return lane, length
        lane = [option for option in following if not option.is_junction][0]
    return None, longest


def get_ways(lane):
    """All ways from the last point of a lane through the junction: their points, with the first one after the junction"""
    ways = []
    for first in lane.next(1.0):
        way = [first]
        while way[-1].is_junction and len(way) < LONGEST_WAY:
            following = way[-1].next(1.0)
            if not following:
                break
            way.append(following[0])
        if first.is_junction and not way[-1].is_junction:
            ways.append(way)
    return ways


def get_needed_length(num_changes):
    """Meters of road between two junctions for this number of lane changes"""
    return 2 * CHANGE_MARGIN + num_changes * LANE_CHANGE_LENGTH if num_changes else 0


def get_turns(lane, side):
    """
    The turns to this side from the road of 'lane', for each road that they lead to: the ways of each turning lane,
    [(last point before the junction, {number of the lane after the junction: way})], from this side on
    """
    last, _ = go_to_junction(lane)
    if last is None:
        return {}
    turns = {}
    for start in get_lanes(last, side):
        start, _ = go_to_junction(start)
        ways = {}
        for way in get_ways(start) if start is not None else []:
            if get_command(start.transform.rotation.yaw, way[-1].transform.rotation.yaw) == side:
                number = get_number(way[-1], get_lanes(way[-1], side))
                ways.setdefault(get_road(way[-1]), {}).setdefault(number, way)
        for road, numbers in ways.items():
            turns.setdefault(road, []).append((start, numbers))
    return turns


def choose_numbers(num_turning, num_after, own=1, next_side=None, side="left", length_after=LONGEST_ROAD):
    """
    The turning lane and the lane after it, both from 1 on. 'own': the turning lane of the car, or the nearest one.
    'length_after': meters of the new road until the next junction
    """
    usable = min(num_turning, num_after)
    own = min(own, usable)
    if next_side == OTHER_SIDE[side] and length_after < get_needed_length(num_after - own):
        return usable, num_after
    if next_side == side and length_after < get_needed_length(own - 1):
        return 1, 1
    return own, own


def plan_turn(lane, side, next_side=None, road=None):
    """
    The turn to this side at the next junction, or None if the map has none. 'next_side': the direction at the junction
    after it. 'road': the one to turn into, if there are more than one to this side
    """
    turns = get_turns(lane, side)
    if not turns or (road is not None and road not in turns):
        return None
    turning = turns[road] if road is not None else max(turns.values(), key=len)
    last, length_before = go_to_junction(lane)
    all_lanes = get_lanes(last, side)
    number = get_number(last, all_lanes)
    places = [get_number(start, get_lanes(start, side)) for start, _ in turning]
    own = min(range(len(places)), key=lambda i: abs(places[i] - number)) + 1

    after = next(iter(turning[0][1].values()))[-1]
    num_after = len(get_lanes(after, side))
    _, length_after = go_to_junction(after)
    chosen, wanted = choose_numbers(len(turning), num_after, own, next_side, side, length_after)

    before, ways = turning[chosen - 1]
    number_after = min(ways, key=lambda other: abs(other - wanted))
    to_right = 1 if side == "left" else -1  # from a small number to a large one
    changes_after = (wanted - number_after) * to_right
    is_enough = length_after >= get_needed_length(abs(changes_after))
    way = ways[number_after]
    return Turn(side, before, way[-1], way[:-1], places[chosen - 1], number_after, wanted, len(turning), num_after,
                (places[chosen - 1] - number) * to_right, changes_after if is_enough else 0, is_enough,
                next_side if next_side in NEXT_TURNS and length_after <= FAR else "far", length_after)


def get_next_turns(turn):
    """The directions that the map allows at the junction after the turn, from any lane. Only "far" if it is far away"""
    last, length = go_to_junction(turn.after)
    if last is None or length > FAR:
        return ["far"]
    found = {get_command(lane.transform.rotation.yaw, way[-1].transform.rotation.yaw)
             for lane in get_lanes(last) for way in get_ways(lane)}
    return [name for name in NEXT_TURNS if name in found] or ["far"]


def explain(turn):
    """One plain sentence for the lanes of a turn, with the reason"""
    def name(number, count):
        return "the only lane" if count == 1 else "lane {} from the {}".format(number, turn.side)

    if turn.next_turn == "far":
        reason = "the next junction is far away"
    else:
        reason = ("I drive straight on" if turn.next_turn == "straight" else "I turn " + turn.next_turn)
        reason += " in {} m".format(turn.length_after)
    text = "I turn {} into {}".format(turn.side, name(turn.number_after, turn.num_after))
    if turn.changes_before:
        text = "I change to {} before the junction and turn {} into {}".format(
            name(turn.number_before, 0), turn.side, name(turn.number_after, turn.num_after))
    if turn.wanted == turn.number_after:
        return "{}, because {}.".format(text, reason)
    if turn.is_enough:
        return "{}, the nearest one with a way, and change to {} after it, because {}.".format(
            text, name(turn.wanted, turn.num_after), reason)
    return "{}. I need {}, because {}, but the road is too short to change.".format(
        text, name(turn.wanted, turn.num_after), reason)


def get_line_points(turn, before=10, after=15):
    """The points of 1 m of the turn as one line: its lane before the junction, the way through it and the lane after it"""
    line = [turn.before]
    for _ in range(before):
        previous = [lane for lane in line[0].previous(1.0) if not lane.is_junction]
        if not previous:
            break
        line.insert(0, previous[0])
    line += turn.way + [turn.after]
    for _ in range(after):
        following = [lane for lane in line[-1].next(1.0) if not lane.is_junction]
        if not following:
            break
        line.append(following[0])
    return line


def get_line(turn, before=10, after=15):
    """The places of these points, [n, 2]"""
    return np.array([flat(lane.transform.location) for lane in get_line_points(turn, before, after)])
