#!/usr/bin/env python

"""
Chooses the lanes of a turn, like a driver who knows the way. Only the setting 'turn_line' uses it, see ppo_turn_area.py.

The lanes are numbered from the side of the turn: from the left for a left turn, from the right for a right turn.
The turning lanes are the ones that the map lets turn to this side, to the same road.

- Turning lane i leads to lane i of the new road. Only the last turning lane may choose any lane from there on
- Turning lanes without a lane of their own on the new road are not used
- The next turn decides, if its junction is at most FAR meters away. To the other side: the last turning lane, and the
  farthest lane of the new road. To the same side: lane 1 before and after. Straight on, or far away: the lane keeps its
  number. So the direction of the next turn always tells the lane
- Only ways of the map, or with 'map_' also a smooth curve of its own to the farther lanes, see draw_way(). If the wanted
  lane has none, the car takes the nearest one that has, and gets a signal for a lane change after the junction, if there is
  enough road
"""

from collections import namedtuple

import numpy as np

import carla

from ppo_implementation.ppo_route import flat, get_command

LANE_CHANGE_LENGTH = 20  # m of road for each lane change
CHANGE_MARGIN = 10  # m without a signal after a junction, and before the next one
LONGEST_WAY = 200  # m, of a junction
LONGEST_ROAD = 400  # m, no need to look farther
CURVE_ENDS = 0, 3, 6, 10  # m after the junction, where an own way may end
CURVE_SHAPES = 0.25, 0.35, 0.45, 0.55, 0.65, 0.75  # length of its two handles, compared with its own length
HALF_CAR = 1.0  # m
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
    return lanes[::-1] if side == "right" else lanes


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
    if next_side == OTHER_SIDE[side] and length_after <= FAR:
        return usable, num_after
    if next_side == side and length_after <= FAR:
        return 1, 1
    return own, own


def plan_turn(lane, side, next_side=None, road=None, map_=None, is_near=False):
    """
    The turn to this side at the next junction, or None if the map has none. 'next_side': the direction at the junction
    after it. 'road': the one to turn into, if there are more than one to this side. 'map_': for ways of its own.
    'is_near': plans as if the junction after the turn was near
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
    if is_near:
        length_after = min(length_after, FAR)
    chosen, wanted = choose_numbers(len(turning), num_after, own, next_side, side, length_after)

    before, ways = turning[chosen - 1]
    number_after = min(ways, key=lambda other: abs(other - wanted))
    to_right = 1 if side == "left" else -1  # from a small number to a large one
    changes_after = (wanted - number_after) * to_right
    is_enough = length_after >= get_needed_length(abs(changes_after))
    way = ways[number_after]
    if map_ is not None and changes_after:
        own_way = draw_way(map_, before, way, get_lanes(after, side)[wanted - 1])
        if own_way is not None:
            way, number_after, changes_after, is_enough = own_way, wanted, 0, True
    return Turn(side, before, way[-1], way[:-1], places[chosen - 1], number_after, wanted, len(turning), num_after,
                (places[chosen - 1] - number) * to_right, changes_after if is_enough else 0, is_enough,
                next_side if next_side in NEXT_TURNS and length_after <= FAR else "far", length_after)


def plan_straight(lane, next_turn="far"):
    """
    Straight on at the next junction, or None if the map has no such way. The car keeps its lane, also when it turns at the
    junction after it. The lanes are numbered from the left
    """
    last, _ = go_to_junction(lane)
    if last is None:
        return None
    number, count = get_number(last, get_lanes(last)), len(get_lanes(last))
    ways = [way for way in get_ways(last)
            if get_command(last.transform.rotation.yaw, way[-1].transform.rotation.yaw) == "straight"]
    if not ways:
        return None
    way = min(ways, key=lambda way: abs(get_number(way[-1], get_lanes(way[-1])) - number))
    after = way[-1]
    number_after, num_after = get_number(after, get_lanes(after)), len(get_lanes(after))
    _, length_after = go_to_junction(after)
    return Turn("straight", last, after, way[:-1], number, number_after, number_after, count, num_after, 0, 0, True,
                next_turn if length_after <= FAR else "far", length_after)


class DrawnPoint:
    """A point of a way that is not in the map. It belongs to the junction, also at its end on the new road"""
    is_junction = True

    def __init__(self, transform, lane_width, junction):
        self.transform, self.lane_width, self.junction = transform, lane_width, junction

    def get_junction(self):
        return self.junction


def get_even_points(line, step):
    """[n, 2], a point every 'step' meters"""
    places = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return np.stack([np.interp(np.arange(0, places[-1], step), places, line[:, i]) for i in (0, 1)], axis=1)


def get_smallest_radius(line):
    """Meters, over each 4 m of a line with a point every 0.5 m"""
    steps = np.diff(line, axis=0)
    yaw = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
    return 4 / max(1e-6, np.abs(yaw[8:] - yaw[:-8]).max(initial=0.0))


def stays_on_lanes(map_, line, height, junction, roads):
    """Whether a car on this line stays on the lanes of the junction and of these roads"""
    direction = np.gradient(line, axis=0)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    right = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
    for side in (0, -HALF_CAR, HALF_CAR):
        for x, y in (line + side * right)[::2]:
            lane = map_.get_waypoint(carla.Location(float(x), float(y), height), lane_type=carla.LaneType.Driving)
            if np.linalg.norm(flat(lane.transform.location) - (x, y)) > lane.lane_width / 2:
                return False
            if lane.get_junction().id != junction if lane.is_junction else get_road(lane) not in roads:
                return False
    return True


def draw_way(map_, before, way, after):
    """
    A smooth curve from the last point before a junction into the lane that starts at 'after': its points of 1 m, and the
    next point of the lane. 'way': the one of the map to the nearest lane. The curve does not bend more than this one, and
    the car stays on the lanes of the map. The map does not know the kerbs. None if there is no such curve
    """
    def get_pose(lane):
        forward = flat(lane.transform.get_forward_vector())
        return flat(lane.transform.location), forward / np.linalg.norm(forward)

    start, first = get_pose(before)
    smallest = 0.98 * get_smallest_radius(get_even_points(np.array([flat(lane.transform.location) for lane in [before] + way]), 0.5))
    share = np.linspace(0, 1, 80)[:, None]
    curves = []
    for meters in CURVE_ENDS:
        ends = [after] if meters == 0 else after.next(float(meters))
        if not ends or ends[0].is_junction:
            continue
        end, last = get_pose(ends[0])
        length = np.linalg.norm(end - start)
        for a in CURVE_SHAPES:
            for b in CURVE_SHAPES:
                line = get_even_points(
                    (1 - share) ** 3 * start + 3 * (1 - share) ** 2 * share * (start + a * length * first)
                    + 3 * (1 - share) * share ** 2 * (end - b * length * last) + share ** 3 * end, 0.5)
                curves.append((get_smallest_radius(line), len(curves), line, ends[0]))
    roads, junction = (get_road(before), get_road(after)), way[0].get_junction()
    height = before.transform.location.z
    for radius, _, line, end in sorted(curves, reverse=True, key=lambda curve: curve[0])[:40]:
        if radius >= smallest and stays_on_lanes(map_, line, height, junction.id, roads):
            line = line[2::2]
            if np.linalg.norm(line[-1] - flat(end.transform.location)) < 0.5:
                line = line[:-1]
            direction = np.gradient(line, axis=0)
            points = []
            for (x, y), (dx, dy) in zip(line, direction):
                place = carla.Location(float(x), float(y), height)
                place.z = map_.get_waypoint(place).transform.location.z
                points.append(DrawnPoint(carla.Transform(place, carla.Rotation(yaw=float(np.degrees(np.arctan2(dy, dx))))),
                                         after.lane_width, junction))
            return points + [end]
    return None


def get_next_turns(turn):
    """The directions that the map allows at the junction after the turn, from any lane. Only "far" if it is far away"""
    last, length = go_to_junction(turn.after)
    if last is None or turn.length_after > FAR:
        return ["far"]
    found = {get_command(lane.transform.rotation.yaw, way[-1].transform.rotation.yaw)
             for lane in get_lanes(last) for way in get_ways(lane)}
    return [name for name in NEXT_TURNS if name in found] or ["far"]


def explain(turn):
    """One plain sentence for the lanes of a turn, with the reason"""
    def name(number, count):
        return "the only lane" if count == 1 else "lane {} from the {}".format(number, turn.side)

    if turn.side == "straight":
        return "I drive straight on and keep my lane."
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
