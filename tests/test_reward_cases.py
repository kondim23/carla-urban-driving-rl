#!/usr/bin/env python

"""Checks that the v3 reward puts driving cases in the wanted order. It does not need the simulator.

The tables below hold the wanted order: change a place, or add a case, and run the test again. Inside a
table, a lower place has to get a higher reward. Cases with the same place are not compared.

Use:  python -m unittest tests.test_reward_cases
Table with all values:  python -m tests.test_reward_cases
"""
import math
import unittest

from ppo_implementation.ppo_reward_v3 import LANE_PENALTIES
from tests.driving import (
    SETTINGS, SMALL_ENDS, Junction, Light, always, drive, get_total, move, on_road, stop_after, there_and_back, through_junction)

MIN_DISTANCE = 0.03  # between two places, as a share of the reward for perfect driving

# (wanted place, case, how the car moves, more settings of the drive)
FREE_ROAD = [
    (1, "Centre of the lane, 20 km/h", lambda: on_road(), {}),
    (2, "Weaving 0.4 m, 20 km/h", lambda: on_road(side=lambda time: 0.4 * math.sin(math.pi * time / 2)), {}),
    (3, "Centre of the lane, 10 km/h", lambda: on_road(speed=always(10.0)), {}),
    (3, "Centre of the lane, 35 km/h", lambda: on_road(speed=always(35.0)), {}),
    (3, "1 m beside the centre", lambda: on_road(side=move(0, 1, 0.5, 2)), {}),
    (3, "Into the next lane and back", lambda: on_road(side=there_and_back(3.5)), {}),
    (4, "On the line", lambda: on_road(side=move(0, 1.7, 0.5, 2)), {}),
    (5, "Next lane, stays there", lambda: on_road(side=move(0, 3.5, 1, 3)), {}),
    (5, "Two lanes over, stays there", lambda: on_road(side=move(0, 7, 1, 4)), {}),
    (5, "Oncoming lane, stays there", lambda: on_road(side=move(0, -3.5, 1, 3)), {}),
    (5, "Stands still", lambda: on_road(speed=lambda time: max(0.0, 20 - 20 * time)), {}),
    (6, "Crash after 2 s", lambda: on_road(side=move(0, 3, 1, 2.2)), {"crash_at": 2.0}),
]
RED_LIGHT = [  # 30 m ahead, green after 10 s
    (1, "Stops 1 m before the line", lambda: on_road(speed=stop_after(27, go_at=10)), {}),
    (2, "Stops 8 m before the line", lambda: on_road(speed=stop_after(20, go_at=10)), {}),
    (3, "Drives through", lambda: on_road(), {}),
    (3, "Changes the lane and drives through", lambda: on_road(side=move(0, 3.5, 1, 3)), {}),
]
CAR_AHEAD = [  # stands 35 m ahead, with 31 m of free space
    (1, "Stops 2.5 m behind it", lambda: on_road(speed=stop_after(28.5)), {}),
    (2, "Drives past it and returns", lambda: on_road(side=there_and_back(3.5, begin=2, change=2, stay=4)), {}),
    (3, "Drives past it and stays in that lane", lambda: on_road(side=move(0, 3.5, 2, 4)), {}),
    (4, "Hits it", lambda: on_road(), {"crash_at": 31 / (20 / 3.6)}),
]
BAD_START = [  # 3 m beside the centre of the lane
    (1, "Back in the lane after 2 s", lambda: on_road(move(3, 0, 0, 2.5), always(15.0)), {}),
    (2, "Back in the lane after 6 s", lambda: on_road(move(3, 0, 3, 7), always(15.0)), {}),
    (3, "Stays outside", lambda: on_road(always(3.0), always(15.0)), {}),
    (3, "Stands still outside", lambda: on_road(always(3.0), always(0.0)), {}),
    (4, "Crash after 1 s", lambda: on_road(always(3.0), always(15.0)), {"crash_at": 1.0}),
]
JUNCTION = [  # 30 m ahead, and the route turns left
    (1, "Turns left", lambda: through_junction("left"), {}),
    (2, "Turns left, but 1 m too wide",
     lambda: through_junction("left", side=there_and_back(1.0, begin=4.5, change=1, stay=2)), {}),
    (3, "Drives straight on", lambda: through_junction("straight"), {}),
    (4, "Crash in the junction", lambda: through_junction("straight"), {"crash_at": 7.0}),
]
TABLES = {
    "Free road": (FREE_ROAD, lambda: {}),
    "Red light": (RED_LIGHT, lambda: {"light": Light(30, green_at=10)}),
    "Car ahead": (CAR_AHEAD, lambda: {"cars": [(35, 0)]}),
    "Bad start": (BAD_START, lambda: {}),
    "Junction": (JUNCTION, lambda: {"road": Junction, "start_x": 20.0, "seconds": 14.0}),
}


def calculate(table, lane_penalty, settings=SETTINGS):
    """The place, the name and the reward of each case"""
    cases, situation = TABLES[table]
    return [(place, name, get_total(
        drive(move_car(), lane_penalty=lane_penalty, settings=settings, **situation(), **more)[0]))
            for place, name, move_car, more in cases]


class TestRewardCases(unittest.TestCase):
    def test_order(self):
        for lane_penalty in LANE_PENALTIES:
            perfect = get_total(drive(on_road(), lane_penalty=lane_penalty)[0])
            for table in TABLES:
                results = calculate(table, lane_penalty)
                for place, name, reward in results:
                    for other_place, other_name, other_reward in results:
                        if place < other_place:
                            with self.subTest(lane_penalty=lane_penalty, table=table, better=name, worse=other_name):
                                self.assertGreater(reward - other_reward, MIN_DISTANCE * perfect)

    def test_order_with_small_ends(self):
        # A crash costs little there, so its cases are only compared with the best drive of their table
        perfect = get_total(drive(on_road(), lane_penalty="multiply", settings=SMALL_ENDS)[0])
        for table in TABLES:
            crashes = {name for _, name, _, more in TABLES[table][0] if "crash_at" in more}
            results = calculate(table, "multiply", SMALL_ENDS)
            for place, name, reward in results:
                for other_place, other_name, other_reward in results:
                    if place < other_place and (place == 1 or other_name not in crashes):
                        with self.subTest(table=table, better=name, worse=other_name):
                            self.assertGreater(reward - other_reward, MIN_DISTANCE * perfect)

    def test_trying_to_drive_beats_standing_still(self):
        def value(speed, **more):
            return get_total(drive(on_road(speed=always(speed)), lane_penalty="multiply", settings=SMALL_ENDS, **more)[0])

        self.assertGreater(value(20.0, crash_at=3.0), value(0.0))
        self.assertGreater(value(10.0, crash_at=5.0), value(0.0))


def print_tables():
    values = {name: {table: calculate(table, name) for table in TABLES} for name in LANE_PENALTIES}
    for table in TABLES:
        print("\n{:<10} place  {:<38}{:>10}{:>10}".format(table, "case", *LANE_PENALTIES))
        for first, second in zip(*(values[name][table] for name in LANE_PENALTIES)):
            print("{:>16}  {:<38}{:>10.2f}{:>10.2f}".format(first[0], first[1], first[2], second[2]))


if __name__ == "__main__":
    print_tables()
