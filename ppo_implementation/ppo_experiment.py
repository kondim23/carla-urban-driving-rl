#!/usr/bin/env python

import math
import numpy as np
from gymnasium.spaces import Box, Dict

import carla

from rllib_integration.base_experiment import BaseExperiment

from ppo_implementation.ppo_lane_change import SIDES as LANE_CHANGES
from ppo_implementation.ppo_navigator import NEXT_TURNS
from ppo_implementation.ppo_pictures import MAX_PACKED, pack_classes
from ppo_implementation.ppo_reward import LIGHTS, RewardV2
from ppo_implementation.ppo_reward_v3 import RewardV3
from ppo_implementation.ppo_route import COMMANDS
from ppo_implementation.ppo_turn_area import LINE_SCALE, LOOK_AHEAD, MAX_LINE, TurnArea


SPEED_SCALE = 40.0  # km/h that the network gets as 1
FALLING_DEPTH = 2.0  # m below the nearest road. Not an absolute height, because some towns have hills
GROUND = ("static.sidewalk", "static.road", "static.roadline", "static.ground", "static.terrain")


class PPOExperiment(BaseExperiment):
    def __init__(self, config={}):
        super().__init__(config)  # Creates a self.config with the experiment configuration

        self.pack_images = self.config["others"].get("pack_images", False)  # see ppo_pictures.py
        self.max_time_idle = self.config["others"]["max_time_idle"]
        self.idle_speed = self.config["others"].get("idle_speed", 1.0)  # km/h, up to here the car stands still
        self.idle_grace = self.config["others"].get("idle_grace", 0)  # steps to speed up at the start
        self.max_time_episode = self.config["others"]["max_time_episode"]
        self.allowed_types = [carla.LaneType.Driving, carla.LaneType.Parking]
        self.last_heading_deviation = 0
        self.last_action = None

        self.pedals = self.config["others"].get("pedals", "thesis")
        if self.pedals not in ("thesis", "single"):
            raise ValueError("Unknown pedals: {}".format(self.pedals))

        reward = self.config["others"].get("reward", "thesis")
        self.red_light_ends = self.config["others"].get("red_light_ends", False)
        turn_bonus = self.config["others"].get("turn_bonus", 0.0)
        prefer_straight = self.config["others"].get("prefer_straight", False)
        own_lane_only = self.config["others"].get("own_lane_only", False)
        options = {name: self.config["others"][name]
                   for name in ("change_lanes", "crash_penalty", "idle_cost", "driving_bonus",
                                "lane_centre_cost", "all_ways", "one_lane", "other_lane_seconds", "other_lane_penalty",
                                "same_lane", "between_junctions", "lane_change_share", "seconds_after_change",
                                "signal_off_at_line", "new_lane_after_line", "change_heading",
                                "lane_heading", "calm_steering", "turn_line")
                   if name in self.config["others"]}
        if options and reward != "v2":
            raise ValueError("Only the v2 reward has these settings: {}".format(sorted(options)))
        if options.get("change_lanes") and not own_lane_only:
            raise ValueError("'change_lanes' needs 'own_lane_only'")
        if options.get("all_ways") and not self.config["others"].get("route", False):
            raise ValueError("'all_ways' needs a route")
        if options.get("one_lane") and not options.get("all_ways"):
            raise ValueError("'one_lane' needs 'all_ways'")
        if "lane_heading" in options and not options.get("one_lane"):
            raise ValueError("'lane_heading' needs 'one_lane'")
        if "calm_steering" in options and not options.get("one_lane"):
            raise ValueError("'calm_steering' needs 'one_lane'")
        if "turn_line" in options and not options.get("between_junctions"):
            raise ValueError("'turn_line' needs 'between_junctions'")
        if options.get("same_lane") and not options.get("one_lane"):
            raise ValueError("'same_lane' needs 'one_lane'")
        if options.get("between_junctions") and (not options.get("one_lane") or options.get("same_lane")):
            raise ValueError("'between_junctions' needs 'one_lane', without 'same_lane'")
        if "lane_change_share" in options and not (
                options.get("between_junctions") and self.config["others"].get("lane_change_input")):
            raise ValueError("'lane_change_share' needs 'between_junctions' and 'lane_change_input'")
        for name in ("seconds_after_change", "signal_off_at_line", "new_lane_after_line", "change_heading"):
            if name in options and "lane_change_share" not in options:
                raise ValueError("'{}' needs 'lane_change_share'".format(name))
        self.reward_v2 = None  # the v2 or the v3 reward, which have the same functions
        if reward == "v2":
            self.reward_v2 = RewardV2(
                self.config["others"].get("reward_rules"), self.red_light_ends, turn_bonus, prefer_straight,
                own_lane_only, self.config["others"].get("recovery_seconds", 10.0), **options)
        elif reward == "v3":
            self.reward_v2 = RewardV3(
                self.config["others"]["reward_weights"], self.config["others"].get("lane_penalty", "subtract"),
                prefer_straight)
        elif reward != "thesis":
            raise ValueError("Unknown reward: {}".format(reward))
        # Every camera of the settings is part of the input, from the last to the first
        self.cameras = [name for name, sensor in self.config.get("hero", {}).get("sensors", {}).items()
                        if sensor["type"].startswith("sensor.camera")][::-1]
        self.use_speed = self.config["others"].get("speed_input", False)
        self.use_route = self.config["others"].get("route", False)
        if self.use_route and self.reward_v2 is None:
            raise ValueError("A route needs the v2 or the v3 reward")
        if reward == "v3" and not self.use_route:
            raise ValueError("The v3 reward needs a route")
        if self.red_light_ends and not self.use_route:
            raise ValueError("The ending at a red light needs a route")
        if turn_bonus and not (self.use_route and reward == "v2"):
            raise ValueError("The turn bonus needs a route and the v2 reward")
        if own_lane_only and not (self.use_route and reward == "v2"):
            raise ValueError("'own_lane_only' needs a route and the v2 reward")
        if prefer_straight and not self.use_route:
            raise ValueError("'prefer_straight' needs a route")
        self.print_route = self.config["others"].get("print_route", True)
        self.use_light = self.config["others"].get("light_input", False)
        if self.use_light and not self.use_route:
            raise ValueError("The traffic light input needs a route")
        self.use_lane_change = self.config["others"].get("lane_change_input", False)
        if self.use_lane_change and not self.use_route:
            raise ValueError("The lane change input needs a route")
        self.use_next_turn = self.config["others"].get("next_turn_input", False)  # see ppo_navigator.py
        if self.use_next_turn and not (self.use_lane_change and "turn_line" in options):
            raise ValueError("'next_turn_input' needs 'turn_line' and 'lane_change_input'")
        self.use_line = self.config["others"].get("line_input", False)  # see get_line_vector() in ppo_turn_area.py
        if self.use_line and not self.use_next_turn:
            raise ValueError("'line_input' needs 'next_turn_input'")
        self.use_line_target = self.config["others"].get("line_target", False)  # only for the training, not an input
        if self.use_line_target and not self.use_next_turn:
            raise ValueError("'line_target' needs 'next_turn_input'")
        # Optional: the most that the steering, from -1 to 1, changes in a second, see turn_wheel(). And its place as an input
        self.wheel_speed = self.config["others"].get("wheel_speed")
        # Optional, against small corrections that cancel each other, see get_calm_steering()
        self.wheel_trend = self.config["others"].get("wheel_trend", 1.0)
        self.wheel_play = self.config["others"].get("wheel_play", 0.0)
        if not 0 < self.wheel_trend <= 1 or self.wheel_play < 0:
            raise ValueError("'wheel_trend' has to be above 0 and at most 1, and 'wheel_play' not below 0")
        self.use_wheel = self.config["others"].get("wheel_input", False)
        if self.wheel_speed is not None and not self.wheel_speed > 0:
            raise ValueError("'wheel_speed' has to be above 0")
        if self.use_wheel and not self.use_route:
            raise ValueError("The input for the steering wheel needs a route")
        self.wheel = self.wanted_wheel = self.trend = 0.0
        self.reward_scale = self.config["others"].get("reward_scale", 1.0)

    def update(self, core):
        """Reads the speed. Plans the route at the start of the episode, and then moves along it"""
        self.current_speed = self.get_speed(core.hero)
        if not self.use_route:
            return
        if self.reward_v2.route is None:
            # From the lane of the start point, also when the car starts next to it
            self.reward_v2.plan_route(core, core.start_location)
            self.reward_v2.route.update(core.hero.get_location())
            self.reward_v2.route.progress = 0.0
        else:
            self.reward_v2.update_route(core)
        if self.print_route:
            self.print_next_turn()
        if self.use_light:
            self.current_light = self.reward_v2.get_light_vector(core)
        self.reward_v2.find_obstacles(core)

    def print_next_turn(self):
        """One line for each new direction of the route, and one after a missed turn"""
        missed, turn = self.reward_v2.missed_turn, self.reward_v2.route.get_next_turn()
        if missed:
            self.last_turn = None
        is_new = turn is not None and turn[0] != self.last_turn
        if is_new:
            self.last_turn = turn[0]
        if missed or is_new:
            text = "Next: {} in {} m".format(turn[1], turn[2]) if is_new else "Next: follow the lane"
            print("Missed the turn. " + text if missed else text)

    def reset(self):
        """Called at the beginning and each time the simulation is reset"""

        # Ending variables
        self.time_idle = 0
        self.time_episode = 0
        self.collision = False
        self.done_time_idle = False
        self.done_falling = False
        self.done_time_episode = False
        self.done_off_road = False
        self.done_red_light = False
        self.done_at_end = False
        self.reward_terms = {}
        self.decision_terms = {}  # sums of all ticks of the last decision
        self.decision_speeds = []  # km/h, one value per tick of the last decision
        if self.reward_v2 is not None:
            self.reward_v2.reset()

        # hero variables
        self.last_location = None
        self.last_velocity = 0
        self.current_speed = 0.0  # km/h, from the same simulation step as the images

        self.wheel = self.wanted_wheel = self.trend = 0.0  # straight ahead
        self.last_heading_deviation = 0
        self.last_turn = None  # the last direction in the console

    def get_action_space(self):
        """Returns the action space, in this case, a continuous space"""
        if self.pedals == "single":
            # Pedal from full brake [-1.0] to full throttle [1.0], and steering [-1.0,1.0]
            return Box(low=-1.0, high=1.0, shape=(2,), dtype=float)
        return Box(
                low=np.array([0.0,-1.0,0.0]), 
                high=np.array([1.0,1.0,1.0]), 
                dtype=float
            ) #action space defining velocity [0.0,1.0], steering [-1.0,1.0] and braking [0.0,1.0]

    def get_observation_space(self):
        # Only the live images, [cameras, height, width]: ppo_pictures.py adds the last frames
        sensor = self.config["hero"]["sensors"][self.cameras[0]]
        height, width = sensor["image_size_y"], sensor["image_size_x"]
        if self.pack_images:
            shape = (len(self.cameras), math.ceil(height / 2), math.ceil(width / 2))
            image_space = Box(low=0, high=MAX_PACKED, shape=shape, dtype=np.int16)
        else:  # the class of each pixel
            image_space = Box(low=0, high=255, shape=(len(self.cameras), height, width), dtype=np.uint8)
        # Optional inputs next to the image: next direction of the route, next traffic light, speed
        spaces = {"image": image_space}
        if self.use_route:
            spaces["command"] = Box(0.0, 1.0, (len(COMMANDS),), np.float32)
        if self.use_light:
            spaces["light"] = Box(0.0, 1.0, (len(LIGHTS) + 1,), np.float32)
        if self.use_speed:
            spaces["speed"] = Box(0.0, np.inf, (1,), np.float32)
        if self.use_lane_change:
            spaces["lane_change"] = Box(0.0, 1.0, (len(LANE_CHANGES),), np.float32)
        if self.use_next_turn:
            spaces["next_turn"] = Box(0.0, 1.0, (len(NEXT_TURNS),), np.float32)
        if self.use_line:
            spaces["line"] = Box(-MAX_LINE, MAX_LINE, (2 + len(LOOK_AHEAD),), np.float32)
        if self.use_wheel:
            spaces["wheel"] = Box(-1.0, 1.0, (1,), np.float32)
        if self.use_line_target:
            spaces["line_target"] = Box(-MAX_LINE, MAX_LINE, (len(LINE_SCALE),), np.float32)
        return Dict(spaces) if len(spaces) > 1 else image_space

    def get_actions(self):
        return self.get_action_space()

    def compute_action(self, action):
        """Given the action, returns a carla.VehicleControl() which will be applied to the hero"""
        self.decision_terms, self.decision_speeds = {}, []

        control = carla.VehicleControl()
        action = [float(value) for value in action] #carla only accepts python floats
        if self.pedals == "single":
            action = [max(0.0, action[0]), action[1], max(0.0, -action[0])]
        control.throttle = action[0] if action[0]>action[2] else 0 #restrict concurrent throttle and brake
        control.steer = action[1]
        control.brake = action[2] if action[0]<=action[2] else 0 #restrict concurrent throttle and brake
        control.reverse = False
        control.handbrake = False

        self.wanted_wheel = control.steer = self.get_calm_steering(control.steer)
        self.last_action = control

        return control

    def get_calm_steering(self, steering):
        """
        The steering that the wheel moves to after a decision. 'wheel_trend' is the weight of the new decision in a running
        average, so 1 is without it. With 'wheel_play', the wheel only moves when the steering is further away than this,
        and only as far as needed: small corrections to both sides do nothing, and a large one has no delay
        """
        self.trend += self.wheel_trend * (steering - self.trend)
        return min(max(self.wanted_wheel, self.trend - self.wheel_play), self.trend + self.wheel_play)

    def turn_wheel(self, control, seconds):
        """
        Called before each tick. With 'wheel_speed', the steering moves towards the one that the network wants, and is not
        there at once. The control is also the last action, so the reward gets the steering that the car really has
        """
        if self.wheel_speed is None:
            self.wheel = self.wanted_wheel
        else:
            most = self.wheel_speed * seconds
            self.wheel += min(max(self.wanted_wheel - self.wheel, -most), most)
            control.steer = self.wheel

    def get_observation(self, sensor_data):
        """Function to do all the post processing of observations (sensor data).

        :param sensor_data: dictionary {sensor_name: sensor_data}

        Should return a tuple or list with two items, the processed observations,
        as well as a variable with additional information about such observation.
        The information variable can be empty
        """

        #live frame of each camera
        if self.cameras[0] in sensor_data:
            images = np.stack([sensor_data[camera][1][:, :, 0] for camera in self.cameras])
            self.last_images = pack_classes(images) if self.pack_images else images
        images = self.last_images  # the newest ones, when this tick has none (see carla_env.py)

        #identify collision if any
        self.collision = "collision" in sensor_data.keys()
        if self.collision and self.reward_v2 is not None and self.reward_v2.rules["lane"]:
            # The way back to the lane can go over a kerb, which is not an accident
            self.collision = sensor_data["collision"][1][0].type_id not in GROUND

        observation = {"image": images}
        if self.use_route:
            if isinstance(self.reward_v2.green_area, TurnArea):
                observation["command"] = self.reward_v2.green_area.get_command_vector()
            elif self.reward_v2.between_junctions:
                observation["command"] = np.array([name == "follow" for name in COMMANDS], dtype=np.float32)
            else:
                observation["command"] = self.reward_v2.route.get_command_vector()
        if self.use_light:
            observation["light"] = self.current_light
        if self.use_speed:
            observation["speed"] = np.array([self.current_speed / SPEED_SCALE], dtype=np.float32)
        if self.use_lane_change:  # always 0 without 'lane_change_share'
            has_signals = self.reward_v2.has_signals
            is_turn = isinstance(self.reward_v2.green_area, TurnArea)
            observation["lane_change"] = (self.reward_v2.green_area.get_vector() if has_signals and not is_turn
                                          else np.zeros(len(LANE_CHANGES), dtype=np.float32))
        if self.use_next_turn:
            observation["next_turn"] = (
                self.reward_v2.green_area.get_next_vector() if isinstance(self.reward_v2.green_area, TurnArea)
                else np.array([name == "far" for name in NEXT_TURNS], dtype=np.float32))
        if self.use_line:
            observation["line"] = (
                self.reward_v2.green_area.get_line_vector() if isinstance(self.reward_v2.green_area, TurnArea)
                else np.zeros(2 + len(LOOK_AHEAD), dtype=np.float32))
        if self.use_wheel:
            observation["wheel"] = np.array([self.wheel], dtype=np.float32)
        if self.use_line_target:
            observation["line_target"] = (
                self.reward_v2.green_area.get_line_target() if isinstance(self.reward_v2.green_area, TurnArea)
                else np.zeros(len(LINE_SCALE), dtype=np.float32))
        return (observation if len(observation) > 1 else images), {}

    def get_speed(self, hero):
        """Computes the speed of the hero vehicle in Km/h"""
        vel = hero.get_velocity()
        return 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)

    def get_done_status(self, observation, core):
        """Returns whether or not the experiment has to end"""
        hero = core.hero
        self.done_time_idle = self.max_time_idle < self.time_idle
        if (self.get_speed(hero) > self.idle_speed or self.time_episode < self.idle_grace
                or (self.reward_v2 is not None and self.reward_v2.is_waiting())):
            self.time_idle = 0
        else:
            self.time_idle += 1
        self.time_episode += 1
        self.done_time_episode = self.max_time_episode < self.time_episode
        road = core.map.get_waypoint(hero.get_location())
        self.done_falling = hero.get_location().z < road.transform.location.z - FALLING_DEPTH

        if self.reward_v2 is not None:
            self.done_off_road = self.reward_v2.is_off_road(core)
            self.done_at_end = self.reward_v2.is_at_end()
        if self.red_light_ends:
            self.done_red_light = self.reward_v2.crossed_red

        #done if car is idle, collided, fell through graphics, reached max episode time or, except with the thesis reward, left the road
        return self.is_failure() or self.done_time_episode or self.done_at_end

    def is_failure(self):
        return (self.done_time_idle or self.done_falling or self.done_off_road or self.done_red_light
                or self.collision)

    def is_truncated(self):
        """
        With the v2 and v3 rewards, reaching the time limit is not an ending that the agent caused, and with
        'same_lane' or 'between_junctions' neither is the place where the drive is over. The reward after it still counts for the training
        """
        return (self.reward_v2 is not None and self.reward_v2.rules["endings"]
                and (self.done_time_episode or self.done_at_end) and not self.is_failure())

    def compute_reward_v2(self, core):
        self.last_velocity = self.get_speed(core.hero)
        steer = self.last_action.steer if self.last_action is not None else 0
        self.reward_terms, angle = self.reward_v2.compute(
            core, self.last_velocity, steer, collision=self.collision, off_road=self.done_off_road,
            idle=self.done_time_idle, falling=self.done_falling,
            time_limit=self.done_time_episode, is_idling=self.time_idle > 0)
        self.last_heading_deviation = 0 if angle is None else abs(angle)

        for name in ("collision", "done_off_road", "done_time_idle", "done_falling", "done_red_light",
                     "done_time_episode", "done_at_end"):
            if getattr(self, name):
                print("Episode end: " + name)
        return self.reward_scale * sum(self.reward_terms.values())

    def compute_reward(self, observation, core):
        """Computes the reward of one tick"""
        reward = self.compute_thesis_reward(core) if self.reward_v2 is None else self.compute_reward_v2(core)
        self.decision_speeds.append(self.last_velocity)
        for name, value in self.reward_terms.items():
            self.decision_terms[name] = self.decision_terms.get(name, 0.0) + value
        return reward

    def compute_thesis_reward(self, core):
        max_speed = 20
        max_reactive_distance = 6
        alpha = max_speed/(max_reactive_distance-1)
        beta = -alpha

        def unit_vector(vector):
            return vector / np.linalg.norm(vector)
        
        def compute_angle(u, v):
            return -math.atan2(u[0]*v[1] - u[1]*v[0], u[0]*v[0] + u[1]*v[1])
        
        def find_current_waypoint(map_, hero):
            return map_.get_waypoint(hero.get_location(), project_to_road=False, lane_type=carla.LaneType.Any)
        
        def inside_lane(waypoint, allowed_types):
            if waypoint is not None:
                return waypoint.lane_type in allowed_types
            return False
        
        def compute_distance(v,u):
            return float(np.sqrt(np.square(v.x - u.x) + np.square(v.y - u.y)))
        

        def compute_optimal_speed(distance):
            if (distance>max_reactive_distance):
                return max_speed
            elif (distance<1):
                return 0
            else:
                return alpha*distance+beta
            
        def get_target_distance():
            return carla.Location(
                    x=hero_location.x+hero_heading[0]*max_reactive_distance,
                    y=hero_location.y+hero_heading[1]*max_reactive_distance,
                    z=hero_location.z
                )
                    
        hero = core.hero
        map_ = core.map

        # Hero-related variables
        hero_location = hero.get_location()
        hero_velocity = self.get_speed(hero)
        hero_heading = hero.get_transform().get_forward_vector()
        hero_heading = [hero_heading.x, hero_heading.y]

        # Initialize last location
        if self.last_location == None:
            self.last_location = hero_location

        # Compute deltas
        delta_distance = compute_distance(hero_location, self.last_location)
        delta_velocity = hero_velocity - self.last_velocity

        # Update variables
        self.last_location = hero_location
        self.last_velocity = hero_velocity

        # Reward if going forward
        reward = delta_distance

        # Reward if going faster than last step
        if hero_velocity < max_speed:
            reward += 0.05 * delta_velocity

        # Penalize if not inside the lane
        closest_waypoint = map_.get_waypoint(
            hero_location,
            project_to_road=False,
            lane_type=carla.LaneType.Any
        )

        if closest_waypoint is None or closest_waypoint.lane_type not in self.allowed_types:
            reward += -0.5
            self.last_heading_deviation = math.pi
            
        else:
            if not closest_waypoint.is_junction:
                wp_heading = closest_waypoint.transform.get_forward_vector()
                wp_heading = [wp_heading.x, wp_heading.y]
                angle = compute_angle(hero_heading, wp_heading)
                self.last_heading_deviation = abs(angle)


                #Penalize deviating lane heading [0,1]
                reward += -self.last_heading_deviation/math.pi


                #Penalize distance from center of the lane
                closest_waypoint_in_lane = map_.get_waypoint(hero_location, lane_type=carla.LaneType.Driving | carla.LaneType.Parking)
                lane_center_deviation = compute_distance(
                        closest_waypoint.transform.location,
                        closest_waypoint_in_lane.transform.location,
                    )
                
                reward += -lane_center_deviation/closest_waypoint_in_lane.lane_width


                if np.dot(hero_heading, wp_heading) < 0:
                    # Car is in the wrong direction
                    reward += -0.5

                else:
                    if abs(math.sin(angle)) > 0.4:
                        if self.last_action == None:
                            self.last_action = carla.VehicleControl()

                        if self.last_action.steer * math.sin(angle) >= 0:
                            reward -= 0.05
            else:
                self.last_heading_deviation = 0


            reaction_distance = np.inf

            #Nearest traffic Light Distance
            front_traffic_lights = hero.get_traffic_light()
            if front_traffic_lights!=None:
                reaction_distance = compute_distance(front_traffic_lights.get_location(), hero_location)

            #Nearest vehicle in fov
            target_location = get_target_distance()
            for veh in core.npc_vehicles: # without the hero, which is always at distance 0
                veh_location = veh.get_location()
                distance_a = compute_distance(veh_location, hero_location)
                distance_b = compute_distance(veh_location, target_location)
                if distance_a<max_reactive_distance and distance_b<max_reactive_distance:
                    reaction_distance = min((reaction_distance,distance_a))
            
            optimal_speed = compute_optimal_speed(reaction_distance)

            #Penalize optimal velocity deviation 
            reward += -abs(hero_velocity-optimal_speed)/max_speed+1


        if self.done_falling:
            reward += -40
        if self.done_time_idle:
            print("Done idle")
            reward += -100
        if self.done_time_episode:
            print("Done max time")
            reward += 100
        if self.collision:
            print("Collision")
            reward += -100

        return reward
