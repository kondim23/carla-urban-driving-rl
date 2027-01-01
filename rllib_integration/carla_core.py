#!/usr/bin/env python

import math
import os
import random
import signal
import subprocess
import time
import psutil
import logging

import carla

from rllib_integration.sensors.sensor_interface import SensorInterface
from rllib_integration.sensors.factory import SensorFactory
from rllib_integration.helper import join_dicts
from rllib_integration.dynamic_weather import Weather
from ppo_implementation.ppo_lane_change import FARTHEST_START, FIRST_NEAREST_START, FIRST_SIGNAL, ROOM, SignalStarts
from ppo_implementation.ppo_lane_starts import EDGE_SPEED, LaneStarts
from ppo_implementation.ppo_navigator import HALF_CAR
from ppo_implementation.ppo_turn_drives import CAR_LENGTH, SPEED as TURN_SPEED, TurnDrives
from ppo_implementation.ppo_turn_starts import TurnStarts

IS_WINDOWS = os.name == "nt"
KERB_HEIGHT = 0.1  # m

BASE_CORE_CONFIG = {
    "host": "localhost",  # Client host
    "timeout": 10.0,  # Timeout of the client
    "timestep": 0.05,  # Time step of the simulation
    "retries_on_error": 10,  # Number of tries to connect to the client
    "resolution_x": 600,  # Width of the server spectator camera
    "resolution_y": 600,  # Height of the server spectator camera
    "quality_level": "Low",  # Quality level of the simulation. Can be 'Low', 'High', 'Epic'
    "enable_map_assets": False,  # enable / disable all town assets except for the road
    "enable_rendering": True,  # enable / disable camera images
    "show_display": False  # Whether or not the server will be displayed
}


def is_used(port):
    """Checks whether or not a port is used"""
    return port in [conn.laddr.port for conn in psutil.net_connections()]

def kill_started_servers_windows():
    """
    Kill the CARLA servers that were started by this program.
    Ray starts the servers from its own worker processes, so they are recognised by their folder,
    their port argument and by being newer than this process.
    """
    carla_root = os.path.normcase(os.path.abspath(os.environ["CARLA_ROOT"])) + os.sep
    program_start = psutil.Process().create_time()

    for process in psutil.process_iter():
        try:
            if ("carla" in process.name().lower()
                    and process.create_time() >= program_start
                    and os.path.normcase(process.exe()).startswith(carla_root)
                    and any("--carla-rpc-port=" in arg for arg in process.cmdline())):
                process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

def kill_all_servers():
    """Kill all PIDs that start with Carla (on Windows, only the servers started by this program)"""
    if IS_WINDOWS:
        kill_started_servers_windows()
        return

    processes = [p for p in psutil.process_iter() if "carla" in p.name().lower()]
    for process in processes:
        os.kill(process.pid, signal.SIGKILL)


class CarlaCore:
    """
    Class responsible of handling all the different CARLA functionalities, such as server-client connecting,
    actor spawning and getting the sensors data.
    """
    def __init__(self, config={}):
        """Initialize the server and client"""
        self.client = None
        self.world = None
        self.map = None
        self.hero = None
        self.spectator = None
        self.npc_vehicles = []
        self.num_starts = 0
        self.lane_ticks = {True: 0.0, False: 0.0}  # driven after starts without and with a lane to the left
        self.no_left_lane = None  # the kind of the present start
        self.experiment_config = None
        self.town = None
        self.town_ticks = 0  # driven since the town was loaded
        self.traffic_manager = None
        self.turn_starts = None
        self.lane_starts = None
        self.signal_starts = None
        self.turn_drives = None
        self.rounds = 0  # of the training until now, see ppo_local_run.py
        self.turn = None  # of this drive, planned by ppo_navigator.py. Only for 'turn_line'
        self.edge_side = "left"  # of the last start near the line
        self.kind = None  # of this drive, only with 'drive_mix'
        self.kind_ticks = {}  # driven with each kind
        self.dynamic_weather = False
        self.elapsed_time = 0.0
        self.speed_factor = 1.0
        self.update_freq = 0.1 / self.speed_factor
        self.config = join_dicts(BASE_CORE_CONFIG, config)
        self.sensor_interface = SensorInterface()

        self.init_server()
        self.connect_client()

    def init_server(self):
        """Start a server on a random port"""
        self.server_port = random.randint(15000, 32000)

        # Ray tends to start all processes simultaneously. Use random delays to avoid problems
        time.sleep(random.uniform(0, 1))

        uses_server_port = is_used(self.server_port)
        uses_stream_port = is_used(self.server_port + 1)
        while uses_server_port and uses_stream_port:
            if uses_server_port:
                print("Is using the server port: " + self.server_port)
            if uses_stream_port:
                print("Is using the streaming port: " + str(self.server_port+1))
            self.server_port += 2
            uses_server_port = is_used(self.server_port)
            uses_stream_port = is_used(self.server_port+1)

        if IS_WINDOWS:
            self.start_server_windows()
            return

        if self.config["show_display"]:
            server_command = [
                "{}/CarlaUE4.sh".format(os.environ["CARLA_ROOT"]),
                "-windowed",
                "-ResX={}".format(self.config["resolution_x"]),
                "-ResY={}".format(self.config["resolution_y"]),
            ]
        else:
            server_command = [
                "DISPLAY= ",
                "{}/CarlaUE4.sh".format(os.environ["CARLA_ROOT"]),
                "-opengl"  # no-display isn't supported for Unreal 4.24 with vulkan
            ]

        server_command += [
            "--carla-rpc-port={}".format(self.server_port),
            "-quality-level={}".format(self.config["quality_level"])
        ]

        server_command_text = " ".join(map(str, server_command))
        print(server_command_text)
        server_process = subprocess.Popen(
            server_command_text,
            shell=True,
            preexec_fn=os.setsid,
            stdout=open(os.devnull, "w"),
        )

    def start_server_windows(self):
        """Start the Windows version of the server"""
        server_command = [os.path.join(os.environ["CARLA_ROOT"], "CarlaUE4.exe")]

        if self.config["show_display"]:
            server_command += [
                "-windowed",
                "-ResX={}".format(self.config["resolution_x"]),
                "-ResY={}".format(self.config["resolution_y"]),
            ]
        else:
            server_command += ["-RenderOffScreen"]

        server_command += [
            "--carla-rpc-port={}".format(self.server_port),
            "-quality-level={}".format(self.config["quality_level"])
        ]

        print(" ".join(server_command))
        subprocess.Popen(server_command, stdout=subprocess.DEVNULL)

        # A client that connects too early waits for its whole timeout, so wait for the port first
        for _ in range(120):
            if is_used(self.server_port):
                break
            time.sleep(1)

    def connect_client(self):
        """Connect to the client"""

        for i in range(self.config["retries_on_error"]):
            try:
                self.client = carla.Client(self.config["host"], self.server_port)
                self.client.set_timeout(self.config["timeout"])
                self.world = self.client.get_world()

                settings = self.world.get_settings()
                settings.no_rendering_mode = not self.config["enable_rendering"]
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = self.config["timestep"]
                self.world.apply_settings(settings)
                self.world.tick()

                return

            except Exception as e:
                print(" Waiting for server to be ready: {}, attempt {} of {}".format(e, i + 1, self.config["retries_on_error"]))
                time.sleep(3)

        raise Exception("Cannot connect to server. Try increasing 'timeout' or 'retries_on_error' at the carla configuration")

    def setup_experiment(self, experiment_config):
        """Initialize the hero and sensors"""
        if self.signal_starts is None:  # it stays the same in the next town
            random_start = experiment_config["hero"].get("random_start") or {}
            self.signal_starts = SignalStarts(
                random_start.get("signal_starts_from", FIRST_NEAREST_START),
                random_start.get("signal_starts_to", FARTHEST_START))

        # Loading a town is slow, so it is skipped when the server has just opened the right one
        self.experiment_config = experiment_config
        self.town = town = self.choose_town(experiment_config["town"])
        self.town_ticks = 0
        if self.world.get_map().name.split("/")[-1] != town or not self.config["enable_map_assets"]:
            self.world = self.client.load_world(
                map_name = town,
                reset_settings = False,
                map_layers = carla.MapLayer.All if self.config["enable_map_assets"] else carla.MapLayer.NONE)

        self.map = self.world.get_map()
        self.spectator = None
        self.turn_starts = None  # of this map, see reset_hero()
        self.turn_drives = None
        self.lane_starts = None

        # Choose the weather of the simulation

        if experiment_config["weather"]=="dynamic":
            self.dynamic_weather = True
            self.weather = Weather(self.world.get_weather())
        else:
            weather = getattr(carla.WeatherParameters, experiment_config["weather"])
            self.world.set_weather(weather)

        self.tm_port = self.server_port // 10 + self.server_port % 10
        while is_used(self.tm_port):
            print("Traffic manager's port " + str(self.tm_port) + " is already being used. Checking the next one")
            self.tm_port += 1
        print("Traffic manager connected to port " + str(self.tm_port))

        self.traffic_manager = self.client.get_trafficmanager(self.tm_port)
        self.traffic_manager.set_hybrid_physics_mode(experiment_config["background_activity"]["tm_hybrid_mode"])
        seed = experiment_config["background_activity"]["seed"]
        if seed is not None:
            self.traffic_manager.set_random_device_seed(seed)

        if experiment_config["background_activity"]["green_lights"]:
            self.set_green_lights()

        # Spawn the background activity
        self.spawn_npcs(
            experiment_config["background_activity"]["n_vehicles"],
            experiment_config["background_activity"]["n_walkers"],
        )


    def choose_town(self, towns):
        """A random town at the start, and then the next one of the list"""
        if self.town in towns:
            return towns[(towns.index(self.town) + 1) % len(towns)]
        return random.choice(towns)

    def change_town(self):
        """Loads the next town when the car has driven long enough in this one. Only between two episodes"""
        seconds = self.experiment_config.get("change_town_seconds")
        if (not seconds or len(self.experiment_config["town"]) < 2
                or self.town_ticks * self.config["timestep"] < seconds):
            return
        if self.hero is not None:
            self.hero.destroy()
            self.hero = None
        if self.traffic_manager is not None:  # the client crashes if it still runs while a town is loaded
            self.traffic_manager.shut_down()
            self.traffic_manager = None
        self.world.tick()
        self.setup_experiment(self.experiment_config)
        print("Changed the town: " + self.town)
        self.world.tick()

    def set_green_lights(self):
        """All traffic lights turn green and stay green"""
        for light in self.world.get_actors().filter("traffic.traffic_light*"):
            light.set_state(carla.TrafficLightState.Green)
            light.freeze(True)

    @staticmethod
    def shift_start(transform, settings, size=1.0):
        """Moves a start point sideways and turns it. 'size', from 0 to 1, limits both"""
        side = random.uniform(-1, 1) * settings["max_side"] * size
        angle = random.uniform(-1, 1) * settings["max_angle"] * size
        right = transform.get_right_vector()
        location = transform.location + carla.Location(right.x * side, right.y * side, 0.2)
        rotation = carla.Rotation(
            transform.rotation.pitch, transform.rotation.yaw + angle, transform.rotation.roll)
        return carla.Transform(location, rotation)

    def has_space(self, transform, start):
        """Whether the ground is as high as at the start point, and the way back to the lane is free"""
        ground = self.world.ground_projection(transform.location + carla.Location(z=1.0), 5.0)
        lane = self.world.ground_projection(start.location + carla.Location(z=1.0), 5.0)
        if ground is None or lane is None or abs(ground.location.z - lane.location.z) > 0.3:
            return False
        eye = ground.location + carla.Location(z=0.8)
        forward = start.get_forward_vector()
        for target in (eye + 7 * transform.get_forward_vector(),
                       lane.location + carla.Location(forward.x * 10, forward.y * 10, 0.8)):
            way = target - eye
            length = math.sqrt(way.x ** 2 + way.y ** 2 + way.z ** 2)
            direction = carla.Vector3D(way.x / length, way.y / length, way.z / length)
            if self.world.project_point(eye, direction, length) is not None:
                return False
        return True

    def has_no_left_lane(self, transform):
        """Whether there is no other lane with the same direction to the left of this point"""
        lane = self.map.get_waypoint(transform.location)
        left = lane.get_left_lane()
        return left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * lane.lane_id < 0

    def choose_lane_kind(self):
        """
        The kind of lane with less driving time so far: True without a lane to its left, False with one.
        Drives count less as they get older, by 2% for each new start.
        """
        self.lane_ticks = {kind: 0.98 * ticks for kind, ticks in self.lane_ticks.items()}
        total = sum(self.lane_ticks.values())
        if total:
            print("Time after starts with a lane to the left: {:.0f}%".format(100 * self.lane_ticks[False] / total))
        return min(random.sample([True, False], 2), key=self.lane_ticks.get)

    def choose_kind(self, shares):
        """
        The kind of the next drive, with 'drive_mix': "follow", "change" (a lane change on a signal) or "junction". 'shares'
        are the ones of the driving time, because a drive at a junction is shorter: the one that is missing most is next
        """
        unknown = set(shares) - {"follow", "change", "junction"}
        if unknown or min(shares.values()) <= 0:
            raise ValueError("'drive_mix' needs shares above 0 for follow, change and junction: {}".format(shares))
        for kind in shares:
            self.kind_ticks.setdefault(kind, 0)
        self.kind = min(random.sample(sorted(shares), len(shares)), key=lambda kind: self.kind_ticks[kind] / shares[kind])
        return self.kind

    def spawn_hero(self, start, settings):
        """
        Spawns the car at the start point. With 'random_start', a part of the starts is next to the lane
        or badly turned, so that the agent learns to come back. The errors grow with the episodes.
        """
        self.start_location = start.location
        self.is_shifted_start = False
        if settings:
            self.num_starts += 1
            if random.random() < settings["probability"]:
                size = min(1.0, 0.3 + 0.7 * self.num_starts / settings["grow_episodes"])
                for _ in range(5):
                    shifted = self.shift_start(start, settings, size)
                    if self.has_space(shifted, start):
                        hero = self.world.try_spawn_actor(self.hero_blueprints, shifted)
                        if hero is not None:
                            self.is_shifted_start = True
                            if random.random() < 0.3:
                                speed = random.uniform(0, settings["max_speed"]) * size / 3.6
                                hero.set_target_velocity(speed * shifted.get_forward_vector())
                            return hero
        return self.world.try_spawn_actor(self.hero_blueprints, start)

    def spawn_with_signal(self, settings):
        """A start in the middle of a lane change, see ppo_lane_change.py. None if there is no space"""
        side = self.signal_starts.choose_side()
        for _ in range(10):
            start = self.signal_starts.choose_start(self.lane_starts, self.map, side)
            if start is None:
                return None
            moved = self.signal_starts.get_start(start, side)
            hero = self.world.try_spawn_actor(self.hero_blueprints, moved) if self.has_space(moved, start) else None
            if hero is not None:
                hero.set_target_velocity(random.uniform(0, settings["max_speed"]) / 3.6 * moved.get_forward_vector())
                self.start_location, self.is_shifted_start = start.location, True
                self.signal_starts.side = side
                self.no_left_lane = self.has_no_left_lane(start)
                return hero
        return None

    def spawn_for_turn(self, settings):
        """A start for one turn, see ppo_turn_drives.py. None without space"""
        if self.turn_drives is None:
            self.turn_drives = TurnDrives(self.map, **settings)
        for _ in range(10):
            choice = self.turn_drives.choose(self.rounds)
            if choice is None:
                continue  # no turns to this side
            turn, place = choice
            start = self.get_turn_start(turn, place)
            hero = self.world.try_spawn_actor(self.hero_blueprints, start)
            if hero is not None:
                hero.set_target_velocity(random.uniform(*TURN_SPEED) / 3.6 * start.get_forward_vector())
                self.start_location, self.is_shifted_start = start.location, True
                self.turn, self.no_left_lane = turn, None
                print("Hero spawned! Turn: {}, {:.0f} m from the junction".format(turn.side, place))
                return hero
        return None

    def get_turn_start(self, turn, place):
        """With 'wide_starts' one of them, if the car fits there. Else a start near the line"""
        if self.turn_drives.wide_starts is not None:
            for _ in range(30):
                start = self.turn_drives.get_wide_start(turn, place)
                if start is not None and self.has_level_ground(start):
                    return start
            print("No space for a wide start")
        return self.turn_drives.get_start(turn, place)

    def has_level_ground(self, transform):
        """Whether the ground under the corners of the car is as high as the road of the map: no kerb and no traffic island"""
        forward, right = transform.get_forward_vector(), transform.get_right_vector()
        for along, side in ((a, b) for a in (-CAR_LENGTH / 2, CAR_LENGTH / 2) for b in (-HALF_CAR, HALF_CAR)):
            corner = transform.location + carla.Location(
                forward.x * along + right.x * side, forward.y * along + right.y * side, 1.0)
            ground = self.world.ground_projection(corner, 5.0)
            if ground is None or abs(ground.location.z - self.map.get_waypoint(corner).transform.location.z) > KERB_HEIGHT:
                return False
        return True

    def spawn_at_edge(self):
        """A start near the line of its lane, as after a lane change, left and right in turns. None without space"""
        self.edge_side = "left" if self.edge_side == "right" else "right"
        for _ in range(10):
            start = self.lane_starts.choose_at_edge(self.map, self.edge_side)
            if start is None:
                return None
            moved = self.lane_starts.move_to_edge(start, self.edge_side)
            hero = self.world.try_spawn_actor(self.hero_blueprints, moved) if self.has_space(moved, start) else None
            if hero is not None:
                hero.set_target_velocity(random.uniform(*EDGE_SPEED) / 3.6 * moved.get_forward_vector())
                self.start_location, self.is_shifted_start = start.location, True
                self.no_left_lane = self.has_no_left_lane(start)
                return hero
        return None

    def reset_hero(self, hero_config):
        """This function resets / spawns the hero vehicle and its sensors"""

        # Part 1: destroy all sensors (if necessary)
        self.sensor_interface.destroy()

        self.world.tick()
        self.change_town()

        # Part 2: Spawn the ego vehicle
        user_spawn_points = hero_config["spawn_points"]
        if user_spawn_points:
            spawn_points = []
            for transform in user_spawn_points:

                transform = [float(x) for x in transform.split(",")]
                if len(transform) == 3:
                    location = carla.Location(
                        transform[0], transform[1], transform[2]
                    )
                    waypoint = self.map.get_waypoint(location)
                    waypoint = waypoint.previous(random.uniform(0, 5))[0]
                    transform = carla.Transform(
                        location, waypoint.transform.rotation
                    )
                else:
                    assert len(transform) == 6
                    transform = carla.Transform(
                        carla.Location(transform[0], transform[1], transform[2]),
                        carla.Rotation(transform[4], transform[5], transform[3])
                    )
                spawn_points.append(transform)
        else:
            spawn_points = self.map.get_spawn_points()

        self.hero_blueprints = self.world.get_blueprint_library().find(hero_config['blueprint'])
        self.hero_blueprints.set_attribute("role_name", "hero")

        # If already spawned, destroy it
        if self.hero is not None:
            self.hero.destroy()
            self.hero = None

        self.signal_starts.count_last()
        self.signal_starts.clear()
        self.turn = None
        random.shuffle(spawn_points)
        random_start = hero_config.get("random_start") or {}
        if random_start.get("drive_mix"):
            kind = self.choose_kind(random_start["drive_mix"])
            if kind != "junction":
                random_start = {**random_start, "turn_drives": None, "signal_share": float(kind == "change")}
            if kind == "change":  # these starts have no signal
                random_start = {**random_start, "edge_starts": 0.0, "bend_starts": 0.0}
        before_bend = False
        if random.random() < random_start.get("right_lane_starts", 0.0):
            spawn_points.sort(key=self.has_no_left_lane)  # False comes first. The rest stays shuffled
        if random_start.get("equal_lane_time", False):
            kind = self.choose_lane_kind()
            spawn_points.sort(key=lambda transform: self.has_no_left_lane(transform) != kind)
            if random_start.get("lane_starts", False):
                if self.lane_starts is None:
                    self.lane_starts = LaneStarts(self.map, wide_share=random_start.get("wide_road_starts"))
                starts = [self.lane_starts.choose(kind) for _ in range(10)]  # the next one if there is no space
                spawn_points = [start for start in starts if start is not None] or spawn_points
                if random.random() < random_start.get("bend_starts", 0.0):
                    starts = [self.lane_starts.choose_before_bend(kind) for _ in range(10)]
                    before_bend = starts[0] is not None
                    spawn_points = starts if before_bend else spawn_points
        if random.random() < random_start.get("turn_starts", 0.0):
            if self.turn_starts is None:
                self.turn_starts = TurnStarts(self.map)
            start = self.turn_starts.choose()
            if start is not None:
                spawn_points.insert(0, start)
        if random_start.get("turn_drives") is not None:
            self.hero = self.spawn_for_turn(random_start["turn_drives"])
            spawn_points = [] if self.hero is not None else spawn_points
        if self.hero is None and not before_bend and random_start.get("edge_starts") and random.random() < random_start["edge_starts"]:
            self.hero = self.spawn_at_edge()
            if self.hero is not None:
                print("Hero spawned! Near the line on the " + self.edge_side)
                spawn_points = []
        if self.hero is None and random.random() < random_start.get("signal_starts", 0.0):
            self.hero = self.spawn_with_signal(random_start)
            if self.hero is not None:
                print("Hero spawned! Signal: " + self.signal_starts.side)
                spawn_points = []
        later_signal = 1.0 if random_start.get("always_signal", False) else random_start.get("signal_share", 0.0)
        if self.hero is None and not before_bend and random.random() < later_signal:
            side = self.signal_starts.choose_side()
            starts = [self.signal_starts.choose_start(self.lane_starts, self.map, side, ROOM + FIRST_SIGNAL + 5)
                      for _ in range(10)]
            starts = [start for start in starts if start is not None]
            if starts:
                spawn_points, self.signal_starts.later_side = starts, side
        for i in range(0,len(spawn_points)):
            next_spawn_point = spawn_points[i % len(spawn_points)]
            self.hero = self.spawn_hero(next_spawn_point, hero_config.get("random_start"))
            if self.hero is not None:
                self.no_left_lane = self.has_no_left_lane(next_spawn_point)
                print("Hero spawned!" + " Before a sharp bend" * before_bend)
                break
            else:
                print("Could not spawn hero, changing spawn point")

        if self.hero is None:
            print("We ran out of spawn points")
            return

        self.world.tick()

        # Part 3: Spawn the new sensors
        for name, attributes in hero_config["sensors"].items():
            sensor = SensorFactory.spawn(name, attributes, self.sensor_interface, self.hero)

        # Not needed anymore. This tick will happen when calling CarlaCore.tick()
        # self.world.tick()

        return self.hero

    def spawn_npcs(self, n_vehicles, n_walkers):
        """Spawns vehicles and walkers, also setting up the Traffic Manager and its parameters"""


        SpawnActor = carla.command.SpawnActor
        SetAutopilot = carla.command.SetAutopilot
        FutureActor = carla.command.FutureActor

        # Spawn vehicles
        spawn_points = self.world.get_map().get_spawn_points()
        n_spawn_points = len(spawn_points)

        if n_vehicles < n_spawn_points:
            random.shuffle(spawn_points)
        elif n_vehicles > n_spawn_points:
            logging.warning("{} vehicles were requested, but there were only {} available spawn points"
                            .format(n_vehicles, n_spawn_points))
            n_vehicles = n_spawn_points

        v_batch = []
        v_blueprints = self.world.get_blueprint_library().filter("vehicle.*")

        for n, transform in enumerate(spawn_points):
            if n >= n_vehicles:
                break
            v_blueprint = random.choice(v_blueprints)
            if v_blueprint.has_attribute('color'):
                color = random.choice(v_blueprint.get_attribute('color').recommended_values)
                v_blueprint.set_attribute('color', color)
            v_blueprint.set_attribute('role_name', 'autopilot')

            transform.location.z += 1
            v_batch.append(SpawnActor(v_blueprint, transform)
                           .then(SetAutopilot(FutureActor, True, self.tm_port)))

        results = self.client.apply_batch_sync(v_batch, True)
        if len(results) < n_vehicles:
            logging.warning("{} vehicles were requested but could only spawn {}"
                            .format(n_vehicles, len(results)))
        vehicles_id_list = [r.actor_id for r in results if not r.error]

        # Spawn the walkers
        spawn_locations = [self.world.get_random_location_from_navigation() for i in range(n_walkers)]

        w_batch = []
        w_blueprints = self.world.get_blueprint_library().filter("walker.pedestrian.*")

        for spawn_location in spawn_locations:
            w_blueprint = random.choice(w_blueprints)
            if w_blueprint.has_attribute('is_invincible'):
                w_blueprint.set_attribute('is_invincible', 'false')
            w_batch.append(SpawnActor(w_blueprint, carla.Transform(spawn_location)))

        results = self.client.apply_batch_sync(w_batch, True)
        if len(results) < n_walkers:
            logging.warning("Could only spawn {} out of the {} requested walkers."
                            .format(len(results), n_walkers))
        walkers_id_list = [r.actor_id for r in results if not r.error]

        # Spawn the walker controllers
        wc_batch = []
        wc_blueprint = self.world.get_blueprint_library().find('controller.ai.walker')

        for walker_id in walkers_id_list:
            wc_batch.append(SpawnActor(wc_blueprint, carla.Transform(), walker_id))

        results = self.client.apply_batch_sync(wc_batch, True)
        if len(results) < len(walkers_id_list):
            logging.warning("Only {} out of {} controllers could be created. Some walkers might be stopped"
                            .format(len(results), n_walkers))
        controllers_id_list = [r.actor_id for r in results if not r.error]

        self.world.tick()

        for controller in self.world.get_actors(controllers_id_list):
            controller.start()
            controller.go_to_location(self.world.get_random_location_from_navigation())

        self.world.tick()
        self.actors = self.world.get_actors(vehicles_id_list + walkers_id_list + controllers_id_list)
        self.npc_vehicles = list(self.world.get_actors(vehicles_id_list)) if vehicles_id_list else []

    def tick(self, control, meanwhile=None, has_images=True):
        """
        Performs one tick of the simulation, moving all actors, and getting the sensor data.
        The images arrive later than the new positions, so 'meanwhile' is called before waiting for them.
        """

        # Move hero vehicle
        if control is not None:
            self.apply_hero_control(control)

        # Tick once the simulation
        frame = self.world.tick()
        self.town_ticks += 1
        if self.kind is not None:
            self.kind_ticks[self.kind] += 1
        if self.no_left_lane is not None:
            self.lane_ticks[self.no_left_lane] += 1

        # Move the spectator
        if self.config["enable_rendering"] and self.config["show_display"]:
            self.set_spectator_camera_view()

        if self.dynamic_weather:
            self.elapsed_time += self.world.get_snapshot().timestamp.delta_seconds
            if self.elapsed_time > self.update_freq:
                self.weather.tick(self.speed_factor * self.elapsed_time)
                self.world.set_weather(self.weather.weather)
                self.elapsed_time = 0.0

        if meanwhile is not None:
            meanwhile()

        # Return the new sensor data
        return self.get_sensor_data(frame, has_images)

    def set_spectator_camera_view(self):
        """This positions the spectator as a 3rd person view of the hero vehicle"""
        transform = self.hero.get_transform()

        # Get the camera position
        server_view_x = transform.location.x - 5 * transform.get_forward_vector().x
        server_view_y = transform.location.y - 5 * transform.get_forward_vector().y
        server_view_z = transform.location.z + 3

        # Get the camera orientation
        server_view_roll = transform.rotation.roll
        server_view_yaw = transform.rotation.yaw
        server_view_pitch = transform.rotation.pitch

        # Get the spectator and place it on the desired position
        if self.spectator is None:
            self.spectator = self.world.get_spectator()
        self.spectator.set_transform(
            carla.Transform(
                carla.Location(x=server_view_x, y=server_view_y, z=server_view_z),
                carla.Rotation(pitch=server_view_pitch,yaw=server_view_yaw,roll=server_view_roll),
            )
        )

    def apply_hero_control(self, control):
        """Applies the control calcualted at the experiment to the hero"""
        self.hero.apply_control(control)

    def get_sensor_data(self, frame, has_images=True):
        """Returns the data sent by the different sensors at this tick"""
        sensor_data = self.sensor_interface.get_data(frame, has_images)
        return sensor_data
