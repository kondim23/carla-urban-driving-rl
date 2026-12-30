#!/usr/bin/env python

import carla
from rllib_integration.helper import join_dicts

BASE_EXPERIMENT_CONFIG = {
    "hero": {
        "blueprint": "vehicle.lincoln.mkz_2017",
        "sensors": {  # Go to sensors/factory.py to check all the available sensors
            # "sensor_name1": {
            #     "type": blueprint,
            #     "attribute1": attribute_value1,
            #     "attribute2": attribute_value2
            # }
            # "sensor_name2": {
            #     "type": blueprint,
            #     "attribute_name1": attribute_value1,
            #     "attribute_name2": attribute_value2
            # }
        },
        "spawn_points": [
            # "0,0,0,0,0,0",  # x,y,z,roll,pitch,yaw
        ]
    },
    "background_activity": {
        "n_vehicles": 0,
        "n_walkers": 0,
        "green_lights": False,  # all traffic lights stay green
        "tm_hybrid_mode": True,
        "seed": None
    },
    "town": "Town05_Opt",
    "weather": 'ClearNoon'
}

class BaseExperiment(object):
    def __init__(self, config):
        self.config = join_dicts(BASE_EXPERIMENT_CONFIG, config)

    def reset(self):
        """Called at the beginning and each time the simulation is reset"""
        pass

    def update(self, core):
        """Called after each tick, before the observation"""
        pass

    def is_truncated(self):
        """Returns whether the episode only ended because of its time limit"""
        return False

    def get_action_space(self):
        """Returns the action space"""
        raise NotImplementedError

    def get_observation_space(self):
        """Returns the observation space"""
        raise NotImplementedError

    def get_actions(self):
        """Returns the actions"""
        raise NotImplementedError

    def turn_wheel(self, control, seconds):
        """Called before each tick of a decision, to change the control while the car drives"""

    def compute_action(self, action):
        """Given the action, returns a carla.VehicleControl() which will be applied to the hero
        
        :param action: value outputted by the policy
        """
        raise NotImplementedError

    def get_observation(self, sensor_data):
        """Function to do all the post processing of observations (sensor data).

        :param sensor_data: dictionary {sensor_name: sensor_data}

        Should return a tuple or list with two items, the processed observations,
        as well as a variable with additional information about such observation.
        The information variable can be empty
        """
        return NotImplementedError

    def get_done_status(self, observation, core):
        """Returns whether or not the experiment has to end"""
        return NotImplementedError

    def compute_reward(self, observation, core):
        """Computes the reward"""
        return NotImplementedError
