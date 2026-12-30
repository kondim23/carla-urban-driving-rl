#!/usr/bin/env python

import os

import yaml
from gymnasium.spaces import Dict

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core import COMPONENT_LEARNER, COMPONENT_LEARNER_GROUP, COMPONENT_RL_MODULE
from ray.rllib.core.rl_module.rl_module import RLModule, RLModuleSpec
from ray.rllib.policy.sample_batch import DEFAULT_POLICY_ID

from rllib_integration.carla_env import CarlaEnv
from rllib_integration.helper import join_dicts

from ppo_implementation.ppo_callbacks import PPOCallbacks
from ppo_implementation.ppo_env_runner import PPOEnvRunner
from ppo_implementation.ppo_experiment import PPOExperiment
from ppo_implementation.ppo_model import PPOModel
from ppo_implementation.ppo_pictures import StackPictures
from ppo_implementation.ppo_trainer import CustomPPOLearner


def load_settings(path):
    """
    Reads a .yaml configuration file. If it has a 'base' entry, that file (from the same folder) is
    read first and the current one only replaces the values that it contains.
    """
    with open(path) as f:
        settings = yaml.safe_load(f)

    base = settings.pop("base", None)
    if base is not None:
        settings = join_dicts(load_settings(os.path.join(os.path.dirname(path), base)), settings)

    # Set the experiment so that it is passed to the environment
    experiment = settings["env_config"]["experiment"]
    experiment["type"] = PPOExperiment

    # The environment and the network have to agree about the images
    settings["model"]["num_frames"] = experiment["others"]["framestack"]
    experiment["others"]["pack_images"] = settings["model"].get("class_layers", False)

    # A mirror also changes the places of the cameras on the left and on the right
    if settings["model"].get("mirror_loss") or settings["model"].get("mirror_right"):
        cameras = [name for name, sensor in experiment["hero"]["sensors"].items()
                   if sensor["type"].startswith("sensor.camera")][::-1]
        settings["model"]["mirror_cameras"] = [cameras.index(
            name.replace("left", "right") if "left" in name else name.replace("right", "left")) for name in cameras]

    # The cameras only draw at the last tick of each decision. The time is a little shorter than these
    # ticks, because with exactly the same time, rounding makes the second image one tick late
    ticks = experiment["others"].get("ticks_per_decision", 1)
    if ticks > 1:
        for sensor in experiment["hero"]["sensors"].values():
            if sensor["type"].startswith("sensor.camera"):
                sensor["sensor_tick"] = ticks * settings["env_config"]["carla"]["timestep"] - 0.00001
    return settings


def build_config(settings):
    """Creates the RLlib configuration. Each section of the file is one group of RLlib settings"""
    num_frames = settings["model"]["num_frames"]
    return (
        PPOConfig()
        .framework("torch")
        .environment(CarlaEnv, env_config=settings["env_config"], **settings["environment"])
        .env_runners(
            env_runner_cls=PPOEnvRunner,
            episode_lookback_horizon=max(1, num_frames - 1),
            env_to_module_connector=lambda env, spaces, device: StackPictures(num_frames=num_frames),
            **settings["env_runners"])
        .learners(
            learner_class=CustomPPOLearner,
            learner_connector=lambda obs_space, action_space: StackPictures(num_frames=num_frames, for_update=True),
            **settings["learners"])
        .debugging(**settings.get("debugging", {}))  # for example the seed
        .training(**settings["training"])
        .rl_module(rl_module_spec=RLModuleSpec(module_class=PPOModel, model_config=settings["model"]))
        .callbacks(PPOCallbacks)
    )


def load_network(checkpoint, settings):
    """
    Loads only the network from a checkpoint or a network folder (see ppo_local_run.py), after checking
    that it fits the current settings
    """
    checkpoint = os.path.abspath(checkpoint)
    path = os.path.join(checkpoint, COMPONENT_LEARNER_GROUP, COMPONENT_LEARNER, COMPONENT_RL_MODULE, DEFAULT_POLICY_ID)
    try:
        network = RLModule.from_checkpoint(path if os.path.isdir(path) else checkpoint)
    except KeyError as error:
        raise ValueError(
            "This checkpoint does not have the network setting {}, so it cannot be loaded. "
            "Start a new training.".format(error)) from error

    experiment = PPOExperiment(settings["env_config"]["experiment"])
    if network.action_space != experiment.get_action_space():
        raise ValueError(
            "This checkpoint was trained with other pedals: {} actions, but the current settings use {}. "
            "Check 'pedals' in the settings.".format(
                network.action_space.shape[0], experiment.get_action_space().shape[0]))

    expected = experiment.get_observation_space()
    # A network without the inputs for lane changes, the next turn, the line or the wheel also fits, see ppo_model.py
    if isinstance(expected, Dict):
        missing = {"lane_change", "next_turn", "line", "wheel", "line_target"} - set(getattr(network.observation_space, "spaces", {}))
        expected = Dict({name: space for name, space in expected.spaces.items() if name not in missing})
    if network.observation_space != expected:
        raise ValueError(
            "This checkpoint was trained with the input {}, but the current settings give {}. "
            "Start a new training.".format(network.observation_space, expected))
    return network
