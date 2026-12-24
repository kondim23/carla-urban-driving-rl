#!/usr/bin/env python

import os

import yaml

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core import COMPONENT_LEARNER, COMPONENT_LEARNER_GROUP, COMPONENT_RL_MODULE
from ray.rllib.core.rl_module.rl_module import RLModule, RLModuleSpec
from ray.rllib.policy.sample_batch import DEFAULT_POLICY_ID

from rllib_integration.carla_env import CarlaEnv
from rllib_integration.helper import join_dicts

from ppo_implementation.ppo_callbacks import PPOCallbacks
from ppo_implementation.ppo_experiment import PPOExperiment
from ppo_implementation.ppo_model import PPOModel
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
    settings["env_config"]["experiment"]["type"] = PPOExperiment
    return settings


def build_config(settings):
    """Creates the RLlib configuration. Each section of the file is one group of RLlib settings"""
    return (
        PPOConfig()
        .framework("torch")
        .environment(CarlaEnv, env_config=settings["env_config"], **settings["environment"])
        .env_runners(**settings["env_runners"])
        .learners(learner_class=CustomPPOLearner, **settings["learners"])
        .debugging(**settings.get("debugging", {}))  # for example the seed
        .training(**settings["training"])
        .rl_module(rl_module_spec=RLModuleSpec(module_class=PPOModel, model_config=settings["model"]))
        .callbacks(PPOCallbacks)
    )


def load_network(checkpoint, settings):
    """Loads only the network from a checkpoint, after checking that it fits the current settings"""
    network = RLModule.from_checkpoint(os.path.join(
        os.path.abspath(checkpoint), COMPONENT_LEARNER_GROUP, COMPONENT_LEARNER,
        COMPONENT_RL_MODULE, DEFAULT_POLICY_ID))

    experiment = PPOExperiment(settings["env_config"]["experiment"])
    if network.action_space != experiment.get_action_space():
        raise ValueError(
            "This checkpoint was trained with other pedals: {} actions, but the current settings use {}. "
            "Check 'pedals' in the settings.".format(
                network.action_space.shape[0], experiment.get_action_space().shape[0]))

    expected = experiment.get_observation_space()
    if network.observation_space != expected:
        raise ValueError(
            "This checkpoint was trained with the input {}, but the current settings give {}. "
            "Start a new training.".format(network.observation_space, expected))
    return network
