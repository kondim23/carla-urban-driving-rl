#!/usr/bin/env python

import argparse
import time
from collections import deque

import numpy as np
import torch

from ray.rllib.core.columns import Columns

from rllib_integration.carla_env import CarlaEnv
from rllib_integration.carla_core import kill_all_servers

from ppo_implementation.ppo_settings import load_network, load_settings


def load_model(checkpoint, settings):
    """Loads only the network from a checkpoint of the training"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_network(checkpoint, settings).to(device).eval(), device


class LastPictures:
    """Adds the last pictures of a drive to the newest ones. At the start, the first one is repeated"""

    def __init__(self, num_frames):
        self.num_frames = num_frames

    def reset(self, obs):
        self.images = deque([self.get_image(obs)] * (self.num_frames - 1), maxlen=self.num_frames)
        return self.add(obs)

    def add(self, obs):
        self.images.append(self.get_image(obs))
        images = np.stack(self.images)
        return {**obs, "image": images} if isinstance(obs, dict) else images

    @staticmethod
    def get_image(obs):
        return obs["image"] if isinstance(obs, dict) else obs


def compute_action(model, device, obs, action_space):
    """Returns the action without exploration: the mean of each action, inside its limits"""
    def to_batch(value):
        return torch.from_numpy(value).unsqueeze(0).to(device)

    obs = {k: to_batch(v) for k, v in obs.items()} if isinstance(obs, dict) else to_batch(obs)
    batch = {Columns.OBS: obs}
    with torch.no_grad():
        output = model.forward_inference(batch)[Columns.ACTION_DIST_INPUTS]
    mean = output[0].chunk(2)[0].cpu().numpy()
    return np.clip(mean, action_space.low, action_space.high)


def main():

    argparser = argparse.ArgumentParser()
    argparser.add_argument("configuration_file",
                           help="Configuration file (*.yaml)")
    argparser.add_argument(
        "checkpoint",
        type=str,
        help="Checkpoint folder from which to roll out.")
    argparser.add_argument("--seconds",
                           metavar="S",
                           type=float,
                           default=None,
                           help="Stop after S seconds of driving (default: no limit)")

    args = argparser.parse_args()
    settings = load_settings(args.configuration_file)

    try:
        model, device = load_model(args.checkpoint, settings)

        # Initalize the CARLA environment
        env = CarlaEnv(settings["env_config"])
        pictures = LastPictures(settings["model"]["num_frames"])
        obs = pictures.reset(env.reset()[0])

        start, steps = time.time(), 0
        while args.seconds is None or time.time() - start < args.seconds:
            action = compute_action(model, device, obs, env.action_space)
            obs, _, terminated, truncated, _ = env.step(action)
            obs = pictures.add(obs)
            steps += 1

            if terminated or truncated:
                obs = pictures.reset(env.reset()[0])

        print("{} steps in {:.0f} seconds".format(steps, time.time() - start))

    except KeyboardInterrupt:
        print("\nshutdown by user")
    finally:
        kill_all_servers()

if __name__ == "__main__":

    main()
