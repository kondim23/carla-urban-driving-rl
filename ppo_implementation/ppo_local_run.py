#!/usr/bin/env python

"""
Training on one computer without Ray Tune. It needs one process less, and writes the same files as Tune:
result.json, progress.csv and the TensorBoard events. Each run of the program has its own folder.

  checkpoint_000012  everything that is needed to continue. Only the newest ones are kept
  network_000010     only the network that drives, every few iterations. For test drives
"""

import json
import os
import re
import shutil
import time

from ray.rllib.policy.sample_batch import DEFAULT_POLICY_ID
from ray.tune.logger import CSVLoggerCallback, JsonLoggerCallback, TBXLoggerCallback


class LocalRun:
    """The part of a Tune trial that the loggers of Tune use"""

    checkpoint = None  # nothing to download

    def __init__(self, path, config):
        self.local_path = path
        self.config = config
        self.evaluated_params = {}
        self.init_local_path()

    def init_local_path(self):
        os.makedirs(self.local_path, exist_ok=True)


def get_iteration(checkpoint):
    """The number of a checkpoint folder. They count from 0"""
    return int(re.search(r"_(\d+)$", os.path.basename(os.path.normpath(checkpoint))).group(1)) + 1


def get_kl_factor(checkpoint):
    """The KL factor of PPO after the iteration of a checkpoint, from the results of its training"""
    iteration = get_iteration(checkpoint)
    path = os.path.join(os.path.dirname(os.path.normpath(checkpoint)), "result.json")
    with open(path) as f:
        for line in f:
            result = json.loads(line)
            if result["training_iteration"] == iteration:
                return result["learners"][DEFAULT_POLICY_ID]["curr_kl_coeff"]
    raise ValueError("{} has no results of iteration {}".format(path, iteration))


def start_from(algorithm, network, kl_factor, extra_log_std=0.0, extra_turn_log_std=None):
    """
    A new training that starts with the weights of a trained network, for the policy and the value, and with
    its KL factor. The optimiser and the iterations start new. 'extra_log_std' makes the actions more random,
    and 'extra_turn_log_std' only the steering in left and in right turns.
    """
    learner = algorithm.learner_group._learner
    module = learner.module[DEFAULT_POLICY_ID].unwrapped()
    module.load_with_new_inputs(network)
    module.raise_randomness(extra_log_std)
    if extra_turn_log_std:
        module.raise_turn_randomness(extra_turn_log_std)
    learner.curr_kl_coeffs_per_module[DEFAULT_POLICY_ID].data.fill_(kl_factor)
    algorithm.env_runner_group.sync_weights(from_worker_or_learner_group=algorithm.learner_group, inference_only=True)
    print("Starts with a trained network. KL factor: {:.3f}, added to the log std: {:.3f}, of the steering in turns: {}".format(
        kl_factor, extra_log_std, extra_turn_log_std or 0), flush=True)


def tell_rounds(algorithm):
    """The start points can depend on the rounds of the training until now, see ppo_turn_drives.py"""
    rounds = algorithm.iteration

    def tell(runner):
        for env in runner.env.unwrapped.envs:
            env.unwrapped.core.rounds = rounds
    algorithm.env_runner_group.foreach_env_runner(tell)


def run_local(config, directory, checkpoint, stop, keep_checkpoints, network_frequency, start=None):
    """
    stop: the training ends when one of these results is reached, for example {"training_iteration": 25}
    start: optional arguments of 'start_from', for a new training
    """
    algorithm = config.build_algo()
    if checkpoint is not None:
        algorithm.restore_from_path(checkpoint)
        algorithm._iteration = get_iteration(checkpoint)  # goes on counting, as Tune does
    elif start is not None:
        start_from(algorithm, **start)

    path = os.path.join(directory, time.strftime("PPO_%Y-%m-%d_%H-%M-%S"))
    run = LocalRun(path, config.to_dict())
    loggers = [JsonLoggerCallback(), CSVLoggerCallback(), TBXLoggerCallback()]
    checkpoints = []

    try:
        for logger in loggers:
            logger.log_trial_start(run)

        while True:
            tell_rounds(algorithm)
            result = algorithm.train()
            iteration = result["training_iteration"]
            if (iteration - 1) % network_frequency == 0:
                algorithm.get_module().save_to_path(os.path.join(path, "network_{:06d}".format(iteration - 1)))

            # First save the new one, and only then delete an old one of this same run
            checkpoints.append(algorithm.save_to_path(os.path.join(path, "checkpoint_{:06d}".format(iteration - 1))))
            while len(checkpoints) > keep_checkpoints:
                shutil.rmtree(checkpoints.pop(0))

            for logger in loggers:
                logger.log_trial_result(iteration, run, result)
            print("Iteration {}: {:.0f} s, saved in {}".format(iteration, result["time_this_iter_s"], path), flush=True)

            if (iteration >= stop.get("training_iteration", float("inf"))
                    or result.get("perf", {}).get("ram_util_percent", 0) >= stop["perf/ram_util_percent"]):
                break
    finally:
        for logger in loggers:
            logger.log_trial_end(run)
        algorithm.stop()
