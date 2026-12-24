#!/usr/bin/env python

"""
Training on one computer without Ray Tune. It needs one process less, and writes the same files as Tune:
result.json, progress.csv and the TensorBoard events. Each run of the program has its own folder.

  checkpoint_000012  everything that is needed to continue. Only the newest ones are kept
  network_000010     only the network that drives, every few iterations. For test drives
"""

import os
import re
import shutil
import time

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


def run_local(config, directory, checkpoint, stop, keep_checkpoints, network_frequency):
    """stop: the training ends when one of these results is reached, for example {"training_iteration": 25}"""
    algorithm = config.build_algo()
    if checkpoint is not None:
        algorithm.restore_from_path(checkpoint)
        algorithm._iteration = get_iteration(checkpoint)  # goes on counting, as Tune does

    path = os.path.join(directory, time.strftime("PPO_%Y-%m-%d_%H-%M-%S"))
    run = LocalRun(path, config.to_dict())
    loggers = [JsonLoggerCallback(), CSVLoggerCallback(), TBXLoggerCallback()]
    checkpoints = []

    try:
        for logger in loggers:
            logger.log_trial_start(run)

        while True:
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
