#!/usr/bin/env python

"""PPO Algorithm. Tested with CARLA.
You can visualize experiment results in ~/ray_results using TensorBoard.
"""
import argparse
import os

import ray
from ray import tune
from ray.rllib.algorithms.ppo import PPO

from rllib_integration.carla_core import kill_all_servers
from rllib_integration.helper import get_checkpoint, launch_tensorboard

from ppo_implementation.ppo_local_run import get_kl_factor, run_local
from ppo_implementation.ppo_settings import build_config, load_network, load_settings


def run(args):
    try:
        stop = {"perf/ram_util_percent": args.ram_limit}
        if args.stop_iters is not None:
            stop["training_iteration"] = args.stop_iters

        checkpoint = get_checkpoint(args.name, args.directory, args.restore, args.overwrite)
        if checkpoint is not None:
            load_network(checkpoint, args.settings)  # stops here if the checkpoint does not fit

        start = None
        if args.start_from is not None and checkpoint is None:
            start = {
                "network": load_network(args.start_from, args.settings),
                "kl_factor": get_kl_factor(args.start_from),
                "extra_log_std": args.settings.get("start_from", {}).get("extra_log_std", 0.0),
                "extra_turn_log_std": args.settings.get("start_from", {}).get("extra_turn_log_std")}

        if not args.auto:
            ray.init(**args.settings.get("ray", {}))
            run_local(args.config, os.path.join(args.directory, args.name), checkpoint, stop,
                      args.keep_checkpoints, args.network_frequency, start)
            return

        if checkpoint is not None:
            args.config.callbacks(
                on_algorithm_init=lambda algorithm, **kwargs: algorithm.restore_from_path(checkpoint))

        ray.init(address="auto", **args.settings.get("ray", {}))
        results = tune.Tuner(
            PPO,
            param_space=args.config,
            run_config=tune.RunConfig(
                name=args.name,
                storage_path=args.directory,
                stop=stop,
                checkpoint_config=tune.CheckpointConfig(
                    checkpoint_frequency=1,
                    checkpoint_at_end=True),
            ),
        ).fit()

        if results.errors:
            raise results.errors[0]

    finally:
        kill_all_servers()
        ray.shutdown()


def main():
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument("configuration_file",
                           help="Configuration file (*.yaml)")
    argparser.add_argument("-d", "--directory",
                           metavar='D',
                           default=os.path.expanduser("~") + "/ray_results/carla_rllib",
                           help="Specified directory to save results (default: ~/ray_results/carla_rllib")
    argparser.add_argument("-n", "--name",
                           metavar="N",
                           default="ppo_implementation",
                           help="Name of the experiment (default: ppo_implementation)")
    argparser.add_argument("--restore",
                           action="store_true",
                           default=False,
                           help="Flag to restore from the specified directory")
    argparser.add_argument("--start-from",
                           metavar="CHECKPOINT",
                           default=None,
                           help="Full checkpoint of another local run. A new local training starts with its networks "
                                "(default: new networks). With --restore, the run continues from its own checkpoint")
    argparser.add_argument("--overwrite",
                           action="store_true",
                           default=False,
                           help="Flag to overwrite a specific directory (warning: all content of the folder will be lost.)")
    argparser.add_argument("--tboff",
                           action="store_true",
                           default=False,
                           help="Flag to deactivate Tensorboard")
    argparser.add_argument("--auto",
                           action="store_true",
                           default=False,
                           help="Flag to use auto address")
    argparser.add_argument("--ram-limit",
                           metavar="PERCENT",
                           type=float,
                           default=85.0,
                           help="Stop when this percentage of the RAM is in use (default: 85)")
    argparser.add_argument("--stop-iters",
                           metavar="N",
                           type=int,
                           default=None,
                           help="Stop after N training iterations, with the ones of a restored run (default: no limit)")
    argparser.add_argument("--keep-checkpoints",
                           metavar="N",
                           type=int,
                           default=2,
                           help="Keep the newest N full checkpoints of a local run (default: 2)")
    argparser.add_argument("--network-frequency",
                           metavar="N",
                           type=int,
                           default=5,
                           help="Save the network for test drives every N iterations of a local run (default: 5)")


    args = argparser.parse_args()
    if args.start_from is not None and args.auto:
        argparser.error("--start-from only works without --auto")
    args.directory = os.path.abspath(args.directory)
    args.settings = load_settings(args.configuration_file)
    args.config = build_config(args.settings)

    if not args.tboff:
        launch_tensorboard(logdir=os.path.join(args.directory, args.name),
                           host="0.0.0.0" if args.auto else "localhost")

    run(args)


if __name__ == '__main__':

    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        print('\ndone.')
