#!/usr/bin/env python

import torch

from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner


class PPOEnvRunner(SingleAgentEnvRunner):
    """
    RLlib always chooses the actions on the CPU when the simulator runs in the main process. This one
    uses the GPU of the learner, which is much faster for images.
    """

    @property
    def _device(self):
        if (self.config.num_env_runners == 0 and self.config.num_learners == 0
                and self.config.num_gpus_per_learner > 0 and torch.cuda.is_available()):
            return torch.device(self.config.local_gpu_idx)
        return self._default_device

    @_device.setter
    def _device(self, device):
        self._default_device = device
