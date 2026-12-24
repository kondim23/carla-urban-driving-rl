#!/usr/bin/env python

import torch

from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core.columns import Columns
from ray.rllib.evaluation.postprocessing import Postprocessing


class CustomPPOLearner(PPOTorchLearner):
    """
    PPO with the value loss of RLlib 1.1.0. It limits how far the value moves from its previous
    prediction, so the value function also learns from large errors.
    """
    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        # Policy, KL and entropy losses come from RLlib, without its own value loss
        policy_config = config.copy(copy_frozen=False)
        policy_config.use_critic = False
        policy_loss = super().compute_loss_for_module(
            module_id=module_id, config=policy_config, batch=batch, fwd_out=fwd_out)

        module = self.module[module_id].unwrapped()
        values = module.compute_values(batch)
        previous_values = batch[Columns.VF_PREDS]
        targets = batch[Postprocessing.VALUE_TARGETS]

        clipped_values = previous_values + torch.clamp(
            values - previous_values, -config.vf_clip_param, config.vf_clip_param)
        value_loss = torch.max((values - targets) ** 2, (clipped_values - targets) ** 2)

        if Columns.LOSS_MASK in batch:
            mask = batch[Columns.LOSS_MASK]
            value_loss = value_loss[mask].sum() / mask.sum()
        else:
            value_loss = value_loss.mean()

        self.metrics.log_value((module_id, "thesis_vf_loss"), value_loss, window=1)

        return policy_loss + config.vf_loss_coeff * value_loss
