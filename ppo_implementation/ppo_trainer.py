#!/usr/bin/env python

import torch

from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core.columns import Columns
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.torch_utils import explained_variance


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
        values = module.compute_values(batch, embeddings=fwd_out.get(Columns.EMBEDDINGS))
        previous_values = batch[Columns.VF_PREDS]
        targets = batch[Postprocessing.VALUE_TARGETS]

        clipped_values = previous_values + torch.clamp(
            values - previous_values, -config.vf_clip_param, config.vf_clip_param)
        value_loss = torch.max((values - targets) ** 2, (clipped_values - targets) ** 2)

        # Share of the samples for which RLlib itself would stop training the value function
        self.metrics.log_value((module_id, "value_error_above_clip"),
                               ((values - targets) ** 2 > config.vf_clip_param).float().mean(), window=1)

        # How well the value function predicted new driving, before this update: 1 is perfect, 0 is useless.
        # 'vf_explained_var' of RLlib stays 0, because its own value loss is not used
        valid = batch[Columns.LOSS_MASK] if Columns.LOSS_MASK in batch else slice(None)
        self.metrics.log_value((module_id, "value_explained_new"),
                               explained_variance(targets[valid], previous_values[valid]), reduce="mean")

        if Columns.LOSS_MASK in batch:
            mask = batch[Columns.LOSS_MASK]
            value_loss = value_loss[mask].sum() / mask.sum()
        else:
            value_loss = value_loss.mean()

        self.metrics.log_value((module_id, "thesis_vf_loss"), value_loss, window=1)

        return policy_loss + config.vf_loss_coeff * value_loss
