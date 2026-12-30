#!/usr/bin/env python

import torch

from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.columns import Columns
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.metrics import NUM_ENV_STEPS_SAMPLED_LIFETIME
from ray.rllib.utils.torch_utils import explained_variance

from ppo_implementation.ppo_route import COMMANDS
from ppo_implementation.ppo_turn_area import LINE_SCALE


def get_signal_rows(batch, signal=True):
    """
    The decisions with a signal for a lane change (or without one) that count for the training. With "turns": the ones
    with the direction left or right. With "left" or "right": only this one. With "junctions": all inside a junction
    """
    if signal == "junctions":
        rows = batch[Columns.OBS]["command"][:, COMMANDS.index("follow")] == 0
    elif signal in ("turns", "left", "right"):
        sides = ("left", "right") if signal == "turns" else (signal,)
        rows = sum(batch[Columns.OBS]["command"][:, COMMANDS.index(side)] for side in sides) > 0
    else:
        rows = (batch[Columns.OBS]["lane_change"].sum(1) > 0) == signal
    return rows & batch[Columns.LOSS_MASK] if Columns.LOSS_MASK in batch else rows


class SignalAdvantages(ConnectorV2):
    """
    With 'train_only_signals': mean 0 and standard deviation 1 over the decisions with a signal, not over all. With
    'train_only_follow': over the ones without a signal. With 'train_only_turns': over the ones in a turn
    """

    def __init__(self, signal=True):
        super().__init__()
        self.signal = signal

    def __call__(self, *, rl_module, batch, episodes, **kwargs):
        for module_batch in batch.values():
            rows = get_signal_rows(module_batch, self.signal)
            advantages = module_batch[Postprocessing.ADVANTAGES]
            if rows.sum() > 1:
                chosen = advantages[rows]
                advantages = (advantages - chosen.mean()) / chosen.std(correction=0).clamp(min=1e-4)
            module_batch[Postprocessing.ADVANTAGES] = torch.where(rows, advantages, torch.zeros_like(advantages))
        return batch


def get_ramp(decisions, ramp_decisions):
    """Rises evenly from 0 to 1 over the first decisions of a training"""
    return min(1.0, decisions / ramp_decisions) if ramp_decisions else 1.0


class CustomPPOLearner(PPOTorchLearner):
    """
    PPO with the value loss of RLlib 1.1.0. It limits how far the value moves from its previous
    prediction, so the value function also learns from large errors.
    """
    decisions = 0  # since the start of the training

    def before_gradient_based_update(self, *, timesteps):
        super().before_gradient_based_update(timesteps=timesteps)
        self.decisions = timesteps[NUM_ENV_STEPS_SAMPLED_LIFETIME]

    def build(self):
        super().build()
        self.policy_configs = {}
        modules = [module.unwrapped() for module in self.module._rl_modules.values()]
        if any(module.locks_images for module in modules):  # after the one that computes the advantages
            self._learner_connector.append(SignalAdvantages(self.get_rows(modules[0])))

    @staticmethod
    def get_rows(module):
        """Which decisions the layers that learn have driven, see get_signal_rows()"""
        if module.junction_net is not None:
            return "junctions"
        return "turns" if module.train_only_turns is True else module.train_only_turns or module.train_only_signals

    def configure_optimizers_for_module(self, module_id, config=None):
        """With 'image_lr' in 'whole_network', the picture layers that drive learn with a learning rate of their own"""
        module = self.module[module_id].unwrapped()
        image_lr = (module.whole_network or {}).get("image_lr")
        if image_lr is None:
            return super().configure_optimizers_for_module(module_id, config)
        images = {id(weights) for weights in module.policy_net.features.parameters()}
        parameters = self.get_parameters(self.module[module_id])
        for name, lr, chosen in (("images", image_lr, True), ("others", config.lr, False)):
            group = [weights for weights in parameters if (id(weights) in images) == chosen]
            self.register_optimizer(module_id=module_id, optimizer_name=name, optimizer=torch.optim.Adam(group),
                                    params=group, lr_or_lr_schedule=lr)

    def get_policy_config(self, module_id, config):
        """The same settings without the value loss of RLlib. Copying them is slow, so it is done once"""
        source, policy_config = self.policy_configs.get(module_id, (None, None))
        if source is not config:
            policy_config = config.copy(copy_frozen=False)
            policy_config.use_critic = False
            self.policy_configs[module_id] = (config, policy_config)
        return policy_config

    def apply_gradients(self, gradients_dict):
        """
        The same as in RLlib, but with one check for invalid numbers instead of two for each weight,
        because the program waits for the GPU at each check. RLlib handles all other cases.
        """
        # The optimiser skips weights without a gradient: locked ones, or the layers of a lane change without a signal
        gradients_dict = {name: gradient for name, gradient in gradients_dict.items() if gradient is not None}
        gradients = list(gradients_dict.values())
        if (not gradients or self._lr_scheduler_classes is not None
                or self._grad_scalers is not None
                or not torch.isfinite(torch.stack(torch._foreach_norm(gradients))).all()):
            return super().apply_gradients(gradients_dict)
        for name, gradient in gradients_dict.items():
            self._params[name].grad = gradient
        for optimizer in self._optimizer_parameters:
            optimizer.step()

    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        # Policy, KL and entropy losses come from RLlib, without its own value loss
        policy_config = self.get_policy_config(module_id, config)
        module = self.module[module_id].unwrapped()
        policy_batch, policy_loss = batch, 0.0
        if module.locks_images:  # the other decisions would only make the means smaller, also the one of the KL
            policy_batch = {**batch, Columns.LOSS_MASK: get_signal_rows(batch, self.get_rows(module))}
        if policy_batch is batch or policy_batch[Columns.LOSS_MASK].any():
            policy_loss = super().compute_loss_for_module(
                module_id=module_id, config=policy_config, batch=policy_batch, fwd_out=fwd_out)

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

        loss = policy_loss + config.vf_loss_coeff * value_loss
        if module.mirror_loss:
            action_difference, value_difference = module.get_mirror_loss(
                batch[Columns.OBS], fwd_out[Columns.ACTION_DIST_INPUTS], values)
            self.metrics.log_value((module_id, "mirror_actions"), action_difference, window=1)
            self.metrics.log_value((module_id, "mirror_values"), value_difference, window=1)
            loss = loss + module.mirror_loss * (action_difference + config.vf_loss_coeff * value_difference)
        if "line_error" in fwd_out:  # the line exercise, see JunctionNetwork
            errors = fwd_out["line_error"]
            if Columns.LOSS_MASK in batch:
                errors = errors[batch[Columns.LOSS_MASK][fwd_out["line_rows"]]]
            if len(errors):
                exercise = (errors ** 2).mean()
                for number, name in enumerate(("m", "degrees", "bend_degrees")):
                    self.metrics.log_value((module_id, "line_error_" + name),
                                           errors[:, number].abs().mean().detach() * LINE_SCALE[number], window=100)
                loss = loss + (module.whole_network or module.junction_layers)["exercise_weight"] * exercise
        if module.smooth_steering:
            steps = module.get_steering_steps(batch, fwd_out[Columns.ACTION_DIST_INPUTS])
            cost = module.smooth_steering["cost"] * get_ramp(self.decisions, module.smooth_steering["ramp_decisions"])
            self.metrics.log_value((module_id, "steering_steps"), steps, window=100)
            self.metrics.log_value((module_id, "smooth_steering_cost"), cost, window=1)
            loss = loss + cost * steps
        return loss
