#!/usr/bin/env python

import math

import torch
import torch.nn as nn

from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import InferenceOnlyAPI, ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.evaluation.postprocessing import Postprocessing

# Number of observations that are converted to float at the same time when no gradients are needed
VALUE_CHUNK_SIZE = 32


def same_padding(in_size, kernel, stride):
    """Returns the 'same' padding (left, right, top, bottom) and the output size of a convolution"""
    out_size = [math.ceil(size / stride) for size in in_size]
    pad_h, pad_w = [
        (out - 1) * stride + k - size for out, k, size in zip(out_size, kernel, in_size)
    ]
    return (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2), out_size


def conv2d(in_channels, out_channels, kernel, stride):
    layer = nn.Conv2d(in_channels, out_channels, kernel, stride)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def build_network(obs_shape, conv_filters, num_outputs):
    """
    The network of the thesis, built like the VisionNetwork of RLlib 1.1.0: 'same' padding
    and ReLU after each convolution, no padding in the last one, and a 1x1 convolution as output.
    """
    height, width, in_channels = obs_shape
    in_size = [height, width]
    layers = []

    for out_channels, kernel, stride in conv_filters[:-1]:
        padding, in_size = same_padding(in_size, kernel, stride)
        layers += [nn.ZeroPad2d(padding), conv2d(in_channels, out_channels, kernel, stride), nn.ReLU()]
        in_channels = out_channels

    out_channels, kernel, stride = conv_filters[-1]
    layers += [conv2d(in_channels, out_channels, kernel, stride), nn.ReLU()]
    layers += [conv2d(out_channels, num_outputs, 1, 1), nn.Flatten()]

    return nn.Sequential(*layers)


class PPOModel(TorchRLModule, InferenceOnlyAPI, ValueFunctionAPI):
    """Policy and value function, as two separate networks"""

    def setup(self):
        obs_shape = self.observation_space.shape
        conv_filters = self.model_config["conv_filters"]
        num_actions = self.action_space.shape[0]

        # The policy returns the mean and the logarithm of the standard deviation of each action
        self.policy_net = build_network(obs_shape, conv_filters, 2 * num_actions)
        self.value_net = build_network(obs_shape, conv_filters, 1)

    def get_non_inference_attributes(self):
        return ["value_net"]

    @staticmethod
    def preprocess(obs):
        """From [batch, height, width, channels] to [batch, channels, height, width]. Not scaled."""
        return obs.permute(0, 3, 1, 2).float()

    def _forward(self, batch, **kwargs):
        return {Columns.ACTION_DIST_INPUTS: self.policy_net(self.preprocess(batch[Columns.OBS]))}

    def compute_values(self, batch, embeddings=None):
        obs = batch[Columns.OBS]

        if Postprocessing.VALUE_TARGETS in batch:
            return self.value_net(self.preprocess(obs)).squeeze(-1)

        # No targets yet: RLlib is computing them for whole episodes, before the update. This needs
        # no gradients. The values are kept in the batch, because the value loss clips around them.
        with torch.no_grad():
            values = torch.cat([
                self.value_net(self.preprocess(chunk)).squeeze(-1)
                for chunk in obs.split(VALUE_CHUNK_SIZE)
            ])
        batch[Columns.VF_PREDS] = values
        return values
