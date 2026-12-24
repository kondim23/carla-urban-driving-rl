#!/usr/bin/env python

import math

import gymnasium as gym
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


# Classes of CARLA 0.9.16 that become one layer together. All others are in the last layer
CLASS_GROUPS = (
    (1,),  # road
    (24,),  # road lines
    (2, 10, 25),  # pavement, terrain, ground
    (12, 13, 14, 15, 16, 17, 18, 19),  # people and vehicles
    (7,),  # traffic lights
    (3, 4, 5, 6, 8, 20, 21, 22, 26, 28),  # buildings, walls, fences, poles, signs and other objects
    (9,),  # vegetation
)


def split_classes(images, table):
    """
    From class numbers [batch, channels, height, width] to one layer per group, with half the height and
    width. Each value is the share of the 2x2 pixels that belong to the group, so thin lines stay visible.
    """
    height, width = images.shape[-2:]
    if height % 2 or width % 2:  # repeat the last row or column
        images = nn.functional.pad(images.float(), (0, width % 2, 0, height % 2), mode="replicate")
    # Counts the pixels of all groups at once: each group has its own 3 bits of one number
    codes = torch.bitwise_left_shift(torch.ones_like(table, dtype=torch.int32), 3 * table.int())
    counts = codes[images.int()]
    counts = counts[:, :, 0::2] + counts[:, :, 1::2]
    counts = counts[..., 0::2] + counts[..., 1::2]
    layers = [(counts >> 3 * i) & 7 for i in range(len(CLASS_GROUPS) + 1)]
    return torch.cat(layers, dim=1).float() / 4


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


class CommandNetwork(nn.Module):
    """The same network, but its last layer also gets other numbers: direction, traffic light, speed"""

    def __init__(self, obs_shape, conv_filters, num_extra, num_outputs):
        super().__init__()
        layers = build_network(obs_shape, conv_filters, num_outputs)
        self.features = layers[:-2]
        self.output = conv2d(conv_filters[-1][0] + num_extra, num_outputs, 1, 1)

    def forward(self, image, extra):
        features = self.features(image)
        return self.output(torch.cat([features, extra[:, :, None, None]], dim=1)).flatten(1)


class PPOModel(TorchRLModule, InferenceOnlyAPI, ValueFunctionAPI):
    """Policy and value function, as two separate networks"""

    def setup(self):
        # Inputs next to the image, always in the same order
        self.extra_inputs = []
        if isinstance(self.observation_space, gym.spaces.Dict):
            self.extra_inputs = [name for name in ("command", "light", "speed")
                                 if name in self.observation_space.spaces]
        conv_filters = self.model_config["conv_filters"]
        self.class_layers = self.model_config.get("class_layers", False)
        table = torch.full((256,), len(CLASS_GROUPS), dtype=torch.uint8)
        for i, classes in enumerate(CLASS_GROUPS):
            table[list(classes)] = i
        self.register_buffer("class_table", table, persistent=False)
        num_actions = self.action_space.shape[0]

        # The policy returns the mean and the logarithm of the standard deviation of each action
        if self.extra_inputs:
            obs_shape = self.get_input_shape(self.observation_space["image"].shape)
            num_extra = sum(self.observation_space[name].shape[0] for name in self.extra_inputs)
            self.policy_net = CommandNetwork(obs_shape, conv_filters, num_extra, 2 * num_actions)
            self.value_net = CommandNetwork(obs_shape, conv_filters, num_extra, 1)
            output = self.policy_net.output
        else:
            obs_shape = self.get_input_shape(self.observation_space.shape)
            self.policy_net = build_network(obs_shape, conv_filters, 2 * num_actions)
            self.value_net = build_network(obs_shape, conv_filters, 1)
            output = self.policy_net[-2]

        # Optional start value of the first action (throttle, or the single pedal). Training can change it
        with torch.no_grad():
            output.bias[0] += self.model_config.get("initial_pedal", 0.0)

    def get_non_inference_attributes(self):
        return ["value_net"]

    def get_input_shape(self, shape):
        height, width, channels = shape
        if self.class_layers:
            return math.ceil(height / 2), math.ceil(width / 2), channels * (len(CLASS_GROUPS) + 1)
        return shape

    def prepare(self, images):
        """From [batch, height, width, channels] to [batch, channels, height, width]"""
        images = images.permute(0, 3, 1, 2)
        if self.class_layers:
            with torch.no_grad():
                return split_classes(images, self.class_table)
        return images.float()  # the class numbers, not scaled

    def run(self, network, obs, images=None):
        """images: the result of prepare(), if it is already there"""
        if images is None:
            images = self.prepare(obs["image"] if self.extra_inputs else obs)
        if self.extra_inputs:
            extra = torch.cat([obs[name].float() for name in self.extra_inputs], dim=1)
            return network(images, extra)
        return network(images)

    def _forward(self, batch, **kwargs):
        return {Columns.ACTION_DIST_INPUTS: self.run(self.policy_net, batch[Columns.OBS])}

    def _forward_train(self, batch, **kwargs):
        # Both networks get the same images: prepare them once
        obs = batch[Columns.OBS]
        images = self.prepare(obs["image"] if self.extra_inputs else obs)
        return {Columns.ACTION_DIST_INPUTS: self.run(self.policy_net, obs, images), Columns.EMBEDDINGS: images}

    def split(self, obs):
        if self.extra_inputs:
            chunks = zip(*(obs[name].split(VALUE_CHUNK_SIZE) for name in ["image"] + self.extra_inputs))
            return [dict(zip(["image"] + self.extra_inputs, chunk)) for chunk in chunks]
        return obs.split(VALUE_CHUNK_SIZE)

    def compute_values(self, batch, embeddings=None):
        obs = batch[Columns.OBS]

        if Postprocessing.VALUE_TARGETS in batch:
            return self.run(self.value_net, obs, embeddings).squeeze(-1)

        # No targets yet: RLlib is computing them for whole episodes, before the update. This needs
        # no gradients. The values are kept in the batch, because the value loss clips around them.
        with torch.no_grad():
            values = torch.cat([
                self.run(self.value_net, chunk).squeeze(-1)
                for chunk in self.split(obs)
            ])
        batch[Columns.VF_PREDS] = values
        return values
