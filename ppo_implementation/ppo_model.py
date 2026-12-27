#!/usr/bin/env python

import copy
import math

import gymnasium as gym
import torch
import torch.nn as nn

from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import InferenceOnlyAPI, ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.evaluation.postprocessing import Postprocessing

from ppo_implementation.ppo_pictures import NUM_LAYERS, share_table, unpack_layers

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
    The images already have the padding of the first layer, so that both networks can share them.
    """
    height, width, in_channels = obs_shape
    in_size = [height, width]
    layers = []

    for out_channels, kernel, stride in conv_filters[:-1]:
        padding, in_size = same_padding(in_size, kernel, stride)
        pad = nn.ZeroPad2d(padding) if layers else nn.Identity()
        layers += [pad, conv2d(in_channels, out_channels, kernel, stride), nn.ReLU()]
        in_channels = out_channels

    out_channels, kernel, stride = conv_filters[-1]
    layers += [conv2d(in_channels, out_channels, kernel, stride), nn.ReLU()]
    layers += [conv2d(out_channels, num_outputs, 1, 1), nn.Flatten()]

    return nn.Sequential(*layers)


def dense(in_size, out_size):
    """Fully connected layer. The normalisation keeps its numbers in a stable range"""
    layer = nn.Linear(in_size, out_size)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return [layer, nn.LayerNorm(out_size), nn.ReLU()]


class CommandNetwork(nn.Module):
    """
    The same network, but it also gets other numbers: direction, traffic light, speed. By default they
    go straight into the last layer. With 'joint_layers', they have a layer of their own ('extra_layer'),
    and more layers combine them with the images before the last one. 'extra_scale' multiplies these numbers.
    Their start weights are divided by it, so that the network starts with the same outputs, but learns
    faster from them. After 'split_output', each direction has its own last layer.
    """

    def __init__(self, obs_shape, conv_filters, num_extra, num_outputs, extra_layer=None, joint_layers=(),
                 output_scale=1.0, extra_scale=1.0):
        super().__init__()
        layers = build_network(obs_shape, conv_filters, num_outputs)
        self.features = layers[:-2]
        size = conv_filters[-1][0]
        self.extra, self.joint = None, None
        self.extra_scale = extra_scale
        self.num_commands = 0
        inputs = num_extra
        if extra_layer:
            self.extra = nn.Sequential(*dense(num_extra, extra_layer))
            num_extra = extra_layer
        size += num_extra
        if joint_layers:
            joint = []
            for out_size in joint_layers:
                joint += dense(size, out_size)
                size = out_size
            self.joint = nn.Sequential(*joint)
        self.output = conv2d(size, num_outputs, 1, 1)
        with torch.no_grad():
            self.output.weight *= output_scale
            # The first layer that gets the other numbers. They are its last inputs
            first = self.extra[0] if self.extra is not None else self.joint[0] if self.joint is not None else self.output
            first.weight[:, -inputs:] /= extra_scale

    def split_output(self, num_commands):
        """
        One last layer for each direction, and the direction chooses the one that gives the output. They
        start as copies of the present last layer. The direction has to be the first of the other numbers
        """
        self.num_commands = num_commands
        self.outputs = nn.ModuleList(copy.deepcopy(self.output) for _ in range(num_commands))
        del self.output

    def choose_output(self, joined, command):
        """'command' has one row for each decision, with 1 for its direction and 0 for the others"""
        outputs = torch.stack([layer(joined).flatten(1) for layer in self.outputs], dim=1)
        return outputs[torch.arange(len(outputs), device=outputs.device), command.argmax(dim=1)]

    def combine(self, features, extra):
        """From the result of the image layers and the other numbers to the output"""
        command = extra[:, :self.num_commands]
        extra = extra * self.extra_scale
        if self.extra is not None:
            extra = self.extra(extra)
        joined = torch.cat([features, extra[:, :, None, None]], dim=1)
        if self.joint is not None:
            joined = self.joint(joined.flatten(1))[:, :, None, None]
        if self.num_commands:
            return self.choose_output(joined, command)
        return self.output(joined).flatten(1)

    def forward(self, image, extra):
        return self.combine(self.features(image), extra)


class PPOModel(TorchRLModule, InferenceOnlyAPI, ValueFunctionAPI):
    """Policy and value function, as two separate networks"""

    def setup(self):
        # Inputs next to the image, always in the same order
        self.extra_inputs = []
        if isinstance(self.observation_space, gym.spaces.Dict):
            self.extra_inputs = [name for name in ("command", "light", "speed", "lane_change")
                                 if name in self.observation_space.spaces]
        conv_filters = self.model_config["conv_filters"]
        self.class_layers = self.model_config.get("class_layers", False)
        self.num_frames = self.model_config["num_frames"]
        self.register_buffer("class_table", share_table(), persistent=False)
        self.pictures = None  # all pictures of one update, see StackPictures
        num_actions = self.action_space.shape[0]

        # The policy returns the mean and the logarithm of the standard deviation of each action
        if self.extra_inputs:
            obs_shape = self.get_input_shape(self.observation_space["image"].shape)
            num_extra = sum(self.observation_space[name].shape[0] for name in self.extra_inputs)
            layers = {name: self.model_config[name] for name in ("extra_layer", "joint_layers", "extra_scale")
                      if name in self.model_config}
            self.policy_net = CommandNetwork(
                obs_shape, conv_filters, num_extra, 2 * num_actions, **layers,
                output_scale=self.model_config.get("initial_policy_scale", 1.0))
            self.value_net = CommandNetwork(obs_shape, conv_filters, num_extra, 1, **layers)
            output = self.policy_net.output
        else:
            obs_shape = self.get_input_shape(self.observation_space.shape)
            self.policy_net = build_network(obs_shape, conv_filters, 2 * num_actions)
            self.value_net = build_network(obs_shape, conv_filters, 1)
            output = self.policy_net[-2]

        self.padding = same_padding(obs_shape[:2], *conv_filters[0][1:])[0]

        # Optional start value of the first action (throttle, or the single pedal). Training can change it
        with torch.no_grad():
            output.bias[0] += self.model_config.get("initial_pedal", 0.0)
            # Optional start value of the random part of the steering, which is always the second action
            output.bias[num_actions + 1] += math.log(self.model_config.get("initial_steer_std", 1.0))

        if self.model_config.get("command_layers", False):
            if "command" not in self.extra_inputs:
                raise ValueError("'command_layers' needs the direction as input. Set 'route: True' in the settings.")
            self.policy_net.split_output(self.observation_space["command"].shape[0])

    def load_with_new_inputs(self, network):
        """
        The weights of a trained network that may have less inputs. The new ones have to be the last. Their weights
        are 0, so that the outputs stay the same until the training needs them
        """
        if self.extra_inputs[:len(network.extra_inputs)] != network.extra_inputs:
            raise ValueError("Other inputs: {} and {}".format(network.extra_inputs, self.extra_inputs))
        weights = dict(network.state_dict())
        if self.extra_inputs != network.extra_inputs:
            for name, own in self.state_dict().items():
                old = weights.get(name)
                if old is not None and own.ndim == old.ndim > 1 and own.shape[1] > old.shape[1]:
                    weights[name] = torch.zeros_like(own)
                    weights[name][:, :old.shape[1]] = old
        self.load_state_dict(weights)  # stops here if a part is missing

    def raise_randomness(self, extra_log_std):
        """Adds this number to the logarithm of the standard deviation of each action: more random actions"""
        network = self.policy_net
        if not isinstance(network, CommandNetwork):
            outputs = [network[-2]]
        else:
            outputs = network.outputs if network.num_commands else [network.output]
        with torch.no_grad():
            for output in outputs:
                output.bias[self.action_space.shape[0]:] += extra_log_std

    def get_non_inference_attributes(self):
        return ["value_net"]

    def get_input_shape(self, shape):
        cameras, height, width = shape
        channels = self.num_frames * cameras
        return height, width, channels * NUM_LAYERS if self.class_layers else channels

    def prepare(self, images):
        """
        From [batch, frames, cameras, height, width], or only the row numbers [batch, frames] of the
        pictures, to the padded input of the networks [batch, channels, height, width]
        """
        if images.ndim == 2:
            images = self.pictures[images]
        images = images.flatten(1, 2)  # oldest frame first
        if self.class_layers:
            return unpack_layers(images, self.class_table, self.padding)
        return nn.functional.pad(images.float(), self.padding)  # the class numbers, not scaled

    def run(self, network, obs):
        images = self.prepare(obs["image"] if self.extra_inputs else obs)
        if self.extra_inputs:
            extra = torch.cat([obs[name].float() for name in self.extra_inputs], dim=1)
            return network(images, extra)
        return network(images)

    def _forward(self, batch, **kwargs):
        return {Columns.ACTION_DIST_INPUTS: self.run(self.policy_net, batch[Columns.OBS])}

    def _forward_train(self, batch, **kwargs):
        # Both networks get the same images. One convolution with the filters of both gives the same
        # numbers as two, but reads the images only once. This is the slowest layer
        obs = batch[Columns.OBS]
        images = self.prepare(obs["image"] if self.extra_inputs else obs)
        first = [self.get_layers(network)[1] for network in (self.policy_net, self.value_net)]
        policy, value = nn.functional.conv2d(
            images,
            torch.cat([layer.weight for layer in first]),
            torch.cat([layer.bias for layer in first]),
            stride=first[0].stride,
        ).split(first[0].out_channels, dim=1)
        return {Columns.ACTION_DIST_INPUTS: self.run_after_first(self.policy_net, obs, policy),
                Columns.EMBEDDINGS: value}

    @staticmethod
    def get_layers(network):
        return network.features if isinstance(network, CommandNetwork) else network

    def run_after_first(self, network, obs, first):
        """The rest of a network, from the result of its first convolution"""
        rest = self.get_layers(network)[2:](first)
        if not self.extra_inputs:
            return rest
        extra = torch.cat([obs[name].float() for name in self.extra_inputs], dim=1)
        return network.combine(rest, extra)

    def split(self, obs):
        if self.extra_inputs:
            chunks = zip(*(obs[name].split(VALUE_CHUNK_SIZE) for name in ["image"] + self.extra_inputs))
            return [dict(zip(["image"] + self.extra_inputs, chunk)) for chunk in chunks]
        return obs.split(VALUE_CHUNK_SIZE)

    def compute_values(self, batch, embeddings=None):
        obs = batch[Columns.OBS]

        if Postprocessing.VALUE_TARGETS in batch:
            if embeddings is None:
                return self.run(self.value_net, obs).squeeze(-1)
            return self.run_after_first(self.value_net, obs, embeddings).squeeze(-1)

        # No targets yet: RLlib is computing them for whole episodes, before the update. This needs
        # no gradients. The values are kept in the batch, because the value loss clips around them.
        with torch.no_grad():
            values = torch.cat([
                self.run(self.value_net, chunk).squeeze(-1)
                for chunk in self.split(obs)
            ])
        batch[Columns.VF_PREDS] = values
        return values
