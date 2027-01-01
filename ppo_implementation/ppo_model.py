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

from ppo_implementation.ppo_pictures import NUM_LAYERS, mirror_packed, share_table, unpack_layers
from ppo_implementation.ppo_navigator import NEXT_TURNS, OTHER_SIDE
from ppo_implementation.ppo_route import COMMANDS
from ppo_implementation.ppo_turn_area import LINE_SCALE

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


class DeepOutput(nn.Conv2d):
    """
    A last layer with a hidden part next to it: both get the same numbers, and their results are added. The weights at
    the end of the hidden part are 0 at first, so that it starts with exactly the outputs of the given layer
    """

    def __init__(self, layer, hidden_size, num_extra, extra_scale):
        super().__init__(layer.in_channels, layer.out_channels, 1)
        self.load_state_dict(layer.state_dict())
        self.hidden = conv2d(layer.in_channels, hidden_size, 1, 1)
        self.hidden_output = nn.Conv2d(hidden_size, layer.out_channels, 1)
        with torch.no_grad():
            self.hidden.weight[:, -num_extra:] /= extra_scale
            self.hidden_output.weight.zero_()
            self.hidden_output.bias.zero_()

    def forward(self, joined):
        return super().forward(joined) + self.hidden_output(nn.functional.relu(self.hidden(joined)))


ALL_LAYERS = ("follow or straight", "left", "right", "change left", "change right")
LAYER_OF_COMMAND = [{"follow": 0, "straight": 0, "left": 1, "right": 2}[name] for name in COMMANDS]


class CommandNetwork(nn.Module):
    """
    The same network, but it also gets other numbers: direction, traffic light, speed. By default they
    go straight into the last layer. With 'joint_layers', they have a layer of their own ('extra_layer'),
    and more layers combine them with the images before the last one. 'extra_scale' multiplies these numbers.
    Their start weights are divided by it, so that the network starts with the same outputs, but learns
    faster from them. After 'split_output', each direction has its own last layer. After 'split_all', the
    signals for a lane change also have their own ones, see ALL_LAYERS.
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
        self.has_all_layers = False
        self.num_inputs = inputs = num_extra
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

    def split_all(self, hidden_size=None, num_after_signals=0):
        """
        The last layers of ALL_LAYERS, which start as copies of the present one. The directions have to be the first
        of the other numbers. After the two signals come 'num_after_signals' more. With 'hidden_size', each layer has a
        hidden part, see DeepOutput
        """
        if self.num_commands:
            raise ValueError("The last layer is already split by direction")
        self.has_all_layers = True
        self.first_signal = self.num_inputs - num_after_signals - 2
        self.outputs = nn.ModuleList(
            DeepOutput(self.output, hidden_size, self.num_inputs, self.extra_scale) if hidden_size
            else copy.deepcopy(self.output) for _ in ALL_LAYERS)
        del self.output

    def choose_output(self, joined, command):
        """'command' has one row for each decision, with 1 for its direction and 0 for the others"""
        outputs = torch.stack([layer(joined).flatten(1) for layer in self.outputs], dim=1)
        return outputs[torch.arange(len(outputs), device=outputs.device), command.argmax(dim=1)]

    def combine(self, features, extra):
        """From the result of the image layers and the other numbers to the output"""
        command = extra[:, :self.num_commands]
        if self.has_all_layers:  # a signal is more important than the direction
            signals = extra[:, self.first_signal:self.first_signal + 2]
            number = torch.tensor(LAYER_OF_COMMAND, device=extra.device)[extra[:, :len(COMMANDS)].argmax(dim=1)]
            number = torch.where(signals.sum(1) > 0, 3 + signals.argmax(dim=1), number)
            command = nn.functional.one_hot(number, len(ALL_LAYERS))
        extra = extra * self.extra_scale
        if self.extra is not None:
            extra = self.extra(extra)
        joined = torch.cat([features, extra[:, :, None, None]], dim=1)
        if self.joint is not None:
            joined = self.joint(joined.flatten(1))[:, :, None, None]
        if self.num_commands or self.has_all_layers:
            return self.choose_output(joined, command)
        return self.output(joined).flatten(1)

    def forward(self, image, extra):
        return self.combine(self.features(image), extra)


JUNCTION_LAYERS = ("left", "right", "straight")
NUM_SIZES = 2  # the distance and the angle to the line, which the value network also gets without their side


class JunctionNetwork(CommandNetwork):
    """
    Drives inside the junctions, with picture layers of its own and one last layer for each of JUNCTION_LAYERS, each with a
    hidden part. The line exercise: a small part guesses from the result of the picture layers, the direction and the next
    turn where the line of the car is, so that the picture layers learn to see it. Nothing that drives reads its guess
    """

    def __init__(self, obs_shape, conv_filters, num_extra, num_outputs, hidden_size, exercise_size=None, extra_scale=1.0):
        super().__init__(obs_shape, conv_filters, num_extra, num_outputs, extra_scale=extra_scale)
        self.outputs = nn.ModuleList(DeepOutput(self.output, hidden_size, num_extra, extra_scale) for _ in JUNCTION_LAYERS)
        del self.output
        self.register_buffer("is_renewed", torch.tensor(False))  # see 'renew_unused' in PPOModel
        self.exercise = None
        if exercise_size:
            self.exercise = nn.Sequential(nn.Linear(conv_filters[-1][0] + len(COMMANDS) + len(NEXT_TURNS), exercise_size),
                                          nn.ReLU(), nn.Linear(exercise_size, len(LINE_SCALE)))

    def combine(self, features, extra):
        joined = torch.cat([features, (extra * self.extra_scale)[:, :, None, None]], dim=1)
        outputs = torch.stack([layer(joined).flatten(1) for layer in self.outputs], dim=1)
        order = [COMMANDS.index(name) for name in JUNCTION_LAYERS]
        return outputs[torch.arange(len(outputs), device=outputs.device), extra[:, order].argmax(dim=1)]

    def guess_line(self, features, obs):
        return self.exercise(torch.cat([features.flatten(1), obs["command"], obs["next_turn"]], dim=1))

    def start_new_features(self, seen=None):
        """
        New random weights for the picture layers. 'seen' [512]: only for the last results that are never used, False there.
        The last layers do not read them at first, so the network drives the same
        """
        with torch.no_grad():
            if seen is None:
                for layer in self.features:
                    if isinstance(layer, nn.Conv2d):
                        nn.init.xavier_uniform_(layer.weight)
                        nn.init.zeros_(layer.bias)
                return
            last = [layer for layer in self.features if isinstance(layer, nn.Conv2d)][-1]
            new = nn.init.xavier_uniform_(torch.empty_like(last.weight))
            last.weight[~seen], last.bias[~seen] = new[~seen], 0.0
            for layer in self.outputs:
                layer.weight[:, :len(seen)][:, ~seen] = 0.0
                layer.hidden.weight[:, :len(seen)][:, ~seen] = 0.0


class TurnEyes(nn.Module):
    """
    Lets the last layer for a turn see the newest picture itself, next to the results of the picture layers. The picture is cut in blocks x blocks parts, with the share of each class in each part. A hidden layer gets
    these shares and the other inputs, and its result is added to the output of the last layer. It is 0 at first.
    With 'num_goals' 2 there are two hidden layers, and 'goal' chooses one for each decision: 0 nearest lane, 1 farthest
    """

    def __init__(self, num_channels, num_extra, num_outputs, blocks, hidden_size, extra_scale, num_goals=1):
        super().__init__()
        self.blocks, self.extra_scale = blocks, extra_scale
        self.num_shares = num_channels * blocks ** 2
        self.parts = nn.ModuleList()
        for _ in range(num_goals):
            hidden, output = nn.Linear(self.num_shares + num_extra, hidden_size), nn.Linear(hidden_size, num_outputs)
            nn.init.xavier_uniform_(hidden.weight)
            for weights in (hidden.bias, output.weight, output.bias):
                nn.init.zeros_(weights)
            with torch.no_grad():
                hidden.weight[:, self.num_shares:] /= extra_scale
            self.parts.append(nn.Sequential(hidden, nn.ReLU(), output))
        # The usual shares and how much they change, from the pictures of the first round
        self.register_buffer("is_measured", torch.tensor(False))
        self.register_buffer("usual", torch.zeros(self.num_shares))
        self.register_buffer("spread", torch.ones(self.num_shares))

    def get_shares(self, layers):
        return nn.functional.adaptive_avg_pool2d(layers, self.blocks).flatten(1)

    def measure(self, shares):
        spread = shares.std(0, correction=0)
        self.usual.copy_(shares.mean(0))
        self.spread.copy_(spread + 0.02 * spread.mean() + 1e-6)
        self.is_measured.fill_(True)

    def forward(self, layers, extra, goal=None):
        shares = ((self.get_shares(layers) - self.usual) / self.spread).clamp(-4, 4)
        joined = torch.cat([shares, extra * self.extra_scale], dim=1)
        outputs = torch.stack([part(joined) for part in self.parts], dim=1)
        return outputs[:, 0] if goal is None else outputs[torch.arange(len(outputs), device=outputs.device), goal]


class PPOModel(TorchRLModule, InferenceOnlyAPI, ValueFunctionAPI):
    """Policy and value function, as two separate networks"""

    def setup(self):
        # Inputs next to the image, always in the same order
        self.extra_inputs = []
        if isinstance(self.observation_space, gym.spaces.Dict):
            self.extra_inputs = [name for name in ("command", "light", "speed", "lane_change", "next_turn", "line", "wheel")
                                 if name in self.observation_space.spaces]
        conv_filters = self.model_config["conv_filters"]
        self.class_layers = self.model_config.get("class_layers", False)
        self.num_frames = self.model_config["num_frames"]
        self.register_buffer("class_table", share_table(), persistent=False)
        self.pictures = None  # all pictures of one update, see StackPictures
        self.mirror_loss = self.model_config.get("mirror_loss", 0.0)  # see get_mirror_loss()
        if self.mirror_loss and not (self.class_layers and "command" in self.extra_inputs):
            raise ValueError("'mirror_loss' needs 'class_layers' and a route")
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
            # Optional: the value network also gets the true place on the line of the turn, see get_extra(). It never drives
            self.value_sees_line = (self.model_config.get("whole_network") or {}).get("value_sees_line", False)
            num_line = len(LINE_SCALE) + NUM_SIZES if self.value_sees_line else 0
            self.value_net = CommandNetwork(obs_shape, conv_filters, num_extra + num_line, 1, **layers)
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
        if self.model_config.get("signal_layers", False):
            if "command" not in self.extra_inputs or "lane_change" not in self.extra_inputs:
                raise ValueError("'signal_layers' needs a route and 'lane_change_input: True'.")
            if self.model_config.get("signal_hidden_size") and any(name in layers for name in ("extra_layer", "joint_layers")):
                raise ValueError("'signal_hidden_size' does not work with 'extra_layer' or 'joint_layers'")
            for network in (self.policy_net, self.value_net):
                network.split_all(
                    self.model_config.get("signal_hidden_size"),
                    sum(self.observation_space[name].shape[0] for name in ("next_turn", "line", "wheel") if name in self.extra_inputs)
                    + (num_line if network is self.value_net else 0))
        elif self.model_config.get("signal_hidden_size"):
            raise ValueError("'signal_hidden_size' needs 'signal_layers'")

        # Optional: the car only learns in the two layers for a lane change, so it drives the same without a signal, or
        # only in the one that follows the lane. The value network does not drive, and learns everything
        self.train_only_signals = self.model_config.get("train_only_signals", False)
        self.train_only_follow = self.model_config.get("train_only_follow", False)
        # True, or "left" or "right" for only one of the two layers. See copy_changes_to_turns()
        self.train_only_turns = self.model_config.get("train_only_turns", False)
        if self.train_only_turns not in (False, True, "left", "right"):
            raise ValueError("Unknown 'train_only_turns': {}".format(self.train_only_turns))
        self.locks_images = bool(self.train_only_signals or self.train_only_follow or self.train_only_turns)
        if self.locks_images:
            if not self.model_config.get("signal_layers", False) or self.mirror_loss:
                raise ValueError("'train_only_...' needs 'signal_layers', without 'mirror_loss'")
            if self.train_only_signals + self.train_only_follow + bool(self.train_only_turns) > 1:
                raise ValueError("Choose one of 'train_only_signals', 'train_only_follow' and 'train_only_turns'")
            if self.train_only_turns and any(name in layers for name in ("extra_layer", "joint_layers")):
                raise ValueError("'train_only_turns' does not work with 'extra_layer' or 'joint_layers'")
            learning = (("change left", "change right") if self.train_only_signals
                        else ("left", "right") if self.train_only_turns is True
                        else (self.train_only_turns,) if self.train_only_turns else ("follow or straight",))
            for name, weights in self.policy_net.named_parameters():
                weights.requires_grad_(name.startswith(tuple(
                    "outputs.{}.".format(ALL_LAYERS.index(layer)) for layer in learning)))

        # Optional: all layers of the one network learn. 'image_lr': a learning rate of their own for the picture layers that
        # drive. 'renew_below': in the first update, the channels of the picture layers that are active in less than this
        # share of the pictures start again, see renew_silent(). 'exercise_size' and 'exercise_weight': the line exercise, as
        # in JunctionNetwork, from the picture layers of this network. Nothing that drives reads its guess
        self.whole_network = self.model_config.get("whole_network")
        self.line_exercise = None
        if self.whole_network:
            if self.locks_images or self.model_config.get("junction_layers") or not self.class_layers or not (
                    self.model_config.get("signal_layers", False)) or "next_turn" not in self.extra_inputs:
                raise ValueError("'whole_network' needs 'class_layers', 'signal_layers' and 'next_turn_input: True', without "
                                 "'train_only_...' and 'junction_layers'")
            if self.value_sees_line and "line_target" not in self.observation_space.spaces:
                raise ValueError("'value_sees_line' needs 'line_target: True'")
            self.register_buffer("is_renewed", torch.tensor(not self.whole_network.get("renew_below")))
            if self.whole_network.get("exercise_size"):
                if "line_target" not in self.observation_space.spaces:
                    raise ValueError("The line exercise needs 'line_target: True'")
                self.line_exercise = nn.Sequential(
                    nn.Linear(conv_filters[-1][0] + len(COMMANDS) + len(NEXT_TURNS), self.whole_network["exercise_size"]),
                    nn.ReLU(), nn.Linear(self.whole_network["exercise_size"], len(LINE_SCALE)))

        # Optional: 'hidden_size', 'exercise_size', 'exercise_weight' and 'renew_unused': in the first update, the results of
        # the copied picture layers that no picture uses get new weights. A network of its own drives inside the junctions and
        # learns. The present one drives everywhere else and is locked. See JunctionNetwork
        self.junction_net = None
        self.junction_layers = self.model_config.get("junction_layers")
        if self.junction_layers:
            if not self.model_config.get("signal_layers", False) or "next_turn" not in self.extra_inputs:
                raise ValueError("'junction_layers' needs 'signal_layers' and 'next_turn_input: True'")
            if self.locks_images or self.mirror_loss or any(name in layers for name in ("extra_layer", "joint_layers")):
                raise ValueError("'junction_layers' does not work with 'train_only_...', 'mirror_loss', 'extra_layer' or "
                                 "'joint_layers'")
            if self.junction_layers.get("exercise_size") and "line_target" not in self.observation_space.spaces:
                raise ValueError("The line exercise needs 'line_target: True'")
            self.junction_net = JunctionNetwork(
                obs_shape, conv_filters, num_extra, 2 * num_actions, self.junction_layers["hidden_size"],
                self.junction_layers.get("exercise_size"), self.model_config.get("extra_scale", 1.0))
            self.policy_net.requires_grad_(False)
            self.locks_images = True

        # Optional: 'blocks', 'hidden_size', 'by_lane' and 'sides', see TurnEyes. With 'by_lane', the lane after the turn
        # chooses its part: the farthest one if the next turn goes to the other side, as the navigator does. 'sides': the turns
        # that have eyes, by default the ones that learn. The eyes of a turn that does not learn are locked
        self.turn_eyes = None
        eyes = self.model_config.get("turn_eyes")
        if eyes:
            if not self.train_only_turns or not self.class_layers:
                raise ValueError("'turn_eyes' needs 'train_only_turns' and 'class_layers'")
            sides = eyes.get("sides", learning)
            if not set(learning) <= set(sides) <= {"left", "right"}:
                raise ValueError("Wrong 'sides' of 'turn_eyes': {}".format(sides))
            channels = self.observation_space["image"].shape[0] * NUM_LAYERS
            self.turn_eyes = nn.ModuleDict({side: TurnEyes(
                channels, num_extra, 2 * num_actions, eyes["blocks"], eyes["hidden_size"],
                self.model_config.get("extra_scale", 1.0), 2 if eyes.get("by_lane") else 1) for side in sides})
            for side, part in self.turn_eyes.items():
                part.requires_grad_(side in learning)

        # Optional: a right turn is driven as a left turn in a mirror, see get_view(). The layer for right turns and its eyes
        # start as copies of the ones for left turns
        self.mirror_right = self.model_config.get("mirror_right", False)
        # Optional: the copies start with this many times the steering, because right turns are tighter than left ones
        self.right_steering = self.model_config.get("right_steering", 1.0)
        if self.right_steering <= 0 or self.right_steering != 1.0 and not self.mirror_right:
            raise ValueError("'right_steering' has to be above 0 and needs 'mirror_right'")
        # Optional: added to the steering of the layer for right turns at the start, for the nearest and for the farthest
        # lane. With 'mirror_right' in the parts of 'turn_eyes', else in the last layer, see add_right_push()
        self.right_push = self.model_config.get("right_push")
        learns_right = self.whole_network or self.train_only_turns == "right"
        if self.right_push is not None and not (len(self.right_push) == 2 and learns_right and (
                len(self.turn_eyes["right"].parts) == 2 if self.mirror_right else "next_turn" in self.extra_inputs)):
            raise ValueError("'right_push' needs two numbers, 'train_only_turns: \"right\"' or 'whole_network', and the next turn. "
                             "With 'mirror_right' it needs 'by_lane' in 'turn_eyes'")
        if self.mirror_right and (self.turn_eyes is None or set(self.turn_eyes) != {"left", "right"}
                                  or self.train_only_turns != "right" or "line" in self.extra_inputs):
            raise ValueError("'mirror_right' needs 'turn_eyes' for both sides and 'train_only_turns: \"right\"', without 'line'")

        # Optional: 'cost' and 'ramp_decisions', see get_steering_steps() and ppo_trainer.py
        self.smooth_steering = self.model_config.get("smooth_steering")
        if self.smooth_steering and not self.train_only_follow:
            raise ValueError("'smooth_steering' needs 'train_only_follow'")

    def load_with_new_inputs(self, network):
        """
        The weights of a trained network that may have less inputs. The new ones have to be the last. Their weights
        are 0, so that the outputs stay the same until the training needs them. With 'signal_layers', each last layer
        starts as a copy of the one of the trained network. The hidden parts of 'signal_hidden_size' add 0 at first
        """
        if self.extra_inputs[:len(network.extra_inputs)] != network.extra_inputs:
            raise ValueError("Other inputs: {} and {}".format(network.extra_inputs, self.extra_inputs))
        weights = dict(network.state_dict())
        if self.model_config.get("signal_layers", False) and not network.model_config.get("signal_layers", False):
            for part in ("policy_net", "value_net"):
                for name in ("weight", "bias"):
                    old = weights.pop("{}.output.{}".format(part, name))
                    for number in range(len(getattr(self, part).outputs)):
                        weights["{}.outputs.{}.{}".format(part, number, name)] = old
        if self.model_config.get("signal_hidden_size") and not network.model_config.get("signal_hidden_size"):
            weights.update({name: own for name, own in self.state_dict().items() if ".hidden" in name})
        if self.extra_inputs != network.extra_inputs or (
                getattr(self, "value_sees_line", False) and not getattr(network, "value_sees_line", False)):
            for name, own in self.state_dict().items():
                old = weights.get(name)
                if old is not None and own.ndim == old.ndim > 1 and own.shape[1] > old.shape[1]:
                    weights[name] = torch.zeros_like(own)
                    weights[name][:, :old.shape[1]] = old
        is_new = self.junction_net is not None and getattr(network, "junction_net", None) is None
        if is_new:
            weights.update({name: own for name, own in self.state_dict().items() if name.startswith("junction_net.")})
        if self.whole_network:
            weights.update({name: own for name, own in self.state_dict().items()
                            if name.startswith(("line_exercise.", "is_renewed")) and name not in weights})
        if self.turn_eyes is not None:
            weights.update({name: own for name, own in self.state_dict().items()
                            if name.startswith("turn_eyes.") and name not in weights})
        self.load_state_dict(weights)  # stops here if a part is missing
        if is_new:
            self.copy_to_junctions()
        if self.train_only_turns and not network.model_config.get("train_only_turns", False):
            self.copy_changes_to_turns()
        if self.mirror_right and not getattr(network, "mirror_right", False):
            self.copy_left_to_right()
        elif self.right_push and not self.mirror_right and not network.model_config.get("right_push"):
            self.add_right_push()

    def add_right_push(self):
        """The next turn chooses the lane, as for the navigator: to the farthest one if it goes left"""
        nearest, farthest = self.right_push
        sizes = [self.observation_space[name].shape[0] for name in self.extra_inputs]
        first = sum(sizes[self.extra_inputs.index("next_turn"):])  # counted from the last input
        with torch.no_grad():
            layer = self.policy_net.outputs[ALL_LAYERS.index("right")]
            layer.bias[1] += nearest  # the steering is the second action
            next_left = layer.weight.shape[1] - first + NEXT_TURNS.index("left")
            layer.weight[1, next_left] += (farthest - nearest) / self.policy_net.extra_scale

    def copy_left_to_right(self):
        """The layer for right turns and its eyes become copies of the ones for left. "right" is for them what "left" was"""
        left, right = (COMMANDS.index(side) for side in ("left", "right"))
        with torch.no_grad():
            for network in (self.policy_net, self.value_net):
                turn = network.outputs[ALL_LAYERS.index("right")]
                turn.load_state_dict(network.outputs[ALL_LAYERS.index("left")].state_dict())
                for layer in (turn, getattr(turn, "hidden", None)):
                    if layer is not None:
                        first = layer.weight.shape[1] - network.num_inputs  # the directions are the first of the other numbers
                        layer.weight[:, first + right] = layer.weight[:, first + left]
            eyes = self.turn_eyes["right"]
            eyes.load_state_dict(self.turn_eyes["left"].state_dict())
            for part in eyes.parts:
                part[0].weight[:, eyes.num_shares + right] = part[0].weight[:, eyes.num_shares + left]
            # In the weights, not after the network, so that the steps of the training keep their size
            turn = self.policy_net.outputs[ALL_LAYERS.index("right")]
            for layer in (turn, getattr(turn, "hidden_output", None), *(part[2] for part in eyes.parts)):
                if layer is not None:
                    layer.weight[1] *= self.right_steering  # the steering is the second action
                    if layer.bias is not None:
                        layer.bias[1] *= self.right_steering
            for part, push in zip(eyes.parts, self.right_push or ()):
                part[2].bias[1] -= push  # to the left in the mirror

    def get_view(self, obs):
        """
        With 'mirror_right': in a right turn, the networks see the pictures and the next turn as in a mirror, and
        turn_back() changes the side of the steering. The direction stays "right", so that it has its own layer
        """
        if not self.mirror_right:
            return obs
        rows = self.get_rows_of(obs, "right")
        if not rows.any():
            return obs
        images = obs["image"]
        images = self.pictures[images] if images.ndim == 2 else images.clone()
        images[rows] = mirror_packed(images[rows][:, :, self.model_config["mirror_cameras"]])
        next_turn = obs["next_turn"].clone()
        next_turn[rows] = next_turn[rows][:, [1, 0, 2, 3]]
        view = {**obs, "image": images, "next_turn": next_turn}
        if "wheel" in obs:
            view["wheel"] = torch.where(rows[:, None], -obs["wheel"], obs["wheel"])
        return view

    def turn_back(self, outputs, obs):
        """See get_view()"""
        if not self.mirror_right:
            return outputs
        side = torch.ones_like(outputs)
        side[self.get_rows_of(obs, "right"), 1] = -1  # the steering is the second action. Its randomness stays the same
        return outputs * side

    @staticmethod
    def get_rows_of(obs, side):
        """The decisions in a turn to this side. A signal for a lane change is more important"""
        return (obs["command"][:, COMMANDS.index(side)] > 0) & (obs["lane_change"].sum(1) == 0)

    def copy_changes_to_turns(self):
        """
        The last layers for a turn start as copies of the ones for a lane change to the same side. The direction, for
        example "left", gives them the same output as "follow" and the signal to the left give the copied layer
        """
        sizes = [self.observation_space[name].shape[0] for name in self.extra_inputs]
        first = {name: sum(sizes[i:]) for i, name in enumerate(self.extra_inputs)}  # counted from the last input
        with torch.no_grad():
            for network in (self.policy_net, self.value_net):
                for number, side in enumerate(("left", "right")):
                    turn = network.outputs[ALL_LAYERS.index(side)]
                    turn.load_state_dict(network.outputs[ALL_LAYERS.index("change " + side)].state_dict())
                    for layer in (turn, getattr(turn, "hidden", None)):
                        if layer is not None:
                            command, signal = layer.weight.shape[1] - first["command"], layer.weight.shape[1] - first["lane_change"]
                            layer.weight[:, command + COMMANDS.index(side)] = (
                                layer.weight[:, command + COMMANDS.index("follow")] + layer.weight[:, signal + number])

    def copy_to_junctions(self):
        """
        The network for the junctions starts as a copy: its picture layers, the last layers for left and right, and for
        straight the one that follows the lane. It gives the same output for "straight" as this one for "follow"
        """
        sizes = [self.observation_space[name].shape[0] for name in self.extra_inputs]
        with torch.no_grad():
            self.junction_net.features.load_state_dict(self.policy_net.features.state_dict())
            for layer, name in zip(self.junction_net.outputs, JUNCTION_LAYERS):
                number = 0 if name == "straight" else ALL_LAYERS.index(name)
                layer.load_state_dict(self.policy_net.outputs[number].state_dict())
                if name == "straight":
                    for part in (layer, layer.hidden):
                        first = part.weight.shape[1] - sum(sizes)  # the directions are the first of the other numbers
                        part.weight[:, first + COMMANDS.index(name)] = part.weight[:, first + COMMANDS.index("follow")]

    def find_used(self):
        """Which results of the picture layers for the junctions are above 0 in at least one of the pictures of this update"""
        used = 0
        with torch.no_grad():
            for rows in torch.arange(len(self.pictures), device=self.pictures.device).split(VALUE_CHUNK_SIZE):
                rows = (rows[:, None] + torch.arange(1 - self.num_frames, 1, device=rows.device)).clamp(min=0)
                used = used + (self.junction_net.features(self.prepare(rows)).flatten(1) > 0).sum(0)
        return used > 0

    def get_activity(self, network):
        """For each convolution: the share of the pictures of this update in which each channel is above 0 anywhere"""
        counts = []
        with torch.no_grad():
            for rows in torch.arange(len(self.pictures), device=self.pictures.device).split(VALUE_CHUNK_SIZE):
                stack = (rows[:, None] + torch.arange(1 - self.num_frames, 1, device=rows.device)).clamp(min=0)
                result, number = self.prepare(stack), 0
                for layer in network.features:
                    result = layer(result)
                    if isinstance(layer, nn.ReLU):
                        active = (result.flatten(2).amax(2) > 0).sum(0)
                        if number == len(counts):
                            counts.append(active)
                        else:
                            counts[number] += active
                        number += 1
        return [count / len(self.pictures) for count in counts]

    def renew_silent(self):
        """
        Once, in the first update. A channel that is never above 0 gets no gradients, so it can never learn again. These get
        new random weights, and nothing reads them at first: the car drives the same, and the next layers learn to use them
        """
        if self.is_renewed or self.pictures is None:
            return
        renewed = []
        with torch.no_grad():
            for network in (self.policy_net, self.value_net):
                layers = [layer for layer in network.features if isinstance(layer, nn.Conv2d)]
                silent = [share < self.whole_network["renew_below"] for share in self.get_activity(network)]
                for number, (layer, channels) in enumerate(zip(layers, silent)):
                    new = nn.init.xavier_uniform_(torch.empty_like(layer.weight))
                    layer.weight[channels], layer.bias[channels] = new[channels], 0.0
                    readers = [layers[number + 1]] if number + 1 < len(layers) else [
                        part for output in network.outputs for part in (output, getattr(output, "hidden", None))
                        if part is not None]
                    for reader in readers:
                        reader.weight[:, :len(channels)][:, channels] = 0.0
                renewed.append([int(channels.sum()) for channels in silent])
            self.is_renewed.fill_(True)
        print("Channels that start again in each picture layer: {} (driving), {} (value)".format(*renewed), flush=True)

    def in_junction(self, obs):
        """Which decisions the network for the junctions takes: the ones with a direction and without a signal"""
        return (obs["command"][:, COMMANDS.index("follow")] == 0) & (obs["lane_change"].sum(1) == 0)

    def run_policy(self, obs):
        """The network that drives, chosen for each decision"""
        if self.junction_net is None:
            view = self.get_view(obs)
            return self.turn_back(self.add_eyes(self.run(self.policy_net, view), view), obs)
        rows = self.in_junction(obs)
        if rows.all() or not rows.any():
            return self.run(self.junction_net if rows.any() else self.policy_net, obs)
        names = ["image"] + self.extra_inputs
        inside = self.run(self.junction_net, {name: obs[name][rows] for name in names})
        outputs = inside.new_zeros(len(rows), inside.shape[1])
        outputs[rows] = inside
        outputs[~rows] = self.run(self.policy_net, {name: obs[name][~rows] for name in names})
        return outputs

    def add_eyes(self, outputs, obs):
        """The outputs of the last layers, and in the turns also the part of TurnEyes"""
        if self.turn_eyes is None:
            return outputs
        extra = torch.cat([obs[name].float() for name in self.extra_inputs], dim=1)
        for side, eyes in self.turn_eyes.items():
            rows = self.get_rows_of(obs, side)
            if rows.any():
                newest = obs["image"][rows][:, -1]
                newest = self.pictures[newest] if newest.ndim == 1 else newest
                goal = None
                if len(eyes.parts) == 2:
                    is_mirrored = self.mirror_right and side == "right"
                    goal = obs["next_turn"][rows][:, NEXT_TURNS.index(side if is_mirrored else OTHER_SIDE[side])].long()
                part = eyes(unpack_layers(newest, self.class_table), extra[rows], goal)
                outputs = outputs.index_put((rows.nonzero()[:, 0],), part, accumulate=True)
        return outputs

    def measure_eyes(self):
        """Once, in the first update. The eyes still add 0 then, so the car drives the same"""
        for eyes in self.turn_eyes.values():
            if not eyes.is_measured and self.pictures is not None:
                with torch.no_grad():
                    eyes.measure(torch.cat([eyes.get_shares(unpack_layers(pictures, self.class_table))
                                            for pictures in self.pictures.split(VALUE_CHUNK_SIZE)]))

    def raise_randomness(self, extra_log_std):
        """
        Adds this number to the logarithm of the standard deviation of each action: more random actions. Last layers that
        are locked stay the same
        """
        network = self.policy_net
        if self.junction_net is not None:
            outputs = self.junction_net.outputs
        elif not isinstance(network, CommandNetwork):
            outputs = [network[-2]]
        else:
            outputs = network.outputs if network.num_commands or network.has_all_layers else [network.output]
        with torch.no_grad():
            for output in (layer for layer in outputs if layer.bias.requires_grad):
                output.bias[self.action_space.shape[0]:] += extra_log_std

    def raise_turn_randomness(self, extra_log_std):
        """As raise_randomness(), but only for the steering in turns: one number for left and one for right"""
        if not self.policy_net.has_all_layers:
            raise ValueError("'extra_turn_log_std' needs 'signal_layers'")
        with torch.no_grad():
            for side, extra in zip(("left", "right"), extra_log_std):
                self.policy_net.outputs[ALL_LAYERS.index(side)].bias[self.action_space.shape[0] + 1] += extra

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

    def get_extra(self, network, obs):
        """
        The inputs next to the pictures. With 'value_sees_line', the value network, which only judges in the training, also
        gets the true place on the line of the turn, and how far beside and how turned away the car is to either side
        """
        extra = [obs[name].float() for name in self.extra_inputs]
        if self.value_sees_line and network is not self.policy_net:
            extra += [obs["line_target"], obs["line_target"][:, :NUM_SIZES].abs()]
        return torch.cat(extra, dim=1)

    def run(self, network, obs):
        images = self.prepare(obs["image"] if self.extra_inputs else obs)
        if self.extra_inputs:
            return network(images, self.get_extra(network, obs))
        return network(images)

    def _forward(self, batch, **kwargs):
        return {Columns.ACTION_DIST_INPUTS: self.run_policy(batch[Columns.OBS])}

    def _forward_train(self, batch, **kwargs):
        # Both networks get the same images. One convolution with the filters of both gives the same
        # numbers as two, but reads the images only once. This is the slowest layer
        obs = self.get_view(batch[Columns.OBS])
        images = self.prepare(obs["image"] if self.extra_inputs else obs)
        if self.junction_net is not None:
            return self.train_junctions(batch, images)
        if self.whole_network:
            self.renew_silent()
        first = [self.get_layers(network)[1] for network in (self.policy_net, self.value_net)]
        policy, value = nn.functional.conv2d(
            images,
            torch.cat([layer.weight for layer in first]),
            torch.cat([layer.bias for layer in first]),
            stride=first[0].stride,
        ).split(first[0].out_channels, dim=1)
        if self.locks_images:
            policy = policy.detach()  # no gradients for the locked layers
        if self.line_exercise is not None:
            features = self.policy_net.features[2:](policy)
            extra = torch.cat([obs[name].float() for name in self.extra_inputs], dim=1)
            result = {Columns.ACTION_DIST_INPUTS: self.policy_net.combine(features, extra), Columns.EMBEDDINGS: value}
            rows = self.in_junction(obs)
            if rows.any():
                guess = self.line_exercise(torch.cat(
                    [features.flatten(1)[rows], obs["command"][rows], obs["next_turn"][rows]], dim=1))
                result.update(line_error=guess - obs["line_target"][rows], line_rows=rows)
            return result
        if self.turn_eyes is not None:
            self.measure_eyes()
        outputs = self.add_eyes(self.run_after_first(self.policy_net, obs, policy), obs)
        return {Columns.ACTION_DIST_INPUTS: self.turn_back(outputs, obs), Columns.EMBEDDINGS: value}

    def train_junctions(self, batch, images):
        """
        Only the decisions inside the junctions need the network for the junctions. The locked network has taken the other
        ones, and gives the same outputs again as while driving
        """
        if self.junction_layers.get("renew_unused") and self.pictures is not None and not self.junction_net.is_renewed:
            self.junction_net.start_new_features(self.find_used())
            self.junction_net.is_renewed.fill_(True)
        obs = batch[Columns.OBS]
        rows = self.in_junction(obs)
        outputs = batch.get(Columns.ACTION_DIST_INPUTS)
        if outputs is None:
            with torch.no_grad():
                outputs = self.run(self.policy_net, obs)
        outputs = outputs.detach().clone()
        result = {Columns.EMBEDDINGS: self.value_net.features[1](images)}
        if rows.any():
            inside = {name: value[rows] for name, value in obs.items()}
            features = self.junction_net.features[1:](images[rows])
            extra = torch.cat([inside[name].float() for name in self.extra_inputs], dim=1)
            outputs[rows] = self.junction_net.combine(features, extra)
            if self.junction_net.exercise is not None:
                result["line_error"] = self.junction_net.guess_line(features, inside) - inside["line_target"]
                result["line_rows"] = rows
        return {**result, Columns.ACTION_DIST_INPUTS: outputs}

    def mirror(self, obs):
        """The same situation as in a mirror: left and right change places in the pictures and in the directions"""
        images = obs["image"]
        images = self.pictures[images] if images.ndim == 2 else images
        mirrored = {**obs, "image": mirror_packed(images[:, :, self.model_config["mirror_cameras"]])}
        order = [COMMANDS.index({"left": "right", "right": "left"}.get(name, name)) for name in COMMANDS]
        mirrored["command"] = obs["command"][:, order]
        if "lane_change" in obs:
            mirrored["lane_change"] = obs["lane_change"].flip(1)
        if "next_turn" in obs:
            mirrored["next_turn"] = obs["next_turn"][:, [1, 0, 2, 3]]
        for name in ("line", "wheel"):
            if name in obs:
                mirrored[name] = -obs[name]
        return mirrored

    def get_mirror_loss(self, obs, outputs, values):
        """
        How different the car drives in a mirrored situation, where it should steer the same to the other side
        and expect the same reward. 'outputs' and 'values' are the ones of the real situation. The difference of
        the actions is measured in standard deviations.
        """
        mirrored = self.mirror(obs)
        side = outputs.new_ones(outputs.shape[1])
        side[1] = -1  # the steering. The standard deviations stay the same
        num_actions = outputs.shape[1] // 2
        difference = outputs - side * self.run(self.policy_net, mirrored)
        std = outputs[:, num_actions:].detach().exp()
        actions = (difference[:, :num_actions] / std) ** 2 + difference[:, num_actions:] ** 2
        return actions.sum(1).mean(), ((values - self.run(self.value_net, mirrored).squeeze(-1)) ** 2).mean()

    def get_steering_steps(self, batch, outputs):
        """
        How much the steering of the network, without the random part, changes from one decision to the next of the same
        drive, squared. Only where the car follows the lane at both. 'outputs' are the ones of the first decision
        """
        obs = batch[Columns.OBS]
        rows = obs["has_next"].bool() & (obs["lane_change"].sum(1) == 0) & (obs["next_lane_change"].sum(1) == 0)
        if Columns.LOSS_MASK in batch:
            rows = rows & batch[Columns.LOSS_MASK]
        following = {name: obs["next_" + name] for name in ["image"] + self.extra_inputs}
        steps = (outputs[:, 1] - self.run(self.policy_net, following)[:, 1]) ** 2  # the steering is the second action
        return (steps * rows).sum() / rows.sum().clamp(min=1)

    @staticmethod
    def get_layers(network):
        return network.features if isinstance(network, CommandNetwork) else network

    def run_after_first(self, network, obs, first):
        """The rest of a network, from the result of its first convolution"""
        rest = self.get_layers(network)[2:](first)
        if not self.extra_inputs:
            return rest
        return network.combine(rest, self.get_extra(network, obs))

    def split(self, obs):
        if self.extra_inputs:
            names = ["image"] + self.extra_inputs + (["line_target"] if self.value_sees_line else [])
            return [dict(zip(names, chunk)) for chunk in zip(*(obs[name].split(VALUE_CHUNK_SIZE) for name in names))]
        return obs.split(VALUE_CHUNK_SIZE)

    def compute_values(self, batch, embeddings=None):
        obs = batch[Columns.OBS]

        if Postprocessing.VALUE_TARGETS in batch:
            if embeddings is None:
                return self.run(self.value_net, self.get_view(obs)).squeeze(-1)
            return self.run_after_first(self.value_net, self.get_view(obs), embeddings).squeeze(-1)

        # No targets yet: RLlib is computing them for whole episodes, before the update. This needs
        # no gradients. The values are kept in the batch, because the value loss clips around them.
        with torch.no_grad():
            values = torch.cat([
                self.run(self.value_net, self.get_view(chunk)).squeeze(-1)
                for chunk in self.split(obs)
            ])
        batch[Columns.VF_PREDS] = values
        return values
