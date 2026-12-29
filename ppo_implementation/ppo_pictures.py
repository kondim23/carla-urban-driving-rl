#!/usr/bin/env python

"""
Each picture is stored once. The environment returns only the newest pictures of a step, and the last
ones of the same drive are added here, just before the network needs them.
"""

import numpy as np
import torch

from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns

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
NUM_LAYERS = len(CLASS_GROUPS) + 1
MAX_PACKED = 8 ** 4 - 1

GROUP_OF_CLASS = np.full(256, len(CLASS_GROUPS), dtype=np.int16)
for number, classes in enumerate(CLASS_GROUPS):
    GROUP_OF_CLASS[list(classes)] = number


def pack_classes(image):
    """
    From class numbers [..., height, width] to one number for each 2x2 pixels: 3 bits for the group of
    each pixel. This is half the size of the image, and nothing that the network uses is lost.
    """
    height, width = image.shape[-2:]
    if height % 2 or width % 2:  # repeat the last row or column
        no_pad = [(0, 0)] * (image.ndim - 2)
        image = np.pad(image, no_pad + [(0, height % 2), (0, width % 2)], mode="edge")
    groups = GROUP_OF_CLASS[image]
    return (groups[..., 0::2, 0::2] | groups[..., 0::2, 1::2] << 3
            | groups[..., 1::2, 0::2] << 6 | groups[..., 1::2, 1::2] << 9)


def mirror_packed(packed):
    """The packed picture as in a mirror: the columns in the other order, and both columns of each 2x2 pixels changed"""
    packed = packed.flip(-1)
    return (packed & 0o0707) << 3 | (packed >> 3) & 0o0707


def share_table():
    """For each layer and packed number: the share of the 2x2 pixels that belong to the layer"""
    numbers = torch.arange(MAX_PACKED + 1)
    pixels = torch.stack([numbers >> 3 * i & 7 for i in range(4)])
    return torch.stack([(pixels == layer).float().mean(dim=0) for layer in range(NUM_LAYERS)])


def unpack_layers(packed, table, padding=(0, 0, 0, 0)):
    """
    From [batch, channels, height, width] to one layer per group, with zeros around the picture
    (left, right, top, bottom). Writes each layer directly in its place, without copies in between.
    """
    left, right, top, bottom = padding
    batch, channels, height, width = packed.shape
    layers = table.new_zeros(batch, len(table) * channels, top + height + bottom, left + width + right)
    packed = packed.long()
    for i, shares in enumerate(table):
        layers[:, i * channels:(i + 1) * channels, top:top + height, left:left + width] = shares[packed]
    return layers


def get_next(items, length):
    """
    For each decision, the inputs of the next one of the same drive. Not for the last two: RLlib adds one more to
    each part of a drive before an update, which has no action
    """
    rows = np.minimum(np.arange(length) + 1, length - 1)
    return {**{"next_" + name: np.asarray(values)[rows] for name, values in items.items()},
            "has_next": np.arange(length) < length - 2}


class StackPictures(ConnectorV2):
    """
    Adds the last pictures of the same drive to the newest ones. At the start, the first one is repeated.

    Before an action, the network gets the pictures themselves. Before an update, all pictures go into
    one table, and each observation only has the row numbers of its pictures in it.
    """

    def __init__(self, input_observation_space=None, input_action_space=None, *, num_frames, for_update=False):
        super().__init__(input_observation_space, input_action_space)
        self.num_frames = num_frames
        self.for_update = for_update

    def __call__(self, *, rl_module, batch, episodes, **kwargs):
        if self.for_update:
            return self.add_table(rl_module[DEFAULT_MODULE_ID], batch, episodes)

        for episode in episodes:
            observations = episode.observations.data  # all that this part of the drive still has
            rows = np.maximum(np.arange(-self.num_frames, 0) + len(observations), 0)
            newest = observations[-1]
            if isinstance(newest, dict):
                images = np.stack([observations[row]["image"] for row in rows])
                self.add_batch_item(batch, Columns.OBS, {**newest, "image": images}, episode)
            else:
                self.add_batch_item(batch, Columns.OBS, np.stack([observations[row] for row in rows]), episode)
        return batch

    def add_table(self, module, batch, episodes):
        table, start = [], 0
        for episode in episodes:
            first, length = episode.observations.lookback, len(episode)
            observations = episode.observations.data
            has_more = isinstance(observations, dict)  # other inputs next to the image
            table.append((observations["image"] if has_more else observations)[:first + length])
            rows = np.arange(first, first + length)[:, None] + np.arange(1 - self.num_frames, 1)
            items = start + np.maximum(rows, 0)
            if has_more:
                items = {**{name: values[first:first + length] for name, values in observations.items()},
                         "image": items}
                if getattr(module, "smooth_steering", None):
                    items = {**items, **get_next(items, length)}
            self.add_n_batch_items(batch, Columns.OBS, items, length, episode)
            start += first + length

        module.pictures = torch.from_numpy(np.concatenate(table)).to(module.class_table.device)
        return batch
