"""
    MIT License

    Copyright (c) 2025 Kasper Engelen, Marnix Suilen, Guillermo A. Pérez

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from abspibb.src.datatypes import TRANSITIONS_DTYPE, REWARDS_DTYPE


@dataclass
class Dataset:
    """
        Encodes a dataset. The state transitions and rewards share the same index.
    """
    state_transitions: np.ndarray[tuple[Literal[3]], np.dtype[TRANSITIONS_DTYPE]]  # (s,a,s') transitions
    rewards: np.ndarray[tuple[Literal[1]], np.dtype[REWARDS_DTYPE]]  # float reward for every step in the dataset


def read_dataset(file: Path) -> Dataset:
    """
        Read a dataset from file.

        The path for the transitions will be "<file>_transitions".
        The path for the reward will be "<file>_rewards".
    """

    print(f"Currently in folder '{os.getcwd()}'")

    transitions_path = file.with_name(f"{file.name}_transitions")
    rewards_path = file.with_name(f"{file.name}_rewards")

    print(f"Reading '{transitions_path.absolute()}'.")
    print(f"Reading '{rewards_path.absolute()}'.")

    # read and re-shape into (N, 3)
    transitions = np.fromfile(transitions_path, dtype=TRANSITIONS_DTYPE).reshape(-1, 3)
    rewards = np.fromfile(rewards_path, dtype=REWARDS_DTYPE)

    print("Retrieved transitions:", transitions.shape)
    print("Retrieved rewards:", rewards.shape)

    return Dataset(state_transitions=transitions, rewards=rewards)


def write_dataset(file: Path, data: Dataset):
    """
        Save dataset to file.

        The path for the transitions will be "<file>_transitions".
        The path for the reward will be "<file>_rewards".
    """

    transitions_path = file.with_name(f"{file.name}_transitions")
    rewards_path = file.with_name(f"{file.name}_rewards")

    print("Saving transitions:", data.state_transitions.shape)
    print("Saving rewards:", data.rewards.shape)

    print(f"Writing transitions to '{transitions_path}'.")
    data.state_transitions.tofile(transitions_path)

    print(f"Writing rewards to '{rewards_path}'.")
    data.rewards.tofile(rewards_path)
