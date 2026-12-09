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
import pickle
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import json

import numpy as np


class PolicyType(Enum):
    PPO = 1
    RAND = 2
    UNKNOWN = 3


@dataclass
class EpidemDataset:
    """
        Dataset for the epidemiology experiments.

        Transitions is an array where each element is an (s,a,s'). All elements represented by integers.
        Rewards is an array of float rewards.
        The reached states dictionary maps state identifiers to state ndarrays.

        Metadata is a dict with entries:
            - 'num_actions': number of actions used during dataset generation
    """
    transitions: np.ndarray
    rewards: np.ndarray
    reached_states: dict[int, np.ndarray]
    metadata: dict
    policy_type: PolicyType = PolicyType.UNKNOWN



def read_epidem_dataset(file: Path) -> EpidemDataset:
    """
        Read a dataset from file.

        The path for the transitions will be "<file>_transitions.numpy".
        The path for the reward will be "<file>_rewards.numpy".
        The path for the reached states will be "<file>_reached.numpy".
        The path for the metadata will be "<file>_metadata.json".
    """

    print(f"Currently in folder '{os.getcwd()}'")
    print(f"Reading '{file}'")

    transitions_path = file.with_name(f"{file.name}_transitions.numpy")
    rewards_path = file.with_name(f"{file.name}_rewards.numpy")
    reached_path = file.with_name(f"{file.name}_reached.numpy")
    metadata_path = file.with_name(f"{file.name}_metadata.json")

    print(f"\tReading '{transitions_path.absolute()}'.")
    print(f"\tReading '{rewards_path.absolute()}'.")
    print(f"\tReading '{reached_path.absolute()}'.")
    print(f"\tReading '{metadata_path.absolute()}'.")

    # read and re-shape into (N, 3)
    transitions = np.fromfile(transitions_path, dtype=int).reshape(-1, 3)
    rewards = np.fromfile(rewards_path, dtype=float)

    with open(reached_path, "rb") as reached_file:
        reached = pickle.load(reached_file)

    if metadata_path.is_file():
        with open(metadata_path, "r") as metadata_file:
            metadata = json.load(metadata_file)
    else:
        metadata = dict()
        metadata["num_actions"] = None
        metadata["seed"] = None

    print("\tRetrieved transitions with shape:", transitions.shape)
    print("\tRetrieved rewards with shape:", rewards.shape)
    print("\tRetrieved reached of type:", type(reached))
    print("\tNum actions in dataset:", metadata["num_actions"])

    return EpidemDataset(transitions=transitions, rewards=rewards, reached_states=reached, metadata=metadata)


def write_epidem_dataset(file: Path, data: EpidemDataset):
    """
        Save dataset to file.

        The path for the transitions will be "<file>_transitions.numpy".
        The path for the reward will be "<file>_rewards.numpy".
        The path for the reached states will be "<file>_reached.numpy".
        The path for the metadata will be "<file>_metadata.json".
    """

    transitions_path = file.with_name(f"{file.name}_transitions.numpy")
    rewards_path = file.with_name(f"{file.name}_rewards.numpy")
    reached_path = file.with_name(f"{file.name}_reached.numpy")
    metadata_path = file.with_name(f"{file.name}_metadata.json")

    print(f"Writing '{transitions_path}'.")
    print(f"\tSaving transitions:", data.transitions.shape)
    print(f"\tSaving rewards:", data.rewards.shape)
    print(f"\tSaving reached states:", type(data.reached_states))

    print(f"Writing transitions to '{transitions_path}'.")
    data.transitions.tofile(transitions_path)

    print(f"Writing rewards to '{rewards_path}'.")
    data.rewards.tofile(rewards_path)

    print(f"Writing reached states to '{reached_path}'.")
    with open(reached_path, "wb") as reached_file:
        pickle.dump(data.reached_states, file=reached_file)

    with open(metadata_path, "w") as metadata_file:
        json.dump(data.metadata, fp=metadata_file)
