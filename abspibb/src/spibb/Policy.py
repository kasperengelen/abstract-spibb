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

import pickle
from fractions import Fraction
from pathlib import Path
from typing import Literal

import numpy as np

from abspibb.src.benchmarks.MDP import MDP
from abspibb.src.datatypes import PROBABILITY_DTYPE


class Policy:
    """
        Encodes a stochastic policy.
    """
    def __init__(self, mapping: dict[int, dict[int, Fraction]]):
        """
            Constructor.

            The probabilities should sum to one.

        Parameters
        ----------
        mapping
            Maps states on a dict. Each such dict maps actions onto a probability.
        """
        self.mapping = mapping

    def get_action_prob(self, state: int, action: int) -> Fraction:
        # we have a sparse representation. Any action that is not present has probability zero.
        if action not in self.mapping[state]:
            return Fraction(0)

        return self.mapping[state][action]

    def get_distribution_for_state(self, state: int) -> dict[int, Fraction]:
        """
            Retrieve the distribution over actions for the specified state.
        """
        return self.mapping[state]

    def get_states(self) -> set[int]:
        """
            Retrieve the set of states for which the policy is defined.
        """
        return set(self.mapping.keys())

    def __eq__(self, other):
        return self.mapping == other.mapping


def save_policy_to_file(file: Path, policy: Policy) -> None:
    """
        Pickle the specified policy and store it in a file.
    """
    with open(file, 'wb') as f_in:
        pickle.dump(obj=policy, file=f_in)


def read_policy_from_file(file: Path) -> Policy:
    """
        Read the pickled policy from file.
    """
    with open(file, 'rb') as f_in:
        policy = pickle.load(f_in)

    return policy


def save_policy_list_to_file(file: Path, policy_list: list[Policy]):
    """
        Pickle the specified list of policies and store it in a file.
    """
    with open(file, 'wb') as f_in:
        pickle.dump(obj=policy_list, file=f_in)


def read_policy_list_from_file(file: Path) -> list[Policy]:
    """
        Read the pickled list of policies from file.
    """
    with open(file, 'rb') as f_in:
        policy_list = pickle.load(f_in)

    return policy_list


def policy_to_numpy(policy: Policy, num_states: int, num_actions: int) -> np.ndarray[tuple[Literal[2]], np.dtype[np.float32]]:
    """
        Given a policy object, create a SxA numpy array that encodes the same stochastic policy.

        Note: this is only guaranteed to work with consecutive states and actions,
            - S = {0, ..., |S| - 1},
            - A = {0, ..., |A| - 1}.
    """
    # create dense SxA representation
    np_policy = np.zeros(shape=(num_states, num_actions), dtype=PROBABILITY_DTYPE)

    # go over the sparse values and assign
    for state in policy.mapping:
        for action in policy.mapping[state]:
            prob = policy.get_action_prob(state=state, action=action)
            np_policy[state, action] = float(prob)

    return np_policy


def make_uniform_policy(mdp: MDP) -> Policy:
    """
        Create a uniformly random stochastic policy.
    """
    mapping = dict()
    for state in range(mdp.get_num_states()):
        mapping[state] = dict()
        num_actions = mdp.get_num_actions()
        for action in range(num_actions):
            mapping[state][action] = Fraction(1, num_actions)

    return Policy(mapping)
