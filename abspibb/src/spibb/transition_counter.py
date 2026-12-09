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

from typing import Annotated, TypeVar, Literal, Optional

import numpy as np
from numpy import dtype

from abspibb.src.abstractions.abstraction import Abstraction
from abspibb.src.datatypes import TRANSITION_COUNT_TYPE, REWARD_SUM_TYPE
from abspibb.src.spibb.dataset import TRANSITIONS_DTYPE, REWARDS_DTYPE
from abspibb.src.spibb.uncertainty_set import UncertaintySet


class TransitionCounter:
    """
        Class that counts the transitions in a dataset, and computes the transition probabilities
        and uncertainty set.

        This is more efficient than re-counting the transitions every time. The behaviour is exactly the same
        as the "instantiate_mle" function.
    """
    def __init__(self, num_states: int, num_actions: int, do_abstraction: bool):
        self.num_states = num_states
        self.num_actions = num_actions
        self.transition_counts = np.zeros((num_states, num_actions, num_states), dtype=TRANSITION_COUNT_TYPE)
        self.reward_sums = np.zeros((num_states, num_actions, num_states), dtype=REWARD_SUM_TYPE)
        self.do_abstraction = do_abstraction

    def get_num_sa_pairs(self) -> int:
        """
            Determine the number of sa pairs that the transition counter is keeping track of. This quantity
            is fixed and never updated.
        """

        return self.num_states * self.num_actions

    def update(self, transitions: np.ndarray[tuple[Literal["3"]], dtype[int]],
               rewards: np.ndarray[tuple[Literal["1"]], dtype[int]],
               abstraction: Optional[Abstraction]):
        """
            Update the counters given the transitions and rewards.
        """
        # sanity check
        if self.do_abstraction:
            assert abstraction is not None, ("Error: Transition counter is marked as abstract, but non-abstract "
                                             "transitions were received!")
        else:
            assert abstraction is None, ("Error: Transition counter is marked as non-abstract, but abstract transitions "
                                         "were received!")

        assert transitions.shape[0] == rewards.shape[0],\
            f"Error: number of transitions {transitions.shape[0]} "\
            f"and rewards {rewards.shape[0]} must be the same."
        for tuple_idx in range(transitions.shape[0]):
            state = transitions[tuple_idx, 0]
            action = transitions[tuple_idx, 1]
            next_state = transitions[tuple_idx, 2]

            # apply abstraction is needed
            if abstraction is not None:
                # Section 3, p4
                state = abstraction.get_concrete_to_abs_func()(state)
                next_state = abstraction.get_concrete_to_abs_func()(next_state)

            reward = rewards[tuple_idx]

            self.transition_counts[state, action, next_state] += 1
            self.reward_sums[state, action, next_state] += reward

    def get_transition_count(self, state: int, action: int, next_state: int) -> int:
        """
            Retrieve the amount of times the specified transition has been seen.
        """
        return self.transition_counts[state, action, next_state]

    def get_sa_count(self, state: int, action: int) -> int:
        """
            Retrieve the amount of times the specified state-action pair has been seen.
        """
        sa_counts = np.sum(self.transition_counts, 2)[:, :, np.newaxis]
        return sa_counts[state, action]

    def get_probs(self) -> np.ndarray[tuple[Literal["3"]], np.dtype[float]]:
        """
            Retrieve an (S,A,S) ndarray with probabilities.

            Section 2.2, p3
        """
        # get (s,a) counts by summing over all successor states
        sa_counts = np.sum(self.transition_counts, 2)[:, :, np.newaxis]

        # normalise transition counts
        transitions = self.transition_counts / sa_counts

        # apply fixes. If divided by (s,a) was not seen, then the count is zero. Division by zero results in NaN.
        transitions[np.isnan(transitions)] = 0

        return transitions

    def get_rewards_sas(self) -> np.ndarray[tuple[Literal["3"]], np.dtype[float]]:
        """
            Retrieve an R(S,A,S) reward matrix.

            Section 2.2, p3
        """
        # normalise rewards
        rewards = self.reward_sums / self.transition_counts

        # division by zero results in NaN.
        rewards[np.isnan(rewards)] = 0

        return rewards

    def get_uncertainty(self, min_count: int) -> UncertaintySet:
        """
            Retrieve the uncertainty set. This is the set of sa pairs has been seen strictly less times
            than "min_count".

            Section 2.2, p3
        """
        sa_counts = np.sum(self.transition_counts, 2)[:, :, np.newaxis]
        uncertain_pairs = {(state, action) for state in range(self.num_states) for action in range(self.num_actions)
                           if sa_counts[state, action] < min_count}

        return UncertaintySet(pairs=uncertain_pairs)
