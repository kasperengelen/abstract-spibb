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

from typing import Callable, Optional, Literal

import numpy as np

from abspibb.src.datatypes import REWARDS_DTYPE, TRANSITIONS_DTYPE
from abspibb.src.spibb.dataset_gen import Dataset


def count_states_actions(num_transitions: int, data: np.ndarray[tuple[Literal["3"]], np.dtype[int]],
                         concrete_to_abs: Optional[Callable[[int], int]] = None) -> tuple[int, int]:
    """
        Count the number of states and actions in the dataset. If state n and action m are seen in the
        dataset, then the number of states is at least n+1 and number of actions is m+1.
    """

    states = set()
    actions = set()

    for tuple_idx in range(num_transitions):
        state = int(data[tuple_idx, 0])
        action = int(data[tuple_idx, 1])
        next_state = int(data[tuple_idx, 2])

        # if the abstraction is present, we abstract away the dataset on the fly
        if concrete_to_abs is not None:
            state = concrete_to_abs(state)
            next_state = concrete_to_abs(next_state)

        states.add(state)
        states.add(next_state)
        actions.add(action)

    max_state = max(states)
    max_action = max(actions)

    # num_states = max state + 1 # since we are using 0-indexed states
    num_states = max_state + 1
    num_actions = max_action + 1

    return num_states, num_actions


def estimate_weight_function(num_transitions: int, data: np.ndarray[tuple[Literal["3"]], np.dtype[int]],
                             abstraction_func: Optional[Callable[[int], int]]):
    """
        Empirically estimate the weight function for state-action pairs.
    """
    num_states, num_actions = count_states_actions(num_transitions=num_transitions, data=data)
    num_states_abs, _ = count_states_actions(num_transitions=num_transitions, data=data,
                                             concrete_to_abs=abstraction_func)
    sa_counts = np.zeros((num_states, num_actions), TRANSITIONS_DTYPE)
    sa_counts_abs = np.zeros((num_states_abs, num_actions), TRANSITIONS_DTYPE)

    for tuple_idx in range(num_transitions):
        state = int(data[tuple_idx, 0])
        action = int(data[tuple_idx, 1])

        state_abs = abstraction_func(state)

        sa_counts[state, action] += 1
        sa_counts_abs[state_abs, action] += 1

    sa_weights = np.zeros((num_states, num_actions), np.float64)
    for state in range(num_states):
        for action in range(num_actions):
            state_abs = abstraction_func(state)
            sa_weights[state, action] = sa_counts[state, action] / sa_counts_abs[state_abs, action]

    return sa_weights


def instantiate_mle(num_transitions: int,
                    data: Dataset,
                    concrete_to_abs: Optional[Callable[[int], int]] = None
                    ) -> tuple[np.ndarray[tuple[Literal["3"]], np.dtype[float]], np.ndarray[tuple[Literal["3"]], np.dtype[float]] ]:
    """
        This will take the dataset and use it to compute the MLE-probabilities.
        The return value is a tuple (probabilities, rewards). Probabilities are a ndarray of floats with
        shape (S, A, S) where S is the number of states, and A is the number of actions.
        The rewards are an (S, A, S) ndarray with rewards.

        Note: we assume that every state has transitions for the exact same set of actions.

        If a state-action pair is never seen in the data, then we set the probabilities to zero.

        Note that pairs that are not sufficiently seen, but are seen more than once (i.e., the ones in the
        uncertainty set) maintain their MLE probabilities. This means that uncertain pairs are not set to zero.

        The data tuples are (state, action, next_state). The rewards are floats, one for each transitions.

        The abstraction function maps concrete states onto abstract state
    """

    state_transitions = data.state_transitions
    rewards = data.rewards

    # count all (s,a,s')
    num_states, num_actions = count_states_actions(num_transitions=num_transitions, data=state_transitions,
                                                   concrete_to_abs=concrete_to_abs)
    transition_counts = np.zeros((num_states, num_actions, num_states), dtype=TRANSITIONS_DTYPE)
    reward_sums = np.zeros((num_states, num_actions, num_states), dtype=REWARDS_DTYPE)


    for tuple_idx in range(num_transitions):
        state = int(state_transitions[tuple_idx, 0])
        action = int(state_transitions[tuple_idx, 1])
        next_state = int(state_transitions[tuple_idx, 2])

        reward = rewards[tuple_idx]

        # if the abstraction is present, we abstract away the dataset on the fly
        if concrete_to_abs is not None:
            state = concrete_to_abs(state)
            next_state = concrete_to_abs(next_state)

        transition_counts[state, action, next_state] += 1
        reward_sums[state, action, next_state] += float(reward)

    # get (s,a) counts by summing over all successor states
    sa_counts = np.sum(transition_counts, 2)

    # turn into SxAxS ndarray
    sa_counts_in_sas_format = sa_counts[:, :, np.newaxis]

    # normalise transition counts
    transitions = transition_counts/sa_counts_in_sas_format

    # normalise rewards
    rewards = reward_sums/transition_counts

    # fix any sa pairs that were not seen.
    transitions[np.isnan(transitions)] = 0
    rewards[np.isnan(rewards)] = 0

    assert transitions.shape == rewards.shape, "Error, the transitions and rewards must have the same shape."

    return transitions, rewards


def sas_to_sa_rewards(probabilities: np.ndarray[tuple[Literal["3"]], np.dtype[float]],
                      rewards: np.ndarray[tuple[Literal["3"]], np.dtype[float]]) -> np.ndarray[tuple[Literal["2"]], np.dtype[float]]:
    """
        Compute the (S,A) reward matrix from SxAxS probabilities and rewards.

        Note regarding the MLE-estimation for sa pairs that are never sampled in the dataset:
            - It is assumed that P(s,a,s') = 0 for all s'
            - This then implies that R(s,a) = 0.
    """
    assert len(rewards.shape) == 3

    # R'(s,a) = sum_s' P(s,a,s') * R(s,a,s')
    #         = P(s,a,s') * R(s,a,s')
    return np.einsum("ijk,ijk->ij", probabilities, rewards)


def sa_to_sas_rewards(rewards: np.ndarray[tuple[Literal["2"]], np.dtype[REWARDS_DTYPE]]) -> np.ndarray[tuple[Literal[3]], np.dtype[REWARDS_DTYPE]]:
    """
        Given SxA rewards, this will produce SxAxS rewards, where every successor state has the same reward for an
        action: R(s,a,s') = R(s,a).
    """
    assert len(rewards.shape) == 2

    # adds extra layer of nesting. Each action has a single successor
    rewards = rewards[:, :, np.newaxis]

    # Duplicates entries of inner dimension, such that each action has S successors. This is OK, since any
    # zero-prob successors will get multiplied with that zero probability and be set to zero.
    rewards = np.tile(rewards, (1, 1, rewards.shape[0]))

    return rewards
