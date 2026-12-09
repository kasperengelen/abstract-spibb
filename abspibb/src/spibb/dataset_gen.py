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

from typing import Literal

import numpy as np
from numpy.random import Generator

from abspibb.src.benchmarks.MDP import MDP
from abspibb.src.datatypes import REWARDS_DTYPE, TRANSITIONS_DTYPE
from abspibb.src.spibb.Policy import Policy, policy_to_numpy
from abspibb.src.spibb.dataset import Dataset
from abspibb.src.spibb.policy_sampler import PolicySampler


def sample_outcome(state: int, action: int, probs: np.ndarray[tuple[Literal["3"]], np.dtype[np.floating]],
                   generator: Generator):
    """
       Sample an outcome for the specified state-action pair.
    """
    p = probs[state, action, :].squeeze()

    # do one trial over the probabilities in the vector p
    next_state = generator.multinomial(1, p).argmax()

    return next_state


def gen_trajectories(num_trajectories: int, trajectory_length: int,
                     mdp: MDP, policy: Policy, gen: Generator) -> Dataset:
    """
        Generate the specified number of trajectories, each with the specified length, using the specified
        random generator. The provided MDP and policy are used and sampled.

        The transition probabilities are given by a numpy ndarray of shape (S, A, S).

        The dataset is returned as a (N, 3) ndarray with N = num trajectories * trajectory length. Each entry
        is (s, a, s'). The dataset also has an (N, 1) ndarray where each entry is a reward.

    """
    policy_sampler = PolicySampler(policy=policy_to_numpy(policy=policy, num_states=mdp.get_num_states(),
                                                          num_actions=mdp.get_num_actions()), gen=gen)

    # some values
    transition_probs = mdp.get_probs()
    initial_state = mdp.get_initial_state()
    sa_rewards = mdp.get_rewards()

    state_transitions = np.zeros(shape=(num_trajectories * trajectory_length, 3), dtype=TRANSITIONS_DTYPE)
    rewards = np.zeros(shape=(num_trajectories * trajectory_length, 1), dtype=REWARDS_DTYPE)
    for traj_id in range(num_trajectories):
        # prepare the initial state
        cur_state = initial_state

        for step_id in range(trajectory_length):
            # choose action according to the policy
            action = policy_sampler.sample_action(state=cur_state)

            # perform step
            successor = sample_outcome(state=cur_state, action=action, probs=transition_probs, generator=gen)

            # store the transition and reward at the specified time step
            idx = traj_id * trajectory_length + step_id
            state_transitions[idx, :] = [cur_state, action, successor]
            rewards[idx] = sa_rewards[cur_state, action]

            cur_state = successor

    return Dataset(
        state_transitions=state_transitions,
        rewards=rewards
    )



