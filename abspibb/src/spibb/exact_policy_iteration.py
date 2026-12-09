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

from dataclasses import dataclass
from typing import Literal

import numpy as np

from abspibb.src.datatypes import PROBABILITY_DTYPE, REWARDS_DTYPE
from abspibb.src.spibb.Policy import Policy
from abspibb.src.spibb.policy_evaluation import get_q_values_det_policy


@dataclass
class PolicyIterationResult:
    """
        Contains the result of policy iteration:
        - policy: the optimal policy
        - q_values: the optimal q-values (these are floats)
    """
    policy: Policy
    q_values: np.ndarray[2, np.dtype[np.floating]]


def policy_iter(probabilities: np.ndarray[Literal["3"], np.dtype[PROBABILITY_DTYPE]],
                sa_rewards: np.ndarray[Literal["2"], np.dtype[REWARDS_DTYPE]],
                discount: float
                ) -> PolicyIterationResult:
    """
        Given a ndarray of shape (S,A,S), perform policy iteration.

        This only supports deterministic policies.
    """

    # assert S,A,S shape
    assert len(probabilities.shape) == 3, "Error, transition probabilities must be (S,A,S)"
    assert len(sa_rewards.shape) == 2, "Error, rewards must be (S, A)"
    assert sa_rewards.shape[0] == probabilities.shape[0], "Error, transition probabilities must be (S,A,S)"
    assert sa_rewards.shape[1] == probabilities.shape[1], "Error, rewards must be (S, A)"
    assert probabilities.shape[0] == probabilities.shape[2], "Error, transition probabilities must be (S,A,S)"

    # just take the zero-th action in every state
    initial_policy = np.zeros(probabilities.shape[0], dtype=np.int32)
    current_policy = initial_policy

    changed = True
    while changed:
        old_policy = current_policy.copy()
        q_values_old = get_q_values_det_policy(discount=discount, probabilities=probabilities, sa_rewards=sa_rewards,
                                               policy=old_policy)

        # for each state, we take the action with the highest q-value.
        new_policy = np.argmax(q_values_old, axis=1)

        if (old_policy == new_policy).all():
            changed = False

        current_policy = new_policy

    policy_obj = Policy(mapping={
        state: {
            int(current_policy[state]): 1.0
        } for state in range(current_policy.shape[0])
    })

    return PolicyIterationResult(
        policy=policy_obj,
        q_values=get_q_values_det_policy(sa_rewards=sa_rewards, discount=discount, probabilities=probabilities,
                                         policy=current_policy)
    )
