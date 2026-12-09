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


from enum import Enum
from fractions import Fraction
from typing import Optional, Literal

import numpy as np


from abspibb.src.spibb.exact_policy_iteration import PolicyIterationResult
from abspibb.src.spibb.Policy import Policy
from abspibb.src.spibb.policy_evaluation import get_q_values_stoch_policy
from abspibb.src.spibb.uncertainty_set import UncertaintySet


class EnumPolicyUpdateMethod(Enum):
    LAROCHE = 1


def constrained_policy_iter(probabilities: np.ndarray[tuple[Literal["3"]], np.dtype[float]],
                            sa_rewards: np.ndarray[tuple[Literal["2"]], np.dtype[float]],
                            discount: float, behaviour_policy: Policy,
                            uncertainty_set: UncertaintySet,
                            update_method: EnumPolicyUpdateMethod
                            ) -> PolicyIterationResult:
    """
        Given a ndarray of shape (S,A,S), perform policy iteration.
    """

    # assert S,A,S shape
    assert len(probabilities.shape) == 3
    assert probabilities.shape[0] == probabilities.shape[2]

    # keeps track of the action that has been set as the maximum
    max_action_dict = {state: None for state in range(probabilities.shape[0])}

    cur_policy = behaviour_policy
    changed = True
    while changed:
        # print("ITER")
        q_values = get_q_values_stoch_policy(discount=discount, probabilities=probabilities, sa_rewards=sa_rewards,
                                             policy=cur_policy)

        if update_method == EnumPolicyUpdateMethod.LAROCHE:
            new_policy = _get_new_policy_laroche_(q_values=q_values, behaviour_policy=behaviour_policy,
                                                  uncertainty_set=uncertainty_set,
                                                  cur_max_actions=max_action_dict,
                                                  epsilon=0.00001)
        else:
            raise ValueError(f"Unsupported update method: {update_method}")

        if cur_policy == new_policy:
            changed = False
        # else:
        #     print_difference(cur_policy, new_policy)

        cur_policy = new_policy

    return PolicyIterationResult(
        policy=cur_policy,
        q_values=get_q_values_stoch_policy(sa_rewards=sa_rewards, discount=discount, probabilities=probabilities,
                                           policy=cur_policy),
    )


# def print_difference(pol1: Policy, pol2: Policy):
#     assert set(pol1.mapping) == set(pol2.mapping)
#     for state in pol1.mapping:
#         if pol1.mapping[state] != pol2.mapping[state]:
#             print("\tstate", state)
#             print("\tOLD", pol1.mapping[state])
#             print("\tNEW", pol2.mapping[state])
#             print("\t--")


def _get_new_policy_laroche_(q_values: np.ndarray[tuple[Literal["2"]], np.dtype[np.floating]], behaviour_policy: Policy,
                             uncertainty_set: UncertaintySet,
                             cur_max_actions: dict[int, Optional[int]], epsilon: float):
    """
        Implements the policy update from Laroche et al.
    """
    num_states = q_values.shape[0]
    num_actions = q_values.shape[1]

    policy_mapping = dict()
    for state in range(num_states):
        action_prob_mapping: dict[int, Fraction] = dict()
        policy_mapping[state] = action_prob_mapping
        prob_mass = Fraction(0)
        # we collect the prob-mass of the non-uncertain sa pairs
        for action in range(num_actions):
            if (state, action) in uncertainty_set.get_sa_pairs():
                # KEEP prob
                action_prob_mapping[action] = behaviour_policy.get_action_prob(state=state, action=action)
            else:
                prob_mass += behaviour_policy.get_action_prob(state=state, action=action)

        # assign all the non-uncertain prob mass to the optimal action
        # mask the q-values using the uncertainty set and get argmax

        mask = uncertainty_set.get_mask(state=state, num_actions=num_actions)
        if not mask.any():
            # if the mask is empty, then nothing can be adjusted.
            continue

        # apply mask, set all uncertain to -inf
        masked_q_values = np.where(mask, q_values[state], -np.inf)

        # get optimum over the q-values
        opt_action = np.argmax(masked_q_values)

        # check that opt action improves the current best by epsilon
        opt_value = q_values[state, opt_action]

        # determine the action that has currently been selected as the argmax over the mask
        cur_max_action = cur_max_actions[state]

        # get the associated q-value
        cur_max_action_value = q_values[state, cur_max_action]

        # we only update is there is an actual improvement. Otherwise, we just ignore. This is to prevent weird float
        #   behaviour
        if cur_max_action is None or opt_value > cur_max_action_value + epsilon:
            # if there is an actual improvement, do it
            action_prob_mapping[opt_action] = prob_mass
            cur_max_actions[state] = opt_action
        else:
            # else, just keep the current maximum
            action_prob_mapping[cur_max_action] = prob_mass

    return Policy(mapping=policy_mapping)
