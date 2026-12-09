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


import math
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix

from abspibb.src.epidem_env.epidem_certainty_set import EpidemCertaintySet


def improve_policy(cert_set: EpidemCertaintySet, policy: csr_matrix, cur_max_actions: dict[int, Optional[int]],
                   q_values: csr_matrix, epsilon: float, wp_nr: Optional[int] = None) -> tuple[csr_matrix, bool]:
    """
        Improve the policy.

        "cert_set" is the set of certain sa pairs.
        "policy" is the old policy that we want to improve.
        "cur_max_actions" is, for each state, the action id that was determined to be the best in some previous
            iteration.
        "q_values" is the Q-values of the old policy.
        "epsilon" is the amount that the q-values need to improve, in order to incur a change in policy.
    """

    # input checks
    assert len(policy.shape) == 2
    ns, n_a = policy.shape
    assert q_values.shape == (ns, n_a)

    assert isinstance(q_values, csr_matrix), f"Error: q_values must be a csr_matrix. Instead got {type(q_values)}."

    # copy current policy
    # TODO: is this needed? I don't think we'll look at the old policy anymore ...
    new_policy = policy.copy()

    # go over the states that have >= 2 certain states
    relevant_states = set(cur_max_actions.keys())
    changed = False
    for state in relevant_states:
        assert state in cert_set.get_improving_states(), "Error: tried to improve uncertain state!"
        # get row of Q-values
        # q_row = q_values.getrow(state)
        # assert q_row.shape == (1,n_a)

        # get the q values for the certain actions
        certain_acts = cert_set.get_certain_mask(state)
        certain_q_vals = q_values[state, certain_acts].toarray().flatten()

        # get the best certain action.
        #   This is the index in the selected certain actions
        certain_relative_argmax = np.argmax(certain_q_vals)

        #   get the q value of this max certain action
        certain_max = np.max(certain_q_vals)

        #   convert the "relative index" back to the actual action
        opt_certain_action_idx = certain_acts[certain_relative_argmax]

        #   sum the probabilities of the certain actions
        # prob_vector = policy.getrow(state)
        certain_probs = policy[state, certain_acts].toarray().flatten()
        sum_of_certain_probs = np.sum(certain_probs)

        # we compute the q-value of the action that was, up until now, set as the maximal action
        cur_max_action_id = cur_max_actions[state]
        cur_max_action_value = q_values[state, cur_max_action_id]

        # only modify if we have not yet found some best action for this state, or
        #   if the new best action improves the previous best action by at least epsilon
        if cur_max_action_id is None or certain_max > cur_max_action_value + epsilon:
            # print(f"\t\t[WP {wp_nr}] Change in state {state}:")

            # set all probs to zero
            new_policy[state, certain_acts] = 0

            # concentrate all certain probability mass in the optimal action
            new_policy[state, opt_certain_action_idx] = sum_of_certain_probs

            # print changes
            # for action in range(policy.shape[1]):
            #     old_action_prob = policy[state, action]
            #     new_action_prob = new_policy[state, action]
            #     if not math.isclose(old_action_prob, new_action_prob):
            #         print(f"\t\t\tAction '{action}': '{policy[state, action]}' -> '{new_policy[state, action]}'")

            cur_max_actions[state] = opt_certain_action_idx

            # the policy has now been changed
            changed = True


        # else:
        #     print("Max certain q val=", certain_max, "but current max q val=", cur_max_action_value)

    # return new policy, and whether it has changed
    return new_policy, changed
