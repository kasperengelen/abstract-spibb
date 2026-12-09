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
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix, spmatrix

from abspibb.src.epidem_env.epidem_certainty_set import EpidemCertaintySet
from abspibb.src.epidem_env.epidem_policy_eval import sparse_policy_eval, get_sparse_reward_vector
from abspibb.src.epidem_env.epidem_policy_improvement import improve_policy


def sparse_policy_iter(
        behaviour_policy: csr_matrix,
        discount: float,
        n_s: int,
        n_a: int,
        probs: csr_matrix,
        certainty_set: EpidemCertaintySet,
        sa_rews: csr_matrix,
        max_iter: int,
        begin_iter: int = 0,
        wp_nr: Optional[int] = None,  # used for print statements
        project_root: Path = Path(".")
):
    """
        Arguments:
            - behaviour policy: the policy to improve upon
            - discount: the discount factor
            - n_s: the number of states
            - n_a: the number of actions
            - probs: P(s,a,s') matrix represented as a (S*A x S) matrix.
            - certainty set: information about which (s,a) pairs can be modified
            - sa_rews: R(s,a)
            - max_iter: maximum number of PI iterations
            - begin_iter: initial number of PI iterations
            - wp_nr: the number of the work-package. Used for print statement

        The 'project_root' argument is used to find the Julia script. The Julia script is expected to be
        located at "<project_root>/juliaSolver/solveSparse.jl".
    """

    if wp_nr is not None:
        prefix = f"[WP {wp_nr}] "
    else:
        prefix = ""

    # assert S,A,S shape
    assert probs.shape == (n_s*n_a, n_s)
    assert isinstance(probs, csr_matrix)

    assert isinstance(behaviour_policy, csr_matrix)
    assert behaviour_policy.shape == (n_s, n_a)


    # keeps track of the action that has been set as the maximum
    #   we only do this for states with a list two certain (s,a) pairs.
    print(prefix + "got certain states:", certainty_set.get_improving_states())
    max_action_dict = {state: None for state in certainty_set.get_improving_states()}

    # keep track of the initial state values, to see if we get some improvement along the way
    init_state_values = []

    cur_policy = behaviour_policy
    changed = True
    cur_iter = begin_iter
    while changed:
        # to keep things reasonable...
        if cur_iter > max_iter:
            break
        print(prefix + f"POLICY ITER: DO ITER {cur_iter} out of {max_iter}")

        rewards = get_sparse_reward_vector(policy=cur_policy, sa_rews=sa_rews)
        state_values = sparse_policy_eval(policy=cur_policy, discount=discount, n_s=n_s, n_a=n_a, probs=probs,
                                          rewards=rewards, prefix=f"WP_{wp_nr}_ITER_{cur_iter}",
                                          project_root=project_root)


        initial_state = 0
        init_state_value = state_values[initial_state][0, 0]
        print(prefix + "\tInitial state value (s=0):", init_state_value)
        init_state_values.append(init_state_value)

        print(prefix + "\tGet Q values")
        q_values = get_q_values(
            discount=discount,
            state_vals=state_values,
            n_s=n_s,
            n_a=n_a,
            probs=probs,
            reward_sa=sa_rews
        )

        print(prefix + "\tImprove policy")
        new_policy, changed = improve_policy(cert_set=certainty_set, policy=cur_policy, cur_max_actions=max_action_dict,
                                             q_values=q_values, epsilon=0.00001, wp_nr=wp_nr)

        if not changed:
            print(prefix + "No changes")

        cur_iter += 1
        cur_policy = new_policy

    print(prefix + "POLICY ITER FINISHED")
    print(prefix + f"Initial state values (s=0):", init_state_values)

    return cur_policy


def get_q_values(
        state_vals: csr_matrix,
        discount: float,
        n_s: int,
        n_a: int,
        probs: csr_matrix,
        reward_sa: csr_matrix
):
    """
        Given the state values, compute the Q-values:
            Q(s,a) = R(s,a) + discount * sum_{s'}[P(s,a,s') * V(s')]
    """

    assert isinstance(state_vals, spmatrix), f"state_vals must be a spmatrix. Instead got {type(state_vals)}"

    # get state values
    assert probs.shape == (n_s * n_a, n_s)
    if len(state_vals.shape) == 1:
        assert state_vals.shape[0] == n_s, f"Error: expected {(n_s,)}, got {state_vals.shape}."
    else:
        assert state_vals.shape == (n_s, 1), f"Error: expected {(n_s, 1)}, got {state_vals.shape}."

    # Step 1: Compute expected future value: sum_{s'} P(s,a,s') * V(s')
    expected_value = probs @ state_vals  # shape: (n_s * n_a,), dense

    # Step 2: Reshape into (n_s, n_a)
    expected_value = expected_value.reshape((n_s, n_a))

    # Step 3: Q = R + discount * expected future
    q_values = reward_sa + discount * expected_value

    return q_values
