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

from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from abspibb.src.epidem_env.epidem_certainty_set import EpidemCertaintySet
from abspibb.src.epidem_env.epidem_policy_eval import sparse_policy_eval, get_sparse_reward_vector
from abspibb.src.epidem_env.epidem_policy_iter import sparse_policy_iter
from abspibb.src.spibb.Policy import Policy, policy_to_numpy
from abspibb.src.spibb.constrained_policy_iteration import constrained_policy_iter, EnumPolicyUpdateMethod
from abspibb.src.spibb.policy_evaluation import get_state_values_stoch_policy
from abspibb.src.spibb.uncertainty_set import UncertaintySet
from abspibb.test.conftest import get_project_root


def test_sparse_policy_iter():
    """
        Test to verify that sparse and dense policy evaluation work identically.

        TODO: fix
    """

    # P(s,a,s')
    probs = np.array([
        [ # s0
            [0.0, 0.1, 0.9],  # a0 (s0, s1, s2)
            [0.0, 0.7, 0.3],  # a1
        ],
        [ # s1
            [0.0, 1.0, 0.0],  # a0
            [0.0, 1.0, 0.0],  # a1
        ],
        [ # s2
            [0.0, 0.0, 1.0],  # a0
            [0.0, 0.0, 1.0],  # a1
        ]
    ])

    n_s = 3
    n_a = 2

    # Pi(s,a)
    # policy = np.array([
    #     [0.5, 0.5], # s0 (a0, a1)
    #     [0.5, 0.5],  # s1 (a0, a1)
    #     [0.5, 0.5],  # s2 (a0, a1)
    # ])

    policy = Policy(
        mapping={
            0: {
                0: Fraction(1,2),
                1: Fraction(1,2)
            },
            1: {
                0: Fraction(1, 2),
                1: Fraction(1, 2)
            },
            2: {
                0: Fraction(1,2),
                1: Fraction(1,2)
            }
        }
    )

    # R(s)
    rew_sa = np.array([
        [0.0, 0.0], # s1 (a0, a1)
        [0.0, 0.0], # s2 (a0, a1)
        [1.0, 1.0] # s3 (a0, a1)
    ])

    # construct the certainty set and do some sanity checks
    certainty_df = pd.DataFrame.from_records(
        data=[
            [0, 0, 1, None, None, None],
            [0, 1, 2, None, None, None],
            [1, 0, 2, None, None, None],
            [1, 1, 2, None, None, None],
            [2, 0, 2, None, None, None],
            [2, 1, 2, None, None, None],
        ],
        columns=['state', 'action', 'succ', 'count_sas', 'count_sa', 'prob'])
    assert certainty_df.columns.tolist() == ['state', 'action', 'succ', 'count_sas', 'count_sa', 'prob']
    certainty_set = EpidemCertaintySet(certainty_df=certainty_df)
    assert certainty_set.get_improving_states() == {0,1,2}
    assert certainty_set.get_interesting_states() == {0,1,2}
    assert certainty_set.get_certain_pairs() == {(0,0), (0,1), (1,0), (1,1), (2,0), (2,1)}
    assert certainty_set.get_certain_mask(state=0) == [0,1]
    assert certainty_set.get_certain_mask(state=1) == [0,1]
    assert certainty_set.get_certain_mask(state=2) == [0,1]

    for discount in [0.1, 0.5, 0.99]:

        state_vals_dense = get_state_values_stoch_policy(probabilities=probs, sa_rewards=rew_sa,
                                                         discount=discount, policy=policy)

        # prepare the values for processing
        probs_sparse = csr_matrix(probs.reshape(n_s * n_a, n_s))
        policy_sparse = csr_matrix(policy_to_numpy(policy=policy, num_states=n_s, num_actions=n_a))
        rew_sa_sparce = csr_matrix(rew_sa)

        # R(s) = sum_a R(s,a) * Pi(s,a)
        rew_vec_sparse = get_sparse_reward_vector(policy=policy_sparse, sa_rews=rew_sa_sparce)

        state_vals_sparse = sparse_policy_eval(
            discount=discount,
            n_s=n_s,
            n_a=n_a,
            probs=probs_sparse,
            rewards=rew_vec_sparse,
            policy=policy_sparse,
            project_root=get_project_root()
        )

        assert np.allclose(state_vals_dense, np.asarray(state_vals_sparse.todense()).ravel())


        policy_iter_result = constrained_policy_iter(
            discount=discount,
            probabilities=probs,
            behaviour_policy=policy,
            uncertainty_set=UncertaintySet(pairs=set()),
            update_method=EnumPolicyUpdateMethod.LAROCHE,
            sa_rewards=rew_sa
        )

        new_policy_sparse = sparse_policy_iter(
            discount=discount,
            probs=probs_sparse,
            behaviour_policy=policy_sparse,
            sa_rews=rew_sa_sparce,
            certainty_set=certainty_set,
            n_s=n_s,
            n_a=n_a,
            max_iter=1000,
            project_root=get_project_root()
        )

        assert new_policy_sparse.shape == (n_s, n_a)

        for state in range(n_s):
            for action in range(n_a):
                old_act_prob = policy_iter_result.policy.get_action_prob(state=state, action=action)
                new_act_prob = new_policy_sparse[state, action]
                assert np.isclose(old_act_prob, new_act_prob)

