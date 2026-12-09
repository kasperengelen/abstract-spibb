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

import numpy as np
from scipy.sparse import csr_matrix

from abspibb.src.epidem_env.epidem_policy_eval import sparse_policy_eval, get_sparse_reward_vector
from abspibb.src.spibb.policy_evaluation import get_state_values_stoch_policy
from abspibb.test.conftest import get_project_root


def test_sparse_policy_eval():
    """
        Test to verify that sparse and dense policy evaluation work identically.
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
    policy = np.array([
        [0.5, 0.5], # s0 (a0, a1)
        [0.5, 0.5],  # s1 (a0, a1)
        [0.5, 0.5],  # s2 (a0, a1)
    ])

    # R(s)
    rew_sa = np.array([
        [0.0, 0.0], # s1 (a0, a1)
        [0.0, 0.0], # s2 (a0, a1)
        [1.0, 1.0] # s3 (a0, a1)
    ])

    for discount in [0.1, 0.5, 0.99]:

        state_vals_dense = get_state_values_stoch_policy(probabilities=probs, sa_rewards=rew_sa,
                                                         discount=discount, policy=policy)

        # prepare the values for processing
        probs_sparse = csr_matrix(probs.reshape(n_s * n_a, n_s))
        policy_sparse = csr_matrix(policy)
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

