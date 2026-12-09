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

from abspibb.src.abstractions.abstraction import Abstraction
from abspibb.src.epidem_env.epidem_transition_counter import EpidemTransitionCounter
from abspibb.src.spibb.transition_counter import TransitionCounter


def test_epidem_mle_counting():
    """
        Test to verify that the MLE counting for epidem works as expected.
    """
    epidem_counter = EpidemTransitionCounter()

    epidem_counter.update(transitions=np.array([(1, 0, 2), (2, 0, 1), (2, 0, 0), (2, 0, 0)]),
                          rewards=np.array([1.0, 5.0, 10.0, 7.0]))

    assert epidem_counter.get_sa_count(state=2, action=0) == 3
    assert epidem_counter.get_sa_count(state=1, action=0) == 1
    assert epidem_counter.get_transition_count(state=2, action=0, next_state=0) == 2
    assert epidem_counter.get_transition_count(state=1, action=0, next_state=2) == 1
    assert epidem_counter.get_transition_count(state=2, action=0, next_state=1) == 1

    mle_result = epidem_counter.get_mle_result(num_states=3, num_actions=1)
    assert np.isclose(mle_result.get_prob(state=2, action=0, next_state=0), 2/3)
    assert np.isclose(mle_result.get_prob(state=2, action=0, next_state=1), 1/3)
    assert np.isclose(mle_result.get_rew_sas(state=2, action=0, next_state=0), 8.5)
    assert np.isclose(mle_result.get_rew_sas(state=2, action=0, next_state=1), 5.0)

    assert np.isclose(mle_result.get_rew_sa(state=1, action=0), 1.0)

    # this will be the weighted sum of rewards, the weights will be the MLE probablities
    assert np.isclose(mle_result.get_rew_sa(state=2, action=0), 7.33333)


def get_dataset_epidem():
    """
        The states s1 and s4 will not receive any samples.

        The data will come as a ndarray of tuples (action, state, successor).
    """

    transitions = []
    rewards = []

    for action in [0, 1]:
        # x0
        for _ in range(5):
            transitions.append((0, action, 1))
            rewards.append(1)

        for _ in range(6):
            transitions.append((2, action, 0))
            rewards.append(5)

        # x1
        for _ in range(3):
            transitions.append((0, action, 2))
            rewards.append(-3)

        for _ in range(2):
            transitions.append((2, action, 1))
            rewards.append(6)

        # x3
        for _ in range(2):
            transitions.append((0, action, 4))
            rewards.append(3.4)

        for _ in range(3):
            transitions.append((2, action, 4))
            rewards.append(-6.98)

        # x4
        for _ in range(7):
            transitions.append((3, action, 0))
            rewards.append(60)

        # x5
        for _ in range(6):
            transitions.append((3, action, 1))
            rewards.append(-100)

    return np.array(transitions, dtype=int), np.array(rewards, dtype=float)


def test_mle_instantiation():
    """
        Test that transition probabilities and rewards can be correctly estimated.

        The unseen distributions are expected to be set to zero.
    """

    transitions, rewards = get_dataset_epidem()

    epidem_counter = EpidemTransitionCounter()
    epidem_counter.update(transitions=transitions, rewards=rewards)

    mle_result = epidem_counter.get_mle_result(num_states=5, num_actions=2)
    approx_probs = mle_result.get_probs()

    # get some explicit representation for testing
    approx_prob_rows = approx_probs.todense().tolist()

    # assert transition probability
    assert np.allclose(approx_prob_rows[0 * 2 + 0], [0, 5/10, 3/10, 0, 2/10])
    assert np.allclose(approx_prob_rows[1 * 2 + 0], [0, 0, 0, 0, 0])  # set to zero
    assert np.allclose(approx_prob_rows[2 * 2 + 0], [6/11, 2/11, 0, 0, 3/11])
    assert np.allclose(approx_prob_rows[3 * 2 + 0], [7/13, 6/13, 0, 0, 0])
    assert np.allclose(approx_prob_rows[4 * 2 + 0], [0, 0, 0, 0, 0])  # set to zero

    # assert transition probability
    assert np.allclose(approx_prob_rows[0 * 2 + 1], [0, 5/10, 3/10, 0, 2/10])
    assert np.allclose(approx_prob_rows[1 * 2 + 1], [0, 0, 0, 0, 0])  # set to zero
    assert np.allclose(approx_prob_rows[2 * 2 + 1], [6/11, 2/11, 0, 0, 3/11])
    assert np.allclose(approx_prob_rows[3 * 2 + 1], [7/13, 6/13, 0, 0, 0])
    assert np.allclose(approx_prob_rows[4 * 2 + 1], [0, 0, 0, 0, 0])  # set to zero
