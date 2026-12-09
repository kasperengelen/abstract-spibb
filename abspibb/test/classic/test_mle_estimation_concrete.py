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

from abspibb.src.datatypes import TRANSITIONS_DTYPE, REWARDS_DTYPE
from abspibb.src.spibb.mle_instantiation import instantiate_mle
from abspibb.src.spibb.dataset_gen import Dataset
from abspibb.src.spibb.transition_counter import TransitionCounter


def get_dataset_for_fully_shared() -> Dataset:
    """
        The states s1 and s4 will not receive any samples.

        The data will come as a ndarray of tuples (action, state, successor).
    """

    transitions = []
    rewards = []

    action = 0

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

    return Dataset(
        state_transitions=np.array(transitions, dtype=TRANSITIONS_DTYPE),
        rewards=np.array(rewards, dtype=REWARDS_DTYPE)
    )


def test_mle_instantiation():
    """
        Test that transition probabilities and rewards can be correctly estimated.

        The unseen distributions are expected to be set to zero.
    """

    dataset = get_dataset_for_fully_shared()

    num_traj = len(dataset.state_transitions)
    traj_length = 1

    approx_probs, approx_rewards = instantiate_mle(num_transitions=num_traj*traj_length, data=dataset)

    # assert transition probability
    assert np.allclose(approx_probs[0, 0, :], [0, 5/10, 3/10, 0, 2/10])
    assert np.allclose(approx_probs[1, 0, :], [0, 0, 0, 0, 0])  # set to zero
    assert np.allclose(approx_probs[2, 0, :], [6/11, 2/11, 0, 0, 3/11])
    assert np.allclose(approx_probs[3, 0, :], [7/13, 6/13, 0, 0, 0])
    assert np.allclose(approx_probs[4, 0, :], [0, 0, 0, 0, 0])  # set to zero

    # assert the rewards
    assert np.allclose(approx_rewards[0, 0, :], [0, 1, -3, 0, 3.4])
    assert np.allclose(approx_rewards[1, 0, :], [0, 0, 0, 0, 0])
    assert np.allclose(approx_rewards[2, 0, :], [5, 6, 0, 0, -6.98])
    assert np.allclose(approx_rewards[3, 0, :], [60, -100, 0, 0, 0])
    assert np.allclose(approx_rewards[4, 0, :], [0, 0, 0, 0, 0])


def test_transition_counter_no_sharing_uniform():
    """
        Verify that the TransitionCounter class can correctly count transitions and compute the
        transition probabilities and rewards.

        In practice, this acts like a regression test. The output of "instantiate_mle" is
        taken as an oracle.
    """
    transition_counter = TransitionCounter(num_states=5, num_actions=1, do_abstraction=False)
    dataset = get_dataset_for_fully_shared()
    transition_counter.update(transitions=dataset.state_transitions, rewards=dataset.rewards, abstraction=None)
    transitions_actual = transition_counter.get_probs()
    rewards_actual = transition_counter.get_rewards_sas()
    transitions_expected, rewards_expected = instantiate_mle(data=dataset,
                                              num_transitions=dataset.state_transitions.shape[0])
    assert np.allclose(transitions_actual, transitions_expected)
    assert np.allclose(rewards_actual, rewards_expected)
