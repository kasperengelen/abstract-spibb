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

from abspibb.src.benchmarks.benchmark_common import read_explicit_format_mdp
from abspibb.src.datatypes import TRANSITIONS_DTYPE, REWARDS_DTYPE
from abspibb.src.spibb.dataset import Dataset
from abspibb.src.spibb.transition_counter import TransitionCounter
from abspibb.src.spibb.uncertainty_set import get_uncertainty_set
from abspibb.test.conftest import get_test_root


def get_dataset():
    """
    Generate a dataset for the following pMDP:

    s0
        a0
            s1: 1
        a1
            s2: x
            s3: 1-x

    s1
        a0
            s1: 1
        a1
            s0: y
            s1: 1-y

    s2
        a0
            s2: 1
        a1
            s2: 1

    s3
        a0
            s0: 1-y
            s3: y
        a1
            s1: x
            s2: 1-x

    s4
        a0
            s2: z
            s3: 1-z
        a1
            s1: q
            s2: 1-q
    """
    data = []

    # nWedge = 7
    # x: both (s,a) pairs separately are uncertain, but together they exceed n_wedge
    #   total samples is 8
    for _ in range(5):
        data.append((0, 1, 2))
    for _ in range(3):
        data.append((3, 1, 2))

    # y: only one sa pair has any samples. Total amount of samples == nWedge
    for _ in range(7):
        data.append((1, 1, 0))

    # z: one too few samples
    for _ in range(6):
        data.append((4, 0, 2))

    # q: one too many samples
    for _ in range(8):
        data.append((4, 1, 2))

    # (s2, a1) just enough samples, but is a constant
    for _ in range(7):
        data.append((2, 1, 2))

    # (s0, a0) has no samples, but is a constant
    # (s1, a0) has no samples, but is a constant
    # (s2, a0) too few samples, but is a constant
    for _ in range(2):
        data.append((2, 0, 2))
    state_transitions = np.array(data, dtype=TRANSITIONS_DTYPE)
    return Dataset(state_transitions=state_transitions,
                   rewards=np.zeros(shape=(len(data)), dtype=REWARDS_DTYPE))


def test_uncertainty_set():
    """
        Test to verify that the uncertainty set can correctly be computed.
    """
    mdp = read_explicit_format_mdp(
        file=get_test_root() / "test_cases" / "mle_est_test.json",
        param_values={"x": Fraction(1,2), "y": Fraction(1,2), "z": Fraction(1,2), "q": Fraction(1,2)},
    )
    dataset = get_dataset()
    uncertainty_set = get_uncertainty_set(data=dataset, min_count=7,
                                          num_transitions=len(dataset.state_transitions))
    assert mdp.get_num_states() == 5

    assert uncertainty_set.get_sa_pairs() == {(4, 0), (2, 0), (0, 0), (3, 0), (0, 1), (3, 1), (1, 0)}
    assert uncertainty_set.get_states() == {0, 1, 2, 3, 4}
    assert np.allclose(uncertainty_set.get_mask(state=0, num_actions=mdp.get_num_actions()), np.array([0, 0]))
    assert np.allclose(uncertainty_set.get_mask(state=1, num_actions=mdp.get_num_actions()), np.array([0, 1]))
    assert np.allclose(uncertainty_set.get_mask(state=2, num_actions=mdp.get_num_actions()), np.array([0, 1]))
    assert np.allclose(uncertainty_set.get_mask(state=3, num_actions=mdp.get_num_actions()), np.array([0, 0]))
    assert np.allclose(uncertainty_set.get_mask(state=4, num_actions=mdp.get_num_actions()), np.array([0, 1]))


def test_uncertainty_set_transition_counter():
    """
        Verify that the TransitionCounter class can correctly count transitions and compute the
        uncertainty set.

        In practice, this acts like a regression test. The output of "get_uncertainty_set" is
        taken as an oracle.
    """
    mdp = read_explicit_format_mdp(
        file=get_test_root() / "test_cases" / "mle_est_test.json",
        param_values={"x": Fraction(1,2), "y": Fraction(1,2), "z": Fraction(1,2), "q": Fraction(1,2)},
    )
    dataset = get_dataset()
    uncertainty_set = get_uncertainty_set(data=dataset, min_count=7,
                                          num_transitions=len(dataset.state_transitions))
    assert mdp.get_num_states() == 5

    transition_counter = TransitionCounter(num_states=mdp.get_num_states(), num_actions=mdp.get_num_actions(),
                                   do_abstraction=False)
    transition_counter.update(transitions=dataset.state_transitions, rewards=dataset.rewards, abstraction=None)

    assert transition_counter.get_uncertainty(min_count=7).get_sa_pairs() == uncertainty_set.get_sa_pairs()
