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

from abspibb.src.benchmarks.benchmark_7state_example import get_7state_example_rational, get_7state_example_float
from abspibb.src.benchmarks.benchmark_rps import get_rps_benchmark_rational, get_rps_benchmark_float
from abspibb.src.benchmarks.benchmark_waterfall import get_waterfall_rational, get_waterfall_float


def test_example_7state_rat_float():
    """
        Test to verify that the rational and float representations of the 7 state example are the same.
    """
    mdp_rat = get_7state_example_rational(make_ergodic=True)
    mdp_float = get_7state_example_float(make_ergodic=True)

    assert mdp_rat.get_num_states() == mdp_float.get_num_states()
    assert mdp_rat.get_num_actions() == mdp_float.get_num_actions()

    assert mdp_float.get_probs().dtype == float
    assert mdp_rat.get_probs().dtype == Fraction

    for state in range(mdp_rat.get_num_states()):
        for action in range(mdp_rat.get_num_actions()):
            rew_rat = mdp_rat.get_rewards()[state, action]
            assert isinstance(rew_rat, Fraction)
            rew_float = mdp_float.get_rewards()[state, action]
            assert isinstance(rew_float, float)
            assert np.isclose(float(rew_rat), rew_float)

            for succ in range(mdp_rat.get_num_states()):
                prob_rat = mdp_rat.get_probs()[state, action, succ]
                assert isinstance(prob_rat, Fraction)
                prob_float = mdp_float.get_probs()[state, action, succ]
                assert isinstance(prob_float, float)
                assert np.isclose(float(prob_rat), prob_float)


def test_rps_rat_float():
    """
        Test to verify that the rational and float representations of the RPS benchmark are the same.
    """
    mdp_rat = get_rps_benchmark_rational(case="a")
    mdp_float = get_rps_benchmark_float(case="a")

    assert mdp_rat.get_num_states() == mdp_float.get_num_states()
    assert mdp_rat.get_num_actions() == mdp_float.get_num_actions()

    assert mdp_float.get_probs().dtype == float
    assert mdp_rat.get_probs().dtype == Fraction

    for state in range(mdp_rat.get_num_states()):
        for action in range(mdp_rat.get_num_actions()):
            rew_rat = mdp_rat.get_rewards()[state, action]
            assert isinstance(rew_rat, Fraction)
            rew_float = mdp_float.get_rewards()[state, action]
            assert isinstance(rew_float, float)
            assert np.isclose(float(rew_rat), rew_float)

            for succ in range(mdp_rat.get_num_states()):
                prob_rat = mdp_rat.get_probs()[state, action, succ]
                assert isinstance(prob_rat, Fraction)
                prob_float = mdp_float.get_probs()[state, action, succ]
                assert isinstance(prob_float, float)
                assert np.isclose(float(prob_rat), prob_float)


def test_waterfall_rat_float():
    """
        Test to verify that the rational and float representations of the resource gathering benchmark are the same.
    """

    mdp_rat = get_waterfall_rational(big=True)
    mdp_float = get_waterfall_float(big=True)

    assert mdp_rat.get_num_states() == mdp_float.get_num_states()
    assert mdp_rat.get_num_actions() == mdp_float.get_num_actions()

    assert mdp_float.get_probs().dtype == float
    assert mdp_rat.get_probs().dtype == Fraction

    for state in range(mdp_rat.get_num_states()):
        for action in range(mdp_rat.get_num_actions()):
            rew_rat = mdp_rat.get_rewards()[state, action]
            assert isinstance(rew_rat, Fraction)
            rew_float = mdp_float.get_rewards()[state, action]
            assert isinstance(rew_float, float)
            assert np.isclose(float(rew_rat), rew_float)

            for succ in range(mdp_rat.get_num_states()):
                prob_rat = mdp_rat.get_probs()[state, action, succ]
                assert isinstance(prob_rat, Fraction)
                prob_float = mdp_float.get_probs()[state, action, succ]
                assert isinstance(prob_float, float)
                assert np.isclose(float(prob_rat), prob_float)
