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

from abspibb.src.spibb.Policy import Policy, policy_to_numpy


def test_policy_to_numpy():
    """
        Test to verify that stochastic policies can be converted to a numpy ndarray.
    """
    policy = Policy(mapping={
        0: {
            0: Fraction(3, 5),
            1: Fraction(1, 10),
            2: Fraction(1, 5),
            3: Fraction(1, 10)
        },
        1: {
            0: Fraction(1, 100),
            1: Fraction(2, 100),
            2: Fraction(3, 100),
            3: Fraction(94, 100)
        },
        2: {
            0: Fraction(6, 35),
            1: Fraction(4, 35),
            2: Fraction(15, 35),
            3: Fraction(10, 35)
        }
    })

    np_repr = policy_to_numpy(policy=policy, num_states=3, num_actions=4)

    assert np_repr.shape == (3, 4)

    assert np.allclose(np_repr[0], np.array([3/5, 1/10, 1/5, 1/10]))
    assert np.allclose(np_repr[1], np.array([1/100, 2/100, 3/100, 94/100]))
    assert np.allclose(np_repr[2], np.array([6/35, 4/35, 15/35, 10/35]))
