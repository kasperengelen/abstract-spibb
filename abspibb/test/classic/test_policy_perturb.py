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

from abspibb.src.spibb.Policy import Policy
from abspibb.src.spibb.behavioural_policy_creation import perturb_policy


class _FakeMDP_:
    """
        Mocked class.
    """
    def __init__(self):
        pass

    def get_num_states(self):
        return 3

    def get_num_actions(self):
        return 3


def test_policy_perturb():
    """
        Test that policies can be correctly perturbed to create suboptimal policies.
    """
    # create some deterministic policy
    opt_policy = Policy(mapping={
        0: {
            0: Fraction(1),
        },
        1: {
            2: Fraction(1),
        },
        2: {
            1: Fraction(1),
        }
    })

    perturbed = perturb_policy(mdp=_FakeMDP_(), optimal_policy=opt_policy,
                               alpha=Fraction(2, 5))

    expected = Policy(mapping={
        0: {
            0: Fraction(3, 5),
            1: Fraction(1, 5),
            2: Fraction(1, 5),
        },
        1: {
            0: Fraction(1, 5),
            1: Fraction(1, 5),
            2: Fraction(3, 5),
        },
        2: {
            0: Fraction(1, 5),
            1: Fraction(3, 5),
            2: Fraction(1, 5),
        }
    })

    assert expected == perturbed

