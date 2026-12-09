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

from abspibb.src.abstractions.abstraction import Abstraction
from abspibb.src.spibb.Policy import Policy


def get_abstraction() -> Abstraction:
    return Abstraction(
        num_concrete_states=8,
        concrete_to_abs={
            0: 3,
            1: 2,
            2: 1,
            3: 0,
            4: 3,
            5: 2,
            6: 1,
            7: 0,
        })


def test_concrete_to_abs():
    """
        Test to verify that concrete states can be converted to abstract states.
    """
    abstraction = get_abstraction()

    func = abstraction.get_concrete_to_abs_func()

    assert func(0) == 3
    assert func(1) == 2
    assert func(2) == 1
    assert func(3) == 0
    assert func(4) == 3
    assert func(5) == 2
    assert func(6) == 1
    assert func(7) == 0


def test_abs_to_concrete():
    """
        Test to verify that abstract states can be converted to concrete states.
    """
    abstraction = get_abstraction()

    assert abstraction.get_concrete_states_for_abs(abstract_id=0) == {3, 7}
    assert abstraction.get_concrete_states_for_abs(abstract_id=1) == {2, 6}
    assert abstraction.get_concrete_states_for_abs(abstract_id=2) == {1, 5}
    assert abstraction.get_concrete_states_for_abs(abstract_id=3) == {0, 4}


def test_get_abstract_states():
    """
        Test to verify that abstract states can be retrieved.
    """
    abstraction = get_abstraction()
    assert abstraction.get_abstract_states() == {
        (0, frozenset({3, 7})),
        (1, frozenset({2, 6})),
        (2, frozenset({1, 5})),
        (3, frozenset({0, 4}))
    }

    assert abstraction.get_num_abstract_states() == 4

def test_convert_policy_concrete_to_abs():
    """
        Test to verify that a concrete policy can be converted to an abstract one.
    """
    abstraction = get_abstraction()

    concrete_policy = Policy(mapping={
        0: {
            0: Fraction(3, 4),
            1: Fraction(1, 4)
        },
        1: {
            0: Fraction(1, 5),
            1: Fraction(4, 5)
        },
        2: {
            0: Fraction(17, 19),
            1: Fraction(2, 19)
        },
        3: {
            0: Fraction(5, 8),
            1: Fraction(3, 8)
        },

        4: {
            0: Fraction(3, 4),
            1: Fraction(1, 4)
        },
        5: {
            0: Fraction(1, 5),
            1: Fraction(4, 5)
        },
        6: {
            0: Fraction(17, 19),
            1: Fraction(2, 19)
        },
        7: {
            0: Fraction(5, 8),
            1: Fraction(3, 8)
        },
    })

    abstract_policy = abstraction.convert_concrete_policy_to_abs(concrete_policy=concrete_policy)

    assert abstract_policy.get_states() == {0,1,2,3}
    assert abstract_policy.get_states() == {a for a, _ in abstraction.get_abstract_states()}

    assert abstract_policy.get_action_prob(0, 0) == concrete_policy.get_action_prob(7, 0)
    assert abstract_policy.get_action_prob(0, 0) == concrete_policy.get_action_prob(3, 0)
    assert abstract_policy.get_action_prob(1, 0) == concrete_policy.get_action_prob(6, 0)
    assert abstract_policy.get_action_prob(1, 0) == concrete_policy.get_action_prob(2, 0)
    assert abstract_policy.get_action_prob(2, 0) == concrete_policy.get_action_prob(5, 0)
    assert abstract_policy.get_action_prob(2, 0) == concrete_policy.get_action_prob(1, 0)
    assert abstract_policy.get_action_prob(3, 0) == concrete_policy.get_action_prob(4, 0)
    assert abstract_policy.get_action_prob(3, 0) == concrete_policy.get_action_prob(0, 0)

    assert abstract_policy.get_action_prob(0, 1) == concrete_policy.get_action_prob(7, 1)
    assert abstract_policy.get_action_prob(0, 1) == concrete_policy.get_action_prob(3, 1)
    assert abstract_policy.get_action_prob(1, 1) == concrete_policy.get_action_prob(6, 1)
    assert abstract_policy.get_action_prob(1, 1) == concrete_policy.get_action_prob(2, 1)
    assert abstract_policy.get_action_prob(2, 1) == concrete_policy.get_action_prob(5, 1)
    assert abstract_policy.get_action_prob(2, 1) == concrete_policy.get_action_prob(1, 1)
    assert abstract_policy.get_action_prob(3, 1) == concrete_policy.get_action_prob(4, 1)
    assert abstract_policy.get_action_prob(3, 1) == concrete_policy.get_action_prob(0, 1)

def test_convert_policy_abs_to_concrete():
    """
        Test to verify that a abstract policy can be converted to a concrete one.
    """
    abstraction = get_abstraction()

    abstract_policy = Policy(mapping={
        3: {
            0: Fraction(3, 4),
            1: Fraction(1, 4)
        },
        2: {
            0: Fraction(1, 5),
            1: Fraction(4, 5)
        },
        1: {
            0: Fraction(17, 19),
            1: Fraction(2, 19)
        },
        0: {
            0: Fraction(5, 8),
            1: Fraction(3, 8)
        },
    })

    concrete_policy = abstraction.convert_abs_policy_to_concrete(abs_policy=abstract_policy)

    assert abstract_policy.get_action_prob(0, 0) == concrete_policy.get_action_prob(7, 0)
    assert abstract_policy.get_action_prob(0, 0) == concrete_policy.get_action_prob(3, 0)
    assert abstract_policy.get_action_prob(1, 0) == concrete_policy.get_action_prob(6, 0)
    assert abstract_policy.get_action_prob(1, 0) == concrete_policy.get_action_prob(2, 0)
    assert abstract_policy.get_action_prob(2, 0) == concrete_policy.get_action_prob(5, 0)
    assert abstract_policy.get_action_prob(2, 0) == concrete_policy.get_action_prob(1, 0)
    assert abstract_policy.get_action_prob(3, 0) == concrete_policy.get_action_prob(4, 0)
    assert abstract_policy.get_action_prob(3, 0) == concrete_policy.get_action_prob(0, 0)

    assert abstract_policy.get_action_prob(0, 1) == concrete_policy.get_action_prob(7, 1)
    assert abstract_policy.get_action_prob(0, 1) == concrete_policy.get_action_prob(3, 1)
    assert abstract_policy.get_action_prob(1, 1) == concrete_policy.get_action_prob(6, 1)
    assert abstract_policy.get_action_prob(1, 1) == concrete_policy.get_action_prob(2, 1)
    assert abstract_policy.get_action_prob(2, 1) == concrete_policy.get_action_prob(5, 1)
    assert abstract_policy.get_action_prob(2, 1) == concrete_policy.get_action_prob(1, 1)
    assert abstract_policy.get_action_prob(3, 1) == concrete_policy.get_action_prob(4, 1)
    assert abstract_policy.get_action_prob(3, 1) == concrete_policy.get_action_prob(0, 1)


def test_two_ctor_parameters():
    """
        Test to verify that an Abstraction can be constructed using both a concrete-to-abs dict as well
        as an abs-to-concrete dict.
    """

    abs_a = Abstraction(
        num_concrete_states=8,
        concrete_to_abs={
            0: 3,
            1: 2,
            2: 1,
            3: 0,
            4: 3,
            5: 2,
            6: 1,
            7: 0,
        })

    abs_b = Abstraction(
        num_concrete_states=8,
        abs_to_concrete={
            0: {3, 7},
            1: {2, 6},
            2: {1, 5},
            3: {0, 4}
        }
    )

    assert abs_a.get_abstract_states() == abs_b.get_abstract_states()
    assert abs_a.get_num_abstract_states() == abs_b.get_num_abstract_states()

    for abs_state, concrete_states_a in abs_a.get_abstract_states():
        assert abs_b.get_concrete_states_for_abs(abs_state) == concrete_states_a
