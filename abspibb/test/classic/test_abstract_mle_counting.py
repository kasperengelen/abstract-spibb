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
from abspibb.src.spibb.transition_counter import TransitionCounter


def test_abstract_mle_counting():
    """
        Test to verify that the abstraction mechanism influences the MLE sampling behaviour as expected.
    """

    abstract_cntr = TransitionCounter(num_states=3, num_actions=3, do_abstraction=True)
    concrete_cntr = TransitionCounter(num_states=4, num_actions=3, do_abstraction=False)

    abstraction = Abstraction(num_concrete_states=4, concrete_to_abs={
        0: 0,
        1: 1,
        2: 1,
        3: 2,
    })

    # assert that no abstract transitions have been seen yet
    for state in range(3):
        for action in range(3):
            assert abstract_cntr.get_sa_count(state, action) == 0
            for succ in range(3):
                assert abstract_cntr.get_transition_count(state, action, succ) == 0

    # assert that no concrete transitions have been seen yet, and also test the abstraction mechanism
    for state in range(4):
        for action in range(3):
            assert concrete_cntr.get_sa_count(state, action) == 0
            abs_state = abstraction.get_concrete_to_abs_func()(state)
            assert concrete_cntr.get_sa_count(abs_state, action) == 0
            for succ in range(4):
                assert concrete_cntr.get_transition_count(state, action, succ) == 0
                abs_succ = abstraction.get_concrete_to_abs_func()(succ)
                assert concrete_cntr.get_transition_count(abs_state, action, abs_succ) == 0

    # assert the trivial uncertainty sets for an empty dataset
    assert concrete_cntr.get_uncertainty(min_count=0).get_sa_pairs() == set()
    assert concrete_cntr.get_uncertainty(min_count=1).get_sa_pairs() == {(s, a) for s in range(4) for a in range(3)}
    assert concrete_cntr.get_uncertainty(min_count=200).get_sa_pairs() == {(s, a) for s in range(4) for a in range(3)}
    assert concrete_cntr.get_uncertainty(min_count=500).get_sa_pairs() == {(s, a) for s in range(4) for a in range(3)}

    assert abstract_cntr.get_uncertainty(min_count=0).get_sa_pairs() == set()
    assert abstract_cntr.get_uncertainty(min_count=1).get_sa_pairs() == {(s, a) for s in range(3) for a in range(3)}
    assert abstract_cntr.get_uncertainty(min_count=200).get_sa_pairs() == {(s, a) for s in range(3) for a in range(3)}
    assert abstract_cntr.get_uncertainty(min_count=500).get_sa_pairs() == {(s, a) for s in range(3) for a in range(3)}

    # we first do very few samples, and then check how the concrete pair (1,0) differs from (2,0) and how they
    # related to abstract pair (1,0)
    concrete_cntr.update(transitions=np.array([(1, 0, 2), (2, 0, 1), (2, 0, 0)]), rewards=np.array([1.0, 1.0, 1.0]),
                         abstraction=None)
    abstract_cntr.update(transitions=np.array([(1, 0, 2), (2, 0, 1), (2, 0, 0)]), rewards=np.array([1.0, 1.0, 1.0]),
                         abstraction=abstraction)

    # less than zero is impossible, edge case
    assert concrete_cntr.get_uncertainty(min_count=0).get_sa_pairs() == set()

    # the pairs (1,0), (2,0) have been seen once and twice, respectively.
    assert concrete_cntr.get_uncertainty(min_count=1).get_sa_pairs() == {(s, a) for s in range(4) for a in range(3) if (s,a) not in {(1,0), (2,0)}}

    # the pair (2,0) has been seen twice
    assert concrete_cntr.get_uncertainty(min_count=2).get_sa_pairs() == {(s, a) for s in range(4) for a in range(3) if (s,a) not in {(2,0)}}

    # higher min_count thresholds have not yet been reached
    assert concrete_cntr.get_uncertainty(min_count=3).get_sa_pairs() == {(s, a) for s in range(4) for a in range(3)}
    assert concrete_cntr.get_uncertainty(min_count=200).get_sa_pairs() == {(s, a) for s in range(4) for a in range(3)}
    assert concrete_cntr.get_uncertainty(min_count=500).get_sa_pairs() == {(s, a) for s in range(4) for a in range(3)}

    # less than zero is impossible, edge case
    assert abstract_cntr.get_uncertainty(min_count=0).get_sa_pairs() == set()

    # concrete pairs (1, a) and (2, a) have been merged into abstract (1, a) for all a.
    assert abstract_cntr.get_uncertainty(min_count=1).get_sa_pairs() == {(s, a) for s in range(3) for a in range(3) if (s,a) not in {(1,0)}}
    assert abstract_cntr.get_uncertainty(min_count=2).get_sa_pairs() == {(s, a) for s in range(3) for a in range(3) if (s,a) not in {(1,0)}}
    assert abstract_cntr.get_uncertainty(min_count=3).get_sa_pairs() == {(s, a) for s in range(3) for a in range(3) if (s,a) not in {(1,0)}}

    # abstract sa pair (1, 0) has been seen three times
    assert abstract_cntr.get_uncertainty(min_count=4).get_sa_pairs() == {(s, a) for s in range(3) for a in range(3)}
    assert abstract_cntr.get_uncertainty(min_count=200).get_sa_pairs() == {(s, a) for s in range(3) for a in range(3)}
    assert abstract_cntr.get_uncertainty(min_count=500).get_sa_pairs() == {(s, a) for s in range(3) for a in range(3)}

    # flood data
    for state in range(4):
        for action in range(3):
            for succ in range(4):
                concrete_cntr.update(transitions=np.array([(state, action, succ)]*1000),
                                     rewards=np.array([1.0]*1000),
                                     abstraction=None)
                abstract_cntr.update(transitions=np.array([(state, action, succ)]*1000),
                                     rewards=np.array([1.0]*1000),
                                     abstraction=abstraction)

    # assert that everything has been seen now
    assert abstract_cntr.get_uncertainty(min_count=0).get_sa_pairs() == set()
    assert abstract_cntr.get_uncertainty(min_count=1).get_sa_pairs() == set()
    assert abstract_cntr.get_uncertainty(min_count=2).get_sa_pairs() == set()
    assert abstract_cntr.get_uncertainty(min_count=3).get_sa_pairs() == set()
    assert abstract_cntr.get_uncertainty(min_count=4).get_sa_pairs() == set()
    assert abstract_cntr.get_uncertainty(min_count=5).get_sa_pairs() == set()
    assert abstract_cntr.get_uncertainty(min_count=100).get_sa_pairs() == set()
    assert abstract_cntr.get_uncertainty(min_count=200).get_sa_pairs() == set()
    assert abstract_cntr.get_uncertainty(min_count=300).get_sa_pairs() == set()

    assert concrete_cntr.get_uncertainty(min_count=0).get_sa_pairs() == set()
    assert concrete_cntr.get_uncertainty(min_count=1).get_sa_pairs() == set()
    assert concrete_cntr.get_uncertainty(min_count=2).get_sa_pairs() == set()
    assert concrete_cntr.get_uncertainty(min_count=3).get_sa_pairs() == set()
    assert concrete_cntr.get_uncertainty(min_count=4).get_sa_pairs() == set()
    assert concrete_cntr.get_uncertainty(min_count=5).get_sa_pairs() == set()
    assert concrete_cntr.get_uncertainty(min_count=100).get_sa_pairs() == set()
    assert concrete_cntr.get_uncertainty(min_count=200).get_sa_pairs() == set()
    assert concrete_cntr.get_uncertainty(min_count=300).get_sa_pairs() == set()
