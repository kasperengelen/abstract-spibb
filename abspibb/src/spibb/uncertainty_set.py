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

from typing import Callable, Optional, Literal

import numpy as np

from abspibb.src.spibb.dataset import Dataset
from abspibb.src.spibb.mle_instantiation import count_states_actions


class UncertaintySet:
    """
        Represents the set of states for which there is not sufficient statistical data.
    """
    def __init__(self, pairs: set[tuple[int, int]]):
        self.pairs = pairs

    def get_sa_pairs(self) -> set[tuple[int, int]]:
        """
            Retrieve the (state, action) pairs that make up the uncertainty set.
        """
        return self.pairs

    def get_states(self) -> set[int]:
        """
            Retrieve the states in the uncertainty set.
        """
        return {state for state, _ in self.pairs}

    def get_mask(self, state: int, num_actions: int) -> np.ndarray[tuple[Literal["1"]], np.dtype[int]]:
        """
            Retrieve a numpy mask that represents the uncertainty set.

            This returns an array with shape (num_actions, 1) of 0 or 1. If 0 then the action
            is uncertain. It is assumed that all actions are in {0, ..., num_actions - 1}.
        """

        uncertain_actions = {a for (s, a) in self.pairs if s == state}
        retval = np.ones((num_actions), dtype=int)
        for uncertain_action in uncertain_actions:
            retval[uncertain_action] = 0

        return retval


def get_uncertainty_set(data: Dataset,
                        num_transitions: int,
                        min_count: int,
                        concrete_to_abs: Optional[Callable[[int], int]] = None
                        ) -> UncertaintySet:
    """
        Given a dataset, this will return the set of a state-action pairs that are seen
        strictly less than "min_count" times.

        Each tuple is like (action, state, next_state, reward).
    """
    # create list of pairs that were encountered
    transition_data = data.state_transitions
    num_states, num_actions = count_states_actions(data=transition_data, num_transitions=num_transitions,
                                                   concrete_to_abs=concrete_to_abs)
    pair_counts = np.zeros((num_states, num_actions))

    for tuple_idx in range(num_transitions):
        state = transition_data[tuple_idx, 0]
        action = transition_data[tuple_idx, 1]

        # if the abstraction is present, we abstract away the dataset on the fly
        if concrete_to_abs is not None:
            state = concrete_to_abs(state)

        pair_counts[(state, action)] += 1

    uncertain_pairs = {(state, action) for state in range(num_states) for action in range(num_actions)
                       if pair_counts[state, action] < min_count}

    return UncertaintySet(pairs=uncertain_pairs)
