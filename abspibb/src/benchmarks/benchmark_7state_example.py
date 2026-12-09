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

from abspibb.src.abstractions.abstraction import Abstraction
from abspibb.src.benchmarks.MDP import MDP
from abspibb.src.benchmarks.benchmark_common import get_zero_ndarray_rational
from abspibb.src.datatypes import PROBABILITY_DTYPE
from abspibb.src.spibb.dataset import REWARDS_DTYPE
from abspibb.src.spibb.mle_instantiation import sas_to_sa_rewards


def get_7state_example_float(make_ergodic: bool) -> MDP:
    """
        Small MDP for testing and demonstration purposes.

        This MDP has three rows and two columns + a final state. Every row has transitions to
        the row above, with different probabilities for the two columns. The top
        row has deterministic transitions to the two lower rows on the other column,
        and a transition to the final state.

        The "make_ergodic" argument makes the MDP more ergodic. If True, then the final state will have a
        transition back to states 0 and 1 (these are the two states on the bottom row).
    """
    # (row, col)
    tuple_to_id = {
        (0, 0): 0,
        (0, 1): 1,
        (1, 0): 2,
        (1, 1): 3,
        (2, 0): 4,
        (2, 1): 5,
        (3, 0): 6,
        (3, 1): 6
    }

    states = {0, 1, 2, 3, 4, 5, 6}
    actions = {0, 1, 2}

    transitions = np.zeros(shape=(len(states), len(actions), len(states)), dtype=PROBABILITY_DTYPE)
    rewards = np.zeros(shape=(len(states), len(actions), len(states)), dtype=REWARDS_DTYPE)

    # construct bottom rows
    for row in [0, 1]:
        col = 0
        current_state = tuple_to_id[(row, col)]

        # add self-loop on action 0
        transitions[current_state, 0, current_state] = 1
        if row == 1:
            rewards[current_state, 0, current_state] = 20.0
        elif row == 0:
            rewards[current_state, 0, current_state] = 15.5
        else:
            raise ValueError()

        # add upward transitions
        next_state_0 = tuple_to_id[(row + 1, col)]  # same col
        next_state_1 = tuple_to_id[(row + 1, 1 - col)]  # other col

        # probs are different across the rows
        if row == 1:
            probs_action_1 = [0.3, 0.7]  # should be the best action
            probs_action_2 = [0.8, 0.2]
        elif row == 0:
            probs_action_1 = [0.3, 0.7]  # should be the best action
            probs_action_2 = [0.6, 0.4]
        else:
            raise ValueError()

        transitions[current_state, 1, next_state_0] = probs_action_1[0]
        rewards[current_state, 1, next_state_0] = -0.5

        transitions[current_state, 1, next_state_1] = probs_action_1[1]
        rewards[current_state, 1, next_state_1] = -0.5

        transitions[current_state, 2, next_state_0] = probs_action_2[0]
        rewards[current_state, 2, next_state_0] = -0.7

        transitions[current_state, 2, next_state_1] = probs_action_2[1]
        rewards[current_state, 2, next_state_1] = -0.7

    for row in [0, 1]:
        col = 1
        current_state = tuple_to_id[(row, col)]

        # add self-loop on action 0
        transitions[current_state, 0, current_state] = 1
        if row == 1:
            rewards[current_state, 0, current_state] = 20.0
        elif row == 0:
            rewards[current_state, 0, current_state] = 15.5
        else:
            raise ValueError()

        # add upward transitions
        next_state_0 = tuple_to_id[(row + 1, col)]  # same col
        next_state_1 = tuple_to_id[(row + 1, 1 - col)]  # other col

        # probs are the same in the two rows
        probs_action_1 = [0.7, 0.3]
        probs_action_2 = [0.4, 0.6]

        if row == 1:
            reward_action_1 = -0.4
            reward_action_2 = -0.8
        elif row == 0:
            reward_action_1 = -0.5
            reward_action_2 = -0.7
        else:
            raise ValueError()

        transitions[current_state, 1, next_state_0] = probs_action_1[0]
        rewards[current_state, 1, next_state_0] = reward_action_1

        transitions[current_state, 1, next_state_1] = probs_action_1[1]
        rewards[current_state, 1, next_state_1] = reward_action_1

        transitions[current_state, 2, next_state_0] = probs_action_2[0]
        rewards[current_state, 2, next_state_0] = reward_action_2

        transitions[current_state, 2, next_state_1] = probs_action_2[1]
        rewards[current_state, 2, next_state_1] = reward_action_2

    # construct 2nd row
    for col in [0, 1]:
        current_state = tuple_to_id[(2, col)]
        next_state_0 = 6  # transition to final state

        next_state_1 = tuple_to_id[(1, 1 - col)]  # opposite col, one row down
        next_state_2 = tuple_to_id[(0, 1 - col)]  # opposite col, one row down

        transitions[current_state, 0, next_state_0] = 1.0
        transitions[current_state, 1, next_state_1] = 1.0
        transitions[current_state, 2, next_state_2] = 1.0
        if col == 0:
            rewards[current_state, 0, next_state_0] = 2.0
            # trick greedy agent into taking bad transitions
            rewards[current_state, 1, next_state_1] = 28.0
            rewards[current_state, 2, next_state_2] = 29.0
        elif col == 1:
            rewards[current_state, 0, next_state_0] = 6.0
            # trick greedy agent into taking bad transitions
            rewards[current_state, 1, next_state_1] = 30.0
            rewards[current_state, 2, next_state_2] = 31.0
        else:
            raise ValueError()

    # construct final state (3rd row)
    transitions[6, 0, 6] = 1.0
    rewards[6, 0, 6] = 100.0

    if make_ergodic:
        transitions[6, 1, 0] = 1.0
        transitions[6, 2, 1] = 1.0
        rewards[6, 1, 0] = 3.0
        rewards[6, 2, 1] = 3.0
    else:
        transitions[6, 1, 6] = 1.0
        transitions[6, 2, 6] = 1.0
        rewards[6, 1, 6] = 3.0
        rewards[6, 2, 6] = 3.0

    # translate R(s,a,s') to R(s,a)
    sa_rewards = sas_to_sa_rewards(probabilities=transitions, rewards=rewards)

    return MDP(probabilities=transitions, rewards=sa_rewards, initial_state=0)


def get_7state_example_rational(make_ergodic: bool) -> MDP:
    """
        Small MDP for testing and demonstration purposes.

        This MDP has three rows and two columns + a final state. Every row has transitions to
        the row above, with different probabilities for the two columns. The top
        row has deterministic transitions to the two lower rows on the other column,
        and a transition to the final state.

        The "make_ergodic" argument makes the MDP more ergodic. If True, then the final state will have a
        transition back to states 0 and 1 (these are the two states on the bottom row).
    """
    # (row, col)
    tuple_to_id = {
        (0, 0): 0,
        (0, 1): 1,
        (1, 0): 2,
        (1, 1): 3,
        (2, 0): 4,
        (2, 1): 5,
        (3, 0): 6,
        (3, 1): 6
    }

    states = {0, 1, 2, 3, 4, 5, 6}
    actions = {0, 1, 2}

    # Some are integer zero and not Fraction 0
    transitions = get_zero_ndarray_rational((len(states), len(actions), len(states)))
    rewards = get_zero_ndarray_rational((len(states), len(actions), len(states)))

    # construct bottom rows
    for row in [0, 1]:
        col = 0
        current_state = tuple_to_id[(row, col)]

        # add self-loop on action 0
        transitions[current_state, 0, current_state] = Fraction(1)
        if row == 1:
            rewards[current_state, 0, current_state] = Fraction(20)
        elif row == 0:
            rewards[current_state, 0, current_state] = Fraction(31, 2)  # 15.5
        else:
            raise ValueError()

        # add upward transitions
        next_state_0 = tuple_to_id[(row + 1, col)]  # same col
        next_state_1 = tuple_to_id[(row + 1, 1 - col)]  # other col

        # probs are different across the rows
        if row == 1:
            probs_action_1 = [Fraction(3, 10), Fraction(7, 10)]  # should be the best action
            probs_action_2 = [Fraction(8, 10), Fraction(2, 10)]
        elif row == 0:
            probs_action_1 = [Fraction(3, 10), Fraction(7, 10)]  # should be the best action
            probs_action_2 = [Fraction(6, 10), Fraction(4, 10)]
        else:
            raise ValueError()

        transitions[current_state, 1, next_state_0] = probs_action_1[0]
        rewards[current_state, 1, next_state_0] = Fraction(-1, 2)

        transitions[current_state, 1, next_state_1] = probs_action_1[1]
        rewards[current_state, 1, next_state_1] = Fraction(-1, 2)

        transitions[current_state, 2, next_state_0] = probs_action_2[0]
        rewards[current_state, 2, next_state_0] = Fraction(-7, 10)

        transitions[current_state, 2, next_state_1] = probs_action_2[1]
        rewards[current_state, 2, next_state_1] = Fraction(-7, 10)

    for row in [0, 1]:
        col = 1
        current_state = tuple_to_id[(row, col)]

        # add self-loop on action 0
        transitions[current_state, 0, current_state] = Fraction(1)
        if row == 1:
            rewards[current_state, 0, current_state] = Fraction(20)
        elif row == 0:
            rewards[current_state, 0, current_state] = Fraction(31, 2)  # 15.5
        else:
            raise ValueError()

        # add upward transitions
        next_state_0 = tuple_to_id[(row + 1, col)]  # same col
        next_state_1 = tuple_to_id[(row + 1, 1 - col)]  # other col

        # probs are the same in the two rows
        probs_action_1 = [Fraction(7, 10), Fraction(3, 10)]
        probs_action_2 = [Fraction(4, 10), Fraction(6, 10)]

        if row == 1:
            reward_action_1 = Fraction(-4, 10)
            reward_action_2 = Fraction(-8, 10)
        elif row == 0:
            reward_action_1 = Fraction(-5, 10)
            reward_action_2 = Fraction(-7, 10)
        else:
            raise ValueError()

        transitions[current_state, 1, next_state_0] = probs_action_1[0]
        rewards[current_state, 1, next_state_0] = reward_action_1

        transitions[current_state, 1, next_state_1] = probs_action_1[1]
        rewards[current_state, 1, next_state_1] = reward_action_1

        transitions[current_state, 2, next_state_0] = probs_action_2[0]
        rewards[current_state, 2, next_state_0] = reward_action_2

        transitions[current_state, 2, next_state_1] = probs_action_2[1]
        rewards[current_state, 2, next_state_1] = reward_action_2

    # construct 2nd row
    for col in [0, 1]:
        current_state = tuple_to_id[(2, col)]
        next_state_0 = 6  # transition to final state

        next_state_1 = tuple_to_id[(1, 1 - col)]  # opposite col, one row down
        next_state_2 = tuple_to_id[(0, 1 - col)]  # opposite col, one row down

        transitions[current_state, 0, next_state_0] = Fraction(1)
        transitions[current_state, 1, next_state_1] = Fraction(1)
        transitions[current_state, 2, next_state_2] = Fraction(1)
        if col == 0:
            rewards[current_state, 0, next_state_0] = Fraction(2)
            # trick greedy agent into taking bad transitions
            rewards[current_state, 1, next_state_1] = Fraction(28)
            rewards[current_state, 2, next_state_2] = Fraction(29)
        elif col == 1:
            rewards[current_state, 0, next_state_0] = Fraction(6)
            # trick greedy agent into taking bad transitions
            rewards[current_state, 1, next_state_1] = Fraction(30)
            rewards[current_state, 2, next_state_2] = Fraction(31)
        else:
            raise ValueError()

    # construct final state (3rd row)
    transitions[6, 0, 6] = Fraction(1)
    rewards[6, 0, 6] = Fraction(100)

    if make_ergodic:
        transitions[6, 1, 0] = Fraction(1)
        transitions[6, 2, 1] = Fraction(1)
        rewards[6, 1, 0] = Fraction(3)
        rewards[6, 2, 1] = Fraction(3)
    else:
        transitions[6, 1, 6] = Fraction(1)
        transitions[6, 2, 6] = Fraction(1)
        rewards[6, 1, 6] = Fraction(3)
        rewards[6, 2, 6] = Fraction(3)

    # translate R(s,a,s') to R(s,a)
    sa_rewards = sas_to_sa_rewards(probabilities=transitions, rewards=rewards)

    return MDP(probabilities=transitions, rewards=sa_rewards, initial_state=0)


def get_7state_abstraction(make_ergodic: bool) -> Abstraction:
    """
        Get the abstraction for the 7state example.
    """
    abstract_to_concrete = {
        0: {0, 2},  # left col
        1: {1, 3},  # right col
        2: {4, 5},  # second row
        3: {6}  # final state
    }

    mdp = get_7state_example_float(make_ergodic=make_ergodic)
    return Abstraction(
        num_concrete_states=mdp.get_num_states(),
        abs_to_concrete=abstract_to_concrete
    )
