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

from abspibb.src.datatypes import REWARDS_DTYPE, PROBABILITY_DTYPE


class MDP:
    def __init__(self, probabilities, rewards, initial_state):
        """
            Probabilities: an (S,A,S) ndarray of probabilities
            Rewards: an (S,A) ndarray of rewards
        """
        self.probabilities = probabilities
        self.rewards = rewards
        self.initial_state = initial_state

        assert len(self.probabilities.shape) == 3  # P(s,a,s')
        assert len(self.rewards.shape) == 2  # R(s,a)

        # assert that the number of states is everywhere the same
        assert self.probabilities.shape[0] == self.probabilities.shape[2]
        assert self.probabilities.shape[0] == self.rewards.shape[0]

        # assert that the number of states is everywhere the same
        assert self.probabilities.shape[1] == self.rewards.shape[1]

        # assert that the initial state is within the state set
        assert 0 <= self.initial_state < self.probabilities.shape[0]

        assert probabilities.dtype == PROBABILITY_DTYPE or probabilities.dtype == Fraction, \
            "Error, probabilities must be 'PROBABILITY_DTYPE' or Fraction"
        assert rewards.dtype == REWARDS_DTYPE or rewards.dtype == Fraction, \
            "Error, probabilities and rewards must be 'REWARDS_DTYPE' or Fraction."

        if rewards.dtype == Fraction:
            self.max_reward = max(self.get_rewards()[state, action] for state in range(self.get_num_states())
                                     for action in range(self.get_num_actions()))

            assert isinstance(self.max_reward, Fraction)
            assert self.rewards.dtype == Fraction
        else:
            self.max_reward = None

    def get_num_states(self) -> int:
        """
            Retrieve the number of states.
        """
        return self.probabilities.shape[0]

    def get_states(self) -> set[int]:
        """
            Retrieve a set of states.
        """
        return set(range(self.get_num_states()))

    def get_num_actions(self) -> int:
        """
            Retrieve the number of actions. This is the same for all states.
        """
        return self.probabilities.shape[1]

    def get_actions(self):
        """
            Retrieve a set of actions.
        """
        return set(range(self.get_num_actions()))

    def get_probs(self):
        """
            Retrieve an P(s,a,s') probability ndarray.
        """
        return self.probabilities

    def get_rewards(self):
        """
            Retrieve an R(s,a) reward ndarray.
        """
        return self.rewards

    def get_rmax(self):
        """
            Retrieve the maximal reward in the R(s,a) reward matrix.
        """
        assert isinstance(self.max_reward, Fraction)
        assert self.rewards.dtype == Fraction

        return self.max_reward


    def get_initial_state(self):
        """
            Retrieve the initial state.
        """
        return self.initial_state
