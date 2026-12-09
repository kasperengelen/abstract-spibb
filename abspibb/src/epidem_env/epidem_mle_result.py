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
import pandas as pd
from scipy.sparse import coo_matrix
from abspibb.src.epidem_env.epidem_certainty_set import EpidemCertaintySet


class EpiMLEResult:
    """
        Encodes the MLE-estimated probabilities.
    """
    def __init__(self, prob_dataframe: pd.DataFrame, rew_dataframe: pd.DataFrame, num_states: int, num_actions: int):
        """
            - prob_dataframe: contains the number of times states have been seen and this has columns ['state', 'action', 'succ', 'count_sas', 'count_sa', 'prob']
            - rew_dataframe: contains the empirical rewards and has columns ['state', 'action', 'succ', 'r_sas', 'r_sa']
        """
        assert prob_dataframe.columns.tolist() == ['state', 'action', 'succ', 'count_sas', 'count_sa', 'prob'], \
            f"Error: got unexpected columns '{prob_dataframe.columns.tolist()}'"
        self.prob_dataframe = prob_dataframe
        assert rew_dataframe.columns.tolist() == ['state', 'action', 'succ', 'r_sas', 'r_sa'], \
            f"Error: got unexpected columns '{rew_dataframe.columns.tolist()}'"
        self.rew_dataframe = rew_dataframe

        self.num_states = num_states
        self.num_actions = num_actions

        self.probs_sparce = None
        self.reward_matrix_space = None

    def get_num_states(self) -> int:
        """
            Returns the number of states.
        """
        return self.num_states

    def get_num_actions(self) -> int:
        """
            Returns the number of actions.
        """
        return self.num_actions

    def get_prob(self, state: int, action: int, next_state: int) -> float:
        """
            Retrieve P(s,a,s')
        """
        match = self.prob_dataframe[
                (self.prob_dataframe['state'] == state) &
                (self.prob_dataframe['action'] == action) &
                (self.prob_dataframe['succ'] == next_state)
                ]
        if not match.empty:
            return match.iloc[0]['prob']
        else:
            raise ValueError("Error: value not found")

    def get_rew_sas(self, state: int, action: int, next_state: int) -> float:
        """
            Retrieve R(s,a,s')
        """
        match = self.rew_dataframe[
                (self.rew_dataframe['state'] == state) &
                (self.rew_dataframe['action'] == action) &
                (self.rew_dataframe['succ'] == next_state)
                ]
        if not match.empty:
            return match.iloc[0]['r_sas']
        else:
            raise ValueError("Error: value not found")

    def get_rew_sa(self, state: int, action: int) -> float:
        """
            Retrieve R(s,a)
        """
        match = self.rew_dataframe[
                (self.rew_dataframe['state'] == state) &
                (self.rew_dataframe['action'] == action)
                ]
        if not match.empty:
            return match.iloc[0]['r_sa']
        else:
            raise ValueError("Error: value not found")

    def get_sa_reward_matrix(self):
        """
            Get an R(s,a) reward matrix.

            Section 2.2, p3
        """

        if self.reward_matrix_space is not None:
            return self.reward_matrix_space

        rows = self.rew_dataframe['state']
        cols = self.rew_dataframe['action']
        data = self.rew_dataframe['r_sa']

        self.reward_matrix_space = coo_matrix((data, (rows, cols)),
                                              shape=(self.num_states, self.num_actions)).tocsr()

        assert self.reward_matrix_space.shape == (self.num_states, self.num_actions)

        return self.reward_matrix_space

    def get_probs(self):
        """
            Get a probability P(s,a,s') tensor.

            Section 2.2, p3
        """

        if self.probs_sparce is not None:
            return self.probs_sparce

        rows = self.prob_dataframe['state'] * self.num_actions + self.prob_dataframe['action']
        cols = self.prob_dataframe['succ']
        data = self.prob_dataframe['prob']

        self.probs_sparce = coo_matrix((data, (rows, cols)),
                              shape=(self.num_states * self.num_actions, self.num_states)).tocsr()

        assert self.probs_sparce.shape == (self.num_states * self.num_actions, self.num_states), \
            f"Error: got shape '{self.probs_sparce.shape}'"

        return self.probs_sparce

    def get_certainty_set(self, min_count: int) -> EpidemCertaintySet:
        """
            Get the set of certain state action pairs.
        """
        filtered = self.prob_dataframe[self.prob_dataframe['count_sa'] >= min_count]
        return EpidemCertaintySet(certainty_df=filtered)
