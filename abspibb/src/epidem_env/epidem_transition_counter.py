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

from typing import Literal
import numpy as np
import pandas as pd
from numpy import dtype


from abspibb.src.epidem_env.epidem_mle_result import EpiMLEResult


class EpidemTransitionCounter:
    """
        Class that counts the transitions in a dataset, and computes the transition probabilities
        and uncertainty set.

        This is more efficient than re-counting the transitions every time. The behaviour is exactly the same
        as the "instantiate_mle" function.
    """
    def __init__(self):
        self.transitions = None
        self.rewards = None

    def update(self, transitions: np.ndarray[tuple[Literal["3"]], dtype[int]],
               rewards: np.ndarray[tuple[Literal["1"]], dtype[int]]):
        """
            Update the counters given the transitions and rewards.
        """

        self.transitions = transitions
        self.rewards = rewards

        # get the transitions
        df = pd.DataFrame.from_records(data=self.transitions, columns=["state", "action", "succ"])

        # counts
        sa_counts = df.groupby(['state', 'action']).size().reset_index(name='count_sa')
        sas_counts = df.groupby(['state', 'action', 'succ']).size().reset_index(name='count_sas')

        # merge, such that we get all columns
        self.merged_data = pd.merge(sas_counts, sa_counts, on=['state', 'action'], how='left')

        # Compute probability
        self.merged_data['prob'] = self.merged_data['count_sas'] / self.merged_data['count_sa']
        self.merged_data['prob'] = self.merged_data['prob'].fillna(0.0)
        self.merged_data['state'] = self.merged_data['state'].astype(int)
        self.merged_data['action'] = self.merged_data['action'].astype(int)
        self.merged_data['succ'] = self.merged_data['succ'].astype(int)

        assert self.merged_data.columns.tolist() == ['state', 'action', 'succ', 'count_sas', 'count_sa', 'prob'], \
            f"Error: got unexpected columns '{self.merged_data.columns.tolist()}'"

        # add rewards to (s,a,s) pairs
        df["rew"] = rewards

        # obtain a R(s,a,s') dataframe
        rew_sas = df.groupby(['state', 'action', 'succ']).agg(
            r_sas=('rew', 'mean')
        ).reset_index()
        rew_sas['r_sas'].fillna(0.0)

        # obtain R(s,a,s') dataframe
        rew_sa = df.groupby(['state', 'action']).agg(
            r_sa=('rew', 'mean')
        ).reset_index()

        self.merged_rew = pd.merge(rew_sas, rew_sa, on=['state', 'action'], how='left')

    def get_transition_count(self, state: int, action: int, next_state: int) -> int:
        """
            Retrieve the amount of times the specified transition has been seen.

            This is just for testing purposes.
        """
        match = self.merged_data[
                (self.merged_data['state'] == state) &
                (self.merged_data['action'] == action) &
                (self.merged_data['succ'] == next_state)
                ]
        if not match.empty:
            return match.iloc[0]['count_sas']
        else:
            raise ValueError("Error: value not found")

    def get_sa_count(self, state: int, action: int) -> int:
        """
            Retrieve the amount of times the specified state-action pair has been seen.

            This is just for testing purposes.
        """
        match = self.merged_data[
                (self.merged_data['state'] == state) &
                (self.merged_data['action'] == action)
                ]
        if not match.empty:
            return match.iloc[0]['count_sa']
        else:
            raise ValueError("Error: value not found")

    def get_mle_result(self, num_states: int, num_actions: int) -> EpiMLEResult:
        """
            Retrieve the P(s,a,s') and R(s,a,s').
        """
        return EpiMLEResult(prob_dataframe=self.merged_data, rew_dataframe=self.merged_rew,
                            num_states=num_states, num_actions=num_actions)
