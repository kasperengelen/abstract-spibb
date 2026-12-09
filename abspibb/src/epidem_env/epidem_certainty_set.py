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


class EpidemCertaintySet:
    """
        Encodes a set of certain state action pairs.
    """
    def __init__(self, certainty_df: pd.DataFrame):
        assert certainty_df.columns.tolist() == ['state', 'action', 'succ', 'count_sas', 'count_sa', 'prob']
        self.certainty_df = certainty_df


    def get_interesting_states(self) -> set[int]:
        """
            Retrieve the states that have at least one certain (s,a) pair.
        """
        return set(self.certainty_df['state'].unique())

    def get_certain_pairs(self) -> set[tuple[int, int]]:
        """
            Retrieve a set of certain sa pairs.
        """
        unique_sa = self.certainty_df[['state', 'action']].drop_duplicates()
        unique_sa_tuples = set(unique_sa.itertuples(index=False, name=None))
        return unique_sa_tuples

    def get_improving_states(self) -> set[int]:
        """
            Retrieve the states that at least have two certain (s,a) pairs.
        """
        unique_sa = self.certainty_df[['state', 'action']].drop_duplicates()
        states = unique_sa['state'].value_counts()
        repeated_states = states[states >= 2].index.tolist()
        # degenerate_states = states[states < 2].index.tolist()

        return set(repeated_states)

    def get_certain_mask(self, state: int) -> list[int]:
        """
            Retrieve a list of actions that are certain
        """

        # sa pairs that are certain
        unique_sa = self.certainty_df[['state', 'action']].drop_duplicates()

        # retrieve the values that are related to the specified state
        actions_for_state = unique_sa[unique_sa['state'] == state]["action"]

        values = list(actions_for_state)

        return values
