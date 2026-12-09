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

import os
import pickle
from pathlib import Path
from typing import Callable, Optional

from abspibb.src.spibb.Policy import Policy

AbstractStateType = tuple[int, frozenset[int]]


class Abstraction:
    """
        Represents an abstraction (i.e., which states should be merged together into abstract states).
    """
    def __init__(self, num_concrete_states: int,
                 concrete_to_abs: Optional[dict[int, int]]=None,
                 abs_to_concrete: Optional[dict[int, set[int]]]=None):
        """
            The abstraction functions maps concrete states to an abstract state.

            The MDP associated with this MDP is assumed to have states {0, ..., num_states-1}.
        """

        if abs_to_concrete is None and concrete_to_abs is None:
            raise ValueError("Either 'abs_to_concrete' or 'concrete_to_abs' must be specified.")

        self.num_concrete_states = num_concrete_states

        # prepare the dictionaries in both directions
        if abs_to_concrete is not None:
            self.abs_to_concrete = abs_to_concrete
            self.concrete_to_abs = dict()
            for abstract_id, concrete_states in abs_to_concrete.items():
                for concrete in concrete_states:
                    self.concrete_to_abs[concrete] = abstract_id
            self.abstract_states = {(abstract_id, frozenset(concrete_states))
                                    for abstract_id, concrete_states in self.abs_to_concrete.items()}
        else:
            self.concrete_to_abs = concrete_to_abs
            self.abs_to_concrete = dict()
            for concrete in range(num_concrete_states):
                abstract = self.concrete_to_abs[concrete]
                if abstract not in self.abs_to_concrete:
                    self.abs_to_concrete[abstract] = set()
                self.abs_to_concrete[abstract].add(concrete)
            self.abstract_states = {(abstract_id, frozenset(concrete_states))
                                    for abstract_id, concrete_states in self.abs_to_concrete.items()}

    def get_concrete_to_abs_func(self) -> Callable[[int], int]:
        """
            Retrieve a function that maps concrete states to abstract states.
        """
        return lambda c: self.concrete_to_abs[c]

    def get_num_abstract_states(self) -> int:
        """
            Determine the number of abstract states.
        """
        return len(self.abstract_states)

    def get_abstract_states(self) -> set[AbstractStateType]:
        """
            Get the set of abstract states.
        """
        return self.abstract_states

    def convert_concrete_policy_to_abs(self, concrete_policy: Policy):
        """
            Given a policy for a concrete MDP, this will convert it into an equivalent policy
            defined on the abstract states (given by the concrete-to-abstract function).

            For any two concrete states that map to the same abstract states, this policy should behave the same.
        """
        new_mapping = dict()
        for concrete_state in range(self.num_concrete_states):
            abstract_state = self.concrete_to_abs[concrete_state]
            action_distr = concrete_policy.get_distribution_for_state(state=concrete_state)

            if abstract_state in new_mapping:
                # sanity check on duplicates
                assert new_mapping[abstract_state] == action_distr, \
                    "Error: policy is not consistent with the abstraction"
            else:
                # add to mapping
                new_mapping[abstract_state] = action_distr

        return Policy(new_mapping)


    def convert_abs_policy_to_concrete(self, abs_policy: Policy):
        """
            Given a policy defined on the abstract states, convert it into an equivalent policy
            defined on the concrete states.
        """
        new_mapping = dict()

        for abstract_state_id, concrete_states in self.abstract_states:
            for concrete_state in concrete_states:
                new_mapping[concrete_state] = abs_policy.get_distribution_for_state(state=abstract_state_id)

        return Policy(new_mapping)

    def get_concrete_states_for_abs(self, abstract_id: int) -> set[int]:
        """
            Retrieve the set of concrete states associated with the abstract state.
        """
        return self.abs_to_concrete[abstract_id]


def read_abstraction_from_file(file: Path) -> Abstraction:
    """
        Read abstraction from pickle.
    """

    if not file.is_file():
        raise ValueError(f"File '{file}' not found.")
    else:
        print(f"File '{file}' exists.")

    print(f"Currently in folder '{os.getcwd()}'")
    print(f"Reading '{file.absolute()}'.")

    with open(file, 'rb') as f_in:
        abstraction = pickle.load(f_in)
        assert isinstance(abstraction, Abstraction), "Error: object that was read is not an Abstraction object."

    return abstraction


def write_abstraction_to_file(abstraction: Abstraction, file: Path):
    """
        Store abstraction as pickle.
    """
    assert isinstance(abstraction, Abstraction)
    with open(file, 'wb') as f_in:
        pickle.dump(obj=abstraction, file=f_in)
