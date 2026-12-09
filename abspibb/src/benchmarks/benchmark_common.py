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

import json
import pickle
from fractions import Fraction
from pathlib import Path
from typing import Optional

import numpy as np

from abspibb.src.benchmarks.MDP import MDP
from abspibb.src.datatypes import PROBABILITY_DTYPE, REWARDS_DTYPE
from abspibb.src.spibb.mle_instantiation import sas_to_sa_rewards


def get_zero_ndarray_rational(shape):
    retval = np.zeros(shape, dtype=object)

    for i, val in enumerate(retval.flat):
        retval.flat[i] = Fraction(0)

    return retval


def get_benchmark_json_folder() -> Path:
    """
        Retrieve the directory where all the benchmark JSON files are stored.
    """
    return Path(__file__).parent / "explicit_mdp_json_files"


def _get_num_actions_(data: dict) -> int:
    """
        Retrieve the number of actions in the MDP.
    """
    num_actions = -1
    for state in data:
        num_actions = max(num_actions, len(state["c"]))

    return num_actions


def _parse_expr_(expr: str, param_values: dict[str, Fraction]) -> Fraction:
    """
        Parse an arithmetic expression. The param_values dict maps variable names to floats.
    """

    # copy
    local_values = dict(param_values)
    local_values["int_val"] = lambda x: Fraction(x)  # function

    value = eval(expr, local_values)

    if isinstance(value, int):
        value = Fraction(value)

    return value


def read_explicit_format_mdp(file: Path, param_values: Optional[dict[str, Fraction]] = None,
                             parse_as_rational: bool = False) -> MDP:
    """
        Read an MDP from the specified explicit json file.

        The state identifiers in the JSON are preserved. The action identifiers are ignored.

        If 'parse_as_rational' is True, then all values are stored as Fraction objects.
        If 'param_values' is provided, then these will be used to resolve any variables in the JSON file.
    """

    if param_values is None:
        param_values = dict()

    # read the explicit format with annotations
    with open(file) as in_file:
        data = json.load(in_file)

    initial_state_id = None

    num_states = len(data)
    num_actions = _get_num_actions_(data=data)

    if parse_as_rational:
        probabilities = get_zero_ndarray_rational(shape=(num_states, num_actions, num_states))
        rewards = get_zero_ndarray_rational(shape=(num_states, num_actions, num_states))
    else:
        probabilities = np.zeros(shape=(num_states, num_actions, num_states), dtype=PROBABILITY_DTYPE)
        rewards = np.zeros_like(probabilities, dtype=REWARDS_DTYPE)

    for state in data:
        state_id = state["id"]
        if "lab" in state and "init" in state["lab"]:
            if initial_state_id is None:
                initial_state_id = state_id
            else:
                raise ValueError("Error: duplicate initial state.")

        assert len(state["c"]) == num_actions, "Error: not all states have the same number of actions."

        for action_id, choice in enumerate(state["c"]):

            # retrieve the probabilities
            cur_sum_prob = Fraction(0)
            for succ in choice["succ"]:
                rew_raw = succ["rew"]
                assert isinstance(rew_raw, int)
                succ_id = succ["id"]
                prob_expr = succ["prob"]

                prob_val = _parse_expr_(expr=prob_expr, param_values=param_values)
                assert isinstance(prob_val, Fraction), f"Error: expected Fraction, got '{type(prob_val)}'"
                cur_sum_prob += prob_val

                if not parse_as_rational:
                    prob_val = float(prob_val)
                    assert isinstance(prob_val, float)
                    rew_val = float(rew_raw)
                else:
                    rew_val = Fraction(rew_raw)

                probabilities[state_id, action_id, succ_id] = prob_val
                rewards[state_id, action_id, succ_id] = rew_val

            assert cur_sum_prob == Fraction(1), "Error probabilities must sum to 1."

    if initial_state_id is None:
        raise ValueError("Error: no initial state.")

    rewards_sa = sas_to_sa_rewards(probabilities=probabilities, rewards=rewards)

    return MDP(probabilities=probabilities, rewards=rewards_sa, initial_state=initial_state_id)


def read_mdp_pickle(file: Path) -> MDP:
    """
        Read MDP from pickle.
    """
    with open(file, 'rb') as f_in:
        mdp = pickle.load(f_in)

    return mdp


def write_mdp_pickle(file: Path, mdp: MDP):
    """
        Store MDP as pickle.
    """
    with open(file, 'wb') as f_in:
        pickle.dump(obj=mdp, file=f_in)

