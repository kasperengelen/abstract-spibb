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
from fractions import Fraction

from abspibb.src.abstractions.abstraction import Abstraction
from abspibb.src.benchmarks.MDP import MDP
from abspibb.src.benchmarks.benchmark_common import read_explicit_format_mdp, get_benchmark_json_folder


def get_rps_benchmark_rational(case: str) -> MDP:
    path = get_benchmark_json_folder() / f"rps_case_{case}_full.json"
    params = {
        "pRockAfterRock": Fraction(3, 10),
        "pPaperAfterRock": Fraction(4, 10),  # biased
        "pScissorsAfterRock": Fraction(3, 10),

        "pRockAfterPaper": Fraction(3, 10),
        "pPaperAfterPaper": Fraction(3, 10),
        "pScissorsAfterPaper": Fraction(4, 10),  # biased

        "pRockAfterScissors": Fraction(4, 10),  # biased
        "pPaperAfterScissors": Fraction(3, 10),
        "pScissorsAfterScissors": Fraction(3, 10)
    }
    mdp = read_explicit_format_mdp(path, param_values=params, parse_as_rational=True)
    assert mdp.get_probs().dtype == Fraction

    return mdp


def get_rps_benchmark_float(case : str) -> MDP:
    path = get_benchmark_json_folder() / f"rps_case_{case}_full.json"
    params = {
        "pRockAfterRock": Fraction(3, 10),
        "pPaperAfterRock": Fraction(4, 10),  # biased
        "pScissorsAfterRock": Fraction(3, 10),

        "pRockAfterPaper": Fraction(3, 10),
        "pPaperAfterPaper": Fraction(3, 10),
        "pScissorsAfterPaper": Fraction(4, 10),  # biased

        "pRockAfterScissors": Fraction(4, 10),  # biased
        "pPaperAfterScissors": Fraction(3, 10),
        "pScissorsAfterScissors": Fraction(3, 10)
    }
    mdp = read_explicit_format_mdp(path, param_values=params, parse_as_rational=False)
    assert mdp.get_probs().dtype == float

    return mdp


def get_rps_abstraction_new(case: str) -> Abstraction:
    """
        Retrieve an abstraction for the RPS MDP.

        All states with the same (score, prev action) are grouped together. The leaf node states are left alone.
    """

    # group by previous action, and then group by score
    label_to_state: dict[str, dict[int, set[int]]] = {
        "most_recent_rock": dict(),
        "most_recent_paper": dict(),
        "most_recent_scissors": dict(),
    }

    # we keep separate track of the self-loop states
    self_loop_states: set[int] = set()

    # read the explicit format with annotations
    path = get_benchmark_json_folder() / f"rps_case_{case}_full.json"
    with open(path) as in_file:
        data = json.load(in_file)

    # group states by label
    for state in data:
        # we first processes the self-loop states. These are some sort of target states that loop back to
        #   themselves.
        is_selfloop_state = all_successor_states_are_selfloop(state=state)
        # sanity check: make sure that the "deadlock" state are also the self-loop states we are looking for
        if is_selfloop_state:
            assert "deadlock" in state["lab"]
        else:
            assert "deadlock" not in state["lab"]

        state_id = state["id"]

        if is_selfloop_state:
            # self-loop states are kept as-is and are not merged. All actions have reward zero, so this
            #   has no impact
            self_loop_states.add(state_id)
        else:
            labels = [label for label in state["lab"] if label.startswith("most_recent_")]
            assert len(labels) == 1
            most_recent = labels[0]
            score = state["score"]

            if score in label_to_state[most_recent]:
                label_to_state[most_recent][score].add(state_id)
            else:
                label_to_state[most_recent][score] = {state_id}

    abs_to_concrete = dict()
    for most_recent in label_to_state:
        for score in label_to_state[most_recent]:
            new_abs_id = len(abs_to_concrete)
            conc_states = label_to_state[most_recent][score]
            assert isinstance(conc_states, set)
            abs_to_concrete[new_abs_id] = conc_states

    for state_id in self_loop_states:
        new_abs_id = len(abs_to_concrete)
        abs_to_concrete[new_abs_id] = {state_id}

    return Abstraction(num_concrete_states=len(data), abs_to_concrete=abs_to_concrete)


def get_rps_abstraction_old(case: str) -> Abstraction:
    """
        Retrieve an abstraction for the RPS MDP.

        All states with the same previous action are grouped together. The leaf node states are left alone.
    """
    # we map states with the same previous action to each other.
    label_to_state: dict[str, set[int]] = {
        "most_recent_rock": set(),
        "most_recent_paper": set(),
        "most_recent_scissors": set(),
    }

    # we keep separate track of the self-loop states
    self_loop_states: set[int] = set()

    # read the explicit format with annotations
    path = get_benchmark_json_folder() / f"rps_case_{case}_full.json"
    with open(path) as in_file:
        data = json.load(in_file)

    # group states by label
    for state in data:
        # we first processes the self-loop states. These are some sort of target states that loop back to
        #   themselves.
        is_selfloop_state = all_successor_states_are_selfloop(state=state)
        # sanity check: make sure that the "deadlock" state are also the self-loop states we are looking for
        if is_selfloop_state:
            assert "deadlock" in state["lab"]
        else:
            assert "deadlock" not in state["lab"]

        state_id = state["id"]

        if is_selfloop_state:
            # self-loop states are kept as-is and are not merged. All actions have reward zero, so this
            #   has no impact
            self_loop_states.add(state_id)
        else:
            labels = [label for label in state["lab"] if label.startswith("most_recent_")]
            assert len(labels) == 1
            most_recent = labels[0]
            score = state["score"]
            label_to_state[most_recent].add(state_id)

    abs_to_concrete = {
        0: label_to_state["most_recent_rock"],
        1: label_to_state["most_recent_paper"],
        2: label_to_state["most_recent_scissors"]
    }

    for state_id in self_loop_states:
        new_abs_id = len(abs_to_concrete)
        abs_to_concrete[new_abs_id] = {state_id}

    return Abstraction(num_concrete_states=len(data), abs_to_concrete=abs_to_concrete)



def all_successor_states_are_selfloop(state: dict):
    """
        Check if all successor states of the state are self-loops.
    """
    choice_meanings = set()
    for choice in state["c"]:
        choice_meanings.add(choice["meaning"])

    return choice_meanings == {"selfLoop"}
