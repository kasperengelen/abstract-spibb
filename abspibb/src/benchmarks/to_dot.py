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

from pathlib import Path
from typing import Literal

import graphviz
import numpy as np


def transitions_to_dot(probabilities: np.ndarray[tuple[Literal["3"]], np.dtype[float]],
                       sa_rewards: np.ndarray[tuple[Literal["2"]], np.dtype[float]]):
    """
        MDP to dot.
    """

    assert len(probabilities.shape) == 3, "Error: transitions must be (S,A,S)."
    assert len(sa_rewards.shape) == 2, "Error: sa rewards must be (S,A)."

    assert probabilities.shape[0] == probabilities.shape[2], "Error: transitions must be (S,A,S)."

    assert sa_rewards.shape[0] == probabilities.shape[0], "Error: sa_rewards must be (S,A)."
    assert sa_rewards.shape[1] == probabilities.shape[1], "Error: sa_rewards must be (S,A)."

    num_states = probabilities.shape[0]
    num_actions = probabilities.shape[1]

    dot_graph = graphviz.Digraph(comment='MDPGraph', name="MDPGraph")
    for state in range(num_states):
        s_label = f"s{state}"

        dot_graph.node(name=f"s{state}", label=s_label)
        for action in range(num_actions):
            sa_label = f"a{action}"
            rew = sa_rewards[state, action]

            dot_graph.node(name=f"s{state}_a{action}", label=sa_label, shape="rect")
            dot_graph.edge(tail_name=f"s{state}", head_name=f"s{state}_a{action}")

            for successor in range(num_states):
                prob = probabilities[state, action, successor]

                if np.isclose(prob, 0):
                    continue

                dot_graph.edge(tail_name=f"s{state}_a{action}", head_name=f"s{successor}",
                               label=f"p={prob}, r={rew}")

    return dot_graph


def transitions_to_dot_file(probabilities: np.ndarray[tuple[Literal["3"]], np.dtype[float]],
                            sa_rewards: np.ndarray[tuple[Literal["2"]], np.dtype[float]],
                            file: Path):
    """
        MDP to dot.
        Write dot to file.
    """
    dot = transitions_to_dot(probabilities=probabilities, sa_rewards=sa_rewards)
    with open(file, "w") as f:
        f.write(dot.source)
