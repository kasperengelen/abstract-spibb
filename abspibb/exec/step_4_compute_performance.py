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

import argparse
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from abspibb.src.benchmarks.benchmark_common import read_mdp_pickle
from abspibb.src.experiments.exp_spec_list import read_experiment_spec_list
from abspibb.src.spibb.Policy import Policy, read_policy_list_from_file
from abspibb.src.spibb.policy_evaluation import get_state_values_stoch_policy


def _get_initial_state_value_(probabilities: np.ndarray[tuple[Literal["3"]], np.dtype[float]],
                              sa_rewards: np.ndarray[tuple[Literal["2"]], np.dtype[float]], discount: float,
                              policy: Policy, initial_state: int) -> float:
    """
        Evaluates the specified stochastic policy, and returns the value of the initial state.
    """
    # evaluate the policy
    state_values = get_state_values_stoch_policy(sa_rewards=sa_rewards, discount=discount,
                                                 probabilities=probabilities, policy=policy)

    # get value of the initial state and place it in the dict
    return state_values[initial_state]


def main():
    """
        Utility that evaluates the improved policies of a list of experiments.
    """
    parser = argparse.ArgumentParser(
        prog='Utility that evaluates the improved policies of a list of experiments.',
        description='')

    parser.add_argument('--exp_specs', type=str, required=True,
                        help="The JSON file with the experiment specifications.")
    parser.add_argument('--benchmark_dir', type=str, required=True,
                        help="Directory where all the benchmark pickle files are stored.")
    parser.add_argument('--improved_dir', type=str, required=True,
                        help="Directory where all the improved policy pickle files are stored.")
    parser.add_argument('--results_dir', type=str, required=True)

    args = parser.parse_args()

    spec_list_file = Path(args.exp_specs)
    if not spec_list_file.is_file():
        raise ValueError('Specified file with experiment specifications does not exist.')

    benchmark_dir = Path(args.benchmark_dir)
    if not benchmark_dir.is_dir():
        raise ValueError(f"Benchmark directory '{benchmark_dir}' does not exist.")

    improved_dir = Path(args.improved_dir)
    if not improved_dir.is_dir():
        raise ValueError(f"Improved policy directory '{improved_dir}' does not exist.")

    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        results_dir.mkdir(parents=True, exist_ok=True)

    exp_list = read_experiment_spec_list(path=spec_list_file)

    # read mdp, policies
    mdp = read_mdp_pickle(file=benchmark_dir / exp_list.mdp_file)

    # instantiate exact MDP
    transition_matrix_exact = mdp.get_probs()
    sa_rewards_exact = mdp.get_rewards()

    # read improved policies
    policies = read_policy_list_from_file(file=improved_dir / exp_list.improved_policy_list_file)

    # we will create a pandas dataframe from a list of dicts.
    experiment_dicts: list[dict] = []
    batch_nr = exp_list.batch_nr
    print(f"[batch {batch_nr+1}/{exp_list.num_batches}] Begin evaluating improved policies for {len(exp_list.experiments)} experiments")
    for i, experiment in enumerate(exp_list.experiments):
        improved_policy = policies[i]

        # evaluate the policy
        state_values = get_state_values_stoch_policy(sa_rewards=sa_rewards_exact, discount=exp_list.discount,
                                                     probabilities=transition_matrix_exact, policy=improved_policy)

        # get value of the initial state and place it in the dict
        s0_value = state_values[mdp.get_initial_state()]
        assert isinstance(s0_value, float)

        experiment_dicts.append({
            "benchmarkName": experiment.benchmark_name,
            "nWedge": experiment.n_wedge,
            "abstractionType": experiment.abstraction_type,
            "trajCount": experiment.num_traj_exp,
            "seed": experiment.seed,
            "improvedValue": s0_value
        })

    # fix column order
    columns = ["benchmarkName", "nWedge", "abstractionType", "trajCount", "seed", "improvedValue"]

    # store all experiments in a pandas dataframe
    df = pd.DataFrame(experiment_dicts, columns=columns)

    # store dataframe
    df.to_csv(results_dir / f"{exp_list.benchmark_name}_batch{exp_list.batch_nr}_performance.csv", index=False)


if __name__ == '__main__':
    main()
