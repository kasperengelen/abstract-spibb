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
import json
from pathlib import Path

from abspibb.src.abstractions.abstraction import write_abstraction_to_file
from abspibb.src.benchmarks.benchmark_7state_example import get_7state_example_float, get_7state_abstraction
from abspibb.src.benchmarks.benchmark_common import write_mdp_pickle
from abspibb.src.benchmarks.benchmark_rps import get_rps_benchmark_float, get_rps_abstraction_old, \
    get_rps_abstraction_new
from abspibb.src.benchmarks.benchmark_waterfall import get_waterfall_float, get_waterfall_abstraction_column, \
    get_waterfall_abstraction_rows
from abspibb.src.experiments.exp_spec_gen import read_exp_spec_generator
from abspibb.src.spibb.Policy import save_policy_to_file, make_uniform_policy
from abspibb.src.spibb.exact_policy_iteration import policy_iter
from abspibb.src.spibb.policy_evaluation import get_initial_state_value


def main():
    """
        Utility to create benchmarks.
    """

    parser = argparse.ArgumentParser(
        prog='Utility to create benchmarks.',
        description='')

    parser.add_argument('--gen_spec', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True,
                        help="Directory where all the benchmark pickle files will be located.")

    args = parser.parse_args()

    gen_spec_file = Path(args.gen_spec)
    if not gen_spec_file.is_file():
        raise ValueError('Generator specification file does not exist.')

    output_dir = Path(args.output_dir)
    if not output_dir.is_dir():
        output_dir.mkdir(parents=True, exist_ok=True)

    generator_spec = read_exp_spec_generator(path=gen_spec_file)
    benchmark_name = generator_spec.benchmark_name
    discount = generator_spec.discount

    if benchmark_name == "rps_a":
        mdp = get_rps_benchmark_float(case="a")
        abstractions = {
            0: None,
            1: get_rps_abstraction_old(case="a"),
            2: get_rps_abstraction_new(case="a")
        }
    elif benchmark_name == "rps_b":
        mdp = get_rps_benchmark_float(case="b")
        abstractions = {
            0: None,
            1: get_rps_abstraction_old(case="b"),
            2: get_rps_abstraction_new(case="b")
        }
    elif benchmark_name == "rps_c":
        mdp = get_rps_benchmark_float(case="c")
        abstractions = {
            0: None,
            1: get_rps_abstraction_old(case="c"),
            2: get_rps_abstraction_new(case="c")
        }

    elif benchmark_name == "waterfall_small":
        mdp = get_waterfall_float(big=False)
        abstractions = {
            0: None,
            1: get_waterfall_abstraction_column(big=False),
            2: get_waterfall_abstraction_rows(big=False)
        }

    elif benchmark_name == "waterfall_big":
        mdp = get_waterfall_float(big=True)
        abstractions = {
            0: None,
            1: get_waterfall_abstraction_column(big=True),
            2: get_waterfall_abstraction_rows(big=True)
        }

    elif benchmark_name == "7state":
        mdp = get_7state_example_float(make_ergodic=False)
        abstractions = {
            0: None,
            1: get_7state_abstraction(make_ergodic=False),
        }
    elif benchmark_name == "7state_ergodic":
        mdp = get_7state_example_float(make_ergodic=True)
        abstractions = {
            0: None,
            1: get_7state_abstraction(make_ergodic=True),
        }
    else:
        raise ValueError(f"Benchmark name '{benchmark_name}' not recognized")

    print(f"Preparing benchmark '{benchmark_name}':")
    print(f"\tNum states: {mdp.get_num_states()}")
    print(f"\tNum actions: {mdp.get_num_actions()}")

    # get exact transitions
    probs_exact = mdp.get_probs()

    # get exact sa values
    sa_rewards = mdp.get_rewards()

    # get optimal policy
    exact_policy = policy_iter(
        probabilities=probs_exact,
        sa_rewards=sa_rewards,
        discount=discount
    )

    # get behavioural policy
    behaviour_policy = make_uniform_policy(mdp=mdp)

    # store optimal policy
    save_policy_to_file(file=output_dir / generator_spec.opt_policy_file, policy=exact_policy.policy)

    # store behavioural policy
    save_policy_to_file(file=output_dir / generator_spec.behaviour_policy_file, policy=behaviour_policy)

    # store mdp
    write_mdp_pickle(file=output_dir / generator_spec.mdp_file, mdp=mdp)

    # store abstraction
    for abstraction_type in generator_spec.abstraction_types:
        if abstraction_type == 0:
            continue
        abstraction = abstractions[abstraction_type]
        write_abstraction_to_file(file=output_dir / generator_spec.get_abstraction_file(
                                                        abstraction_type=abstraction_type),
                                                        abstraction=abstraction)

    # compute and store the baseline
    with open(output_dir / f"{generator_spec.benchmark_name}_baselines.json", "w") as out_file:
        data = {
            "benchmarkName": generator_spec.benchmark_name,
            "behaviour": get_initial_state_value(sa_rewards=sa_rewards, discount=discount,
                                                 probabilities=probs_exact, policy=behaviour_policy,
                                                 initial_state=mdp.get_initial_state()),
            "optimal": get_initial_state_value(sa_rewards=sa_rewards, discount=discount,
                                               probabilities=probs_exact, policy=exact_policy.policy,
                                               initial_state=mdp.get_initial_state()),
        }
        json.dump(fp=out_file, obj=data, indent=4)


if __name__ == '__main__':
    main()
