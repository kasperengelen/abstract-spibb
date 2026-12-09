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
from math import ceil
from multiprocessing import Pool
from pathlib import Path
from typing import Optional

from abspibb.src.abstractions.abstraction import Abstraction, read_abstraction_from_file
from abspibb.src.benchmarks.MDP import MDP
from abspibb.src.benchmarks.benchmark_common import read_mdp_pickle
from abspibb.src.experiments.exp_spec_list import read_experiment_spec_list
from abspibb.src.experiments.experiment_spec import ExperimentSpec
from abspibb.src.spibb.Policy import read_policy_from_file, save_policy_list_to_file, Policy
from abspibb.src.spibb.constrained_policy_iteration import constrained_policy_iter, EnumPolicyUpdateMethod
from abspibb.src.spibb.dataset import read_dataset
from abspibb.src.spibb.mle_instantiation import sas_to_sa_rewards
from abspibb.src.spibb.transition_counter import TransitionCounter


def main():
    """
        Utility to run a list of SPIBB experiments.
    """

    parser = argparse.ArgumentParser(
        prog='Utility to run experiments.',
        description='')

    parser.add_argument('--exp_specs', type=str, required=True,
                        help="The JSON file with the experiment specifications.")
    parser.add_argument('--num_threads', type=int, default=1,
                        help="Number of threads to use.")
    parser.add_argument('--benchmark_dir', type=str, required=True,
                        help="Directory where all the benchmark pickle files are stored.")
    parser.add_argument('--dataset_dir', type=str, required=True,
                        help="Directory where all the dataset pickle files are stored.")
    parser.add_argument('--improved_dir', type=str, required=True,
                        help="Directory where the pickled improved policies are stored.")

    args = parser.parse_args()

    spec_list_file = Path(args.exp_specs)
    if not spec_list_file.is_file():
        raise ValueError('Specified file with experiment specifications does not exist.')

    benchmark_dir = Path(args.benchmark_dir)
    if not benchmark_dir.is_dir():
        raise ValueError(f"Benchmark directory '{benchmark_dir}' does not exist.")

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_dir():
        raise ValueError(f"Dataset directory '{dataset_dir}' does not exist.")

    improved_dir = Path(args.improved_dir)
    if not improved_dir.is_dir():
        improved_dir.mkdir(parents=True, exist_ok=True)

    exp_list = read_experiment_spec_list(path=spec_list_file)

    # read benchmark
    mdp = read_mdp_pickle(file=benchmark_dir / exp_list.mdp_file)
    behaviour_policy = read_policy_from_file(file=benchmark_dir / exp_list.behaviour_policy_file)

    # compute thread stuff
    num_threads = args.num_threads
    assert num_threads >= 1
    num_work_packages = num_threads * 2

    # some explanation:
    #   this utility considers a single batch. This batch is then split into multiple "work packages"
    #   that are then each individually processed by some thread. In order to be efficient we want, for example,
    #   that all experiments with the same seed belong to the same work package.

    # group experiments per thread
    if num_threads == 1:
        num_work_packages = 1
        work_packages = [exp_list.experiments]
    else:
        seed_to_experiments: dict[int, list[ExperimentSpec]] = dict()

        # group by seed
        for experiment in exp_list.experiments:
            # this preserves the order of experiments within that seed. Withing this batch all experiments
            #   were already ordered by seed.
            if experiment.seed not in seed_to_experiments:
                seed_to_experiments[experiment.seed] = []
            seed_to_experiments[experiment.seed].append(experiment)

        # compute sizes of the work packages
        num_seeds = len(seed_to_experiments.keys())
        num_seeds_per_work_package = ceil(num_seeds / num_work_packages)

        # turn into a list of experiments for each seed
        seed_packages: list[list[ExperimentSpec]] = []  # contains a list of experiments, for each seed
        for seed in seed_to_experiments:
            seed_packages.append(seed_to_experiments[seed])

        # merge different seed packages into work packages.
        #   For this we first computed the number of seed per work-package, and then we sequentially go
        #   over all seeds until the work-package is filled up.
        work_packages = []
        for wp_nr in range(num_work_packages):
            begin = wp_nr * num_seeds_per_work_package
            end = begin + num_seeds_per_work_package
            work_package = []
            for seed_package in seed_packages[begin:end]:
                work_package.extend(seed_package)
            work_packages.append(work_package)

    # Sanity check: number of created work packages is OK
    assert len(work_packages) == num_work_packages

    # Remove all empty work packages
    work_packages = list(filter(lambda l: len(l) > 0, work_packages))

    # Sanity check: all experiments should be present in the work packages
    assert sum(len(work_package) for work_package in work_packages) == len(exp_list.experiments)
    assert set(experiment.exp_nr for work_package in work_packages
               for experiment in work_package) == set(experiment.exp_nr for experiment in exp_list.experiments)

    # pass the work packages on to the multiprocessing code
    improved_list = process_work_package_multiprocessing(work_packages=work_packages, dataset_dir=dataset_dir,
                                                         benchmark_dir=benchmark_dir,
                                                         behaviour_policy=behaviour_policy, mdp=mdp,
                                                         num_batches=exp_list.num_batches, num_threads=num_threads)

    # improved_list = process_work_package_sequential(work_packages=work_packages, dataset_dir=dataset_dir,
    #                                                      benchmark_dir=benchmark_dir,
    #                                                      behaviour_policy=behaviour_policy, mdp=mdp,
    #                                                      num_batches=exp_list.num_batches, num_threads=num_threads)

    save_policy_list_to_file(file=improved_dir / exp_list.improved_policy_list_file, policy_list=improved_list)


def process_work_package_multiprocessing(work_packages: list[list[ExperimentSpec]],
                                         dataset_dir: Path, benchmark_dir: Path,
                                         behaviour_policy: Policy, mdp: MDP,
                                         num_batches: int, num_threads: int
                                         ) -> list[Policy]:
    """
        Process the work packages in parallel. A number of processes will be created based on the "num_threads"
        argument.
    """
    # process all work packages
    improved_list = []
    with Pool(processes=num_threads) as pool:
        data_list = []
        for i, work_package in enumerate(work_packages):
            data = dict(num_work_packages=len(work_packages), work_package_nr=i,
                        work_package=work_package, dataset_dir=dataset_dir, benchmark_dir=benchmark_dir,
                        behaviour_policy=behaviour_policy, num_batches=num_batches,
                        mdp=mdp)
            data_list.append(data)

        improved_lists = pool.map(_mapper_, data_list)

        for improved_list_i in improved_lists:
            improved_list.extend(improved_list_i)

    return improved_list


def process_work_package_sequential(work_packages: list[list[ExperimentSpec]],
                                         dataset_dir: Path, benchmark_dir: Path,
                                         behaviour_policy: Policy, mdp: MDP,
                                         num_batches: int, num_threads: int
                                         ) -> list[Policy]:
    """
        Process the work packages sequentially. A number of processes will be created based on the "num_threads"
        argument.
    """
    # process all work packages
    improved_list = []

    for i, work_package in enumerate(work_packages):
        improved_list_i = process_work_package(num_work_packages=len(work_packages), work_package_nr=i,
                        work_package=work_package, dataset_dir=dataset_dir, benchmark_dir=benchmark_dir,
                        behaviour_policy=behaviour_policy, num_batches=num_batches,
                        mdp=mdp)
        improved_list.extend(improved_list_i)

    return improved_list



def _mapper_(data: dict):
    """
        Calls "process_work_package" using the arguments contain in the "data" dict.
    """
    return process_work_package(**data)


def process_work_package(work_package: list[ExperimentSpec], work_package_nr: int, num_work_packages: int,
                         dataset_dir: Path, benchmark_dir: Path,
                         behaviour_policy: Policy, num_batches: int, mdp: MDP
                         ) -> list[Policy]:
    """
        Process a work package.

        Important concept: experiments with the same seed are always stored within one work package. This makes
        it so that each dataset is read exactly once.

        WARNING: the all the "do_abstract" experiments should be consecutive! Otherwise abstract and concrete
        transitions get mixed up!

        A work package may contain multiple seeds, and it also might contain both "abstract" and "concrete"
        experiments.

        All experiments should first be grouped by seed, and then be grouped by "do_abstract".
    """

    cur_dataset = None
    cur_dataset_file: Optional[Path] = None
    cur_abstraction = None
    cur_abstraction_type: int = None
    transition_counts = None
    cur_transition_count = 0
    improved_list = []
    for exp_nr, experiment in enumerate(work_package):

        batch_nr = experiment.batch_nr

        batch_progress = f"{batch_nr+1}/{num_batches}"
        work_package_progress = f"{work_package_nr+1}/{num_work_packages}"
        exp_progress = f"{exp_nr+1}/{len(work_package)}"
        print(f"[batch {batch_progress}] [wp {work_package_progress}]: exp {exp_progress}")

        # check if we are changing the abstraction
        changed_abstraction = False
        if cur_abstraction_type != experiment.abstraction_type:
            # if the current value of "do_abstraction" does not correspond to this experiment
            #   then the abstraction has changed.
            changed_abstraction = True

            # retrieve new values
            cur_abstraction_type = experiment.abstraction_type

            # we update the abstraction that is currently used
            if cur_abstraction_type != 0:
                # if we are doing an abstraction, load that abstraction from file
                cur_abstraction = read_abstraction_from_file(file=benchmark_dir / experiment.abstraction_file)
            else:
                # else, discard whatever abstraction was being used
                cur_abstraction = None

        # load a dataset if needed
        renew_dataset = cur_dataset is None or cur_dataset_file != experiment.dataset_file
        if renew_dataset:
            cur_dataset_file = experiment.dataset_file
            cur_dataset = read_dataset(file=dataset_dir / experiment.dataset_file)

        if renew_dataset or changed_abstraction:
            # any time we change dataset or abstraction, we reset the transition counts.

            # determine the number of states
            if experiment.abstraction_type:
                num_states = cur_abstraction.get_num_abstract_states()
            else:
                num_states = mdp.get_num_states()
            transition_counts = TransitionCounter(num_states=num_states, num_actions=mdp.get_num_actions(),
                                                  do_abstraction=experiment.abstraction_type != 0)
            cur_transition_count = 0

        # read extra transitions from the dataset, if needed
        required_num_transitions = experiment.trajectory_length * experiment.num_traj_exp
        if required_num_transitions > cur_transition_count:
            transition_counts.update(
                transitions=cur_dataset.state_transitions[cur_transition_count:required_num_transitions],
                rewards=cur_dataset.rewards[cur_transition_count:required_num_transitions],
                abstraction=cur_abstraction
            )

            cur_transition_count = required_num_transitions

        # compute the improved policy
        improved_policy = do_spibb(experiment=experiment,
                                   transition_count=transition_counts,
                                   behavioural_policy=behaviour_policy,
                                   abstraction=cur_abstraction)

        improved_list.append(improved_policy)
    return improved_list


def do_spibb(experiment: ExperimentSpec, transition_count: TransitionCounter, behavioural_policy: Policy,
             abstraction: Optional[Abstraction]) -> Policy:
    """
        Perform a single SPIBB experiment. This means that one single improved policy is computed, based on
        all the SPIBB hyperparameters.
    """
    if abstraction is not None:
        # convert policy to the abstract state space
        behavioural_policy = abstraction.convert_concrete_policy_to_abs(concrete_policy=behavioural_policy)

    mle_probs = transition_count.get_probs()
    approx_rewards = transition_count.get_rewards_sas()

    approx_rewards_sa = sas_to_sa_rewards(probabilities=mle_probs, rewards=approx_rewards)
    assert behavioural_policy.get_states() == set(range(mle_probs.shape[0])), \
        ("Error: the behavioural policy and MLE-probabilities are defined for different sets of states. The"
         f" policy is defined on '{len(behavioural_policy.get_states())}' states, the MLE probs have "
         f"'{mle_probs.shape[0]}' states.")

    uncertainty = transition_count.get_uncertainty(min_count=experiment.n_wedge)

    spibb_result = constrained_policy_iter(probabilities=mle_probs, sa_rewards=approx_rewards_sa,
                                           discount=experiment.discount, behaviour_policy=behavioural_policy,
                                           uncertainty_set=uncertainty,
                                           update_method=EnumPolicyUpdateMethod.LAROCHE)
    improved_policy = spibb_result.policy

    if abstraction is not None:
        # convert back to the concrete state space
        improved_policy = abstraction.convert_abs_policy_to_concrete(abs_policy=improved_policy)

    return improved_policy


if __name__ == '__main__':
    main()
