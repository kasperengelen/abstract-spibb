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
import pickle
from math import ceil
from multiprocessing import Pool
from pathlib import Path
from typing import Optional, Union
import json

import numpy as np
import scipy as sp
from gymnasium import Env
from stable_baselines3 import PPO

from abspibb.src.epidem_env.abs import abs_env, set_seed_numba, UniRand, SparsePol
from abspibb.src.epidem_env.dataset.epidem_dataset_gen_traj import sample_trajectory
from abspibb.src.epidem_env.epidem_constants import EPIDEM_CONSTANTS
from abspibb.src.epidem_env.dataset.epidem_dataset import read_epidem_dataset, EpidemDataset


def main():
    parser = argparse.ArgumentParser(
        prog="Utility to compute trajectories for the improved policies of the epidemiology benchmark.",
        description="")

    # the user indicates where the datasets are stored and which dataset we want
    # dataset_seed{seed}_rewards.numpy
    # dataset_seed{seed}_reached.numpy
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Directory to find datasets. Datasets are needed to re-construct which states were"
                             " reached during the MLE-MDP construction.")

    # the number of SPIBB iterations and nwedge value is encoded in the filename of the policy and is thus necessary
    #   to retrieve the policy file. The SPIBB dataset size, trajectory length, and dataset seed are also encoded
    #   in this filename.
    #   "improved_size{dataset_size}_traj{traj_length}_seed{dataset_seed}_nwedge{nwedge}_maxiter{num_iter}.npz"
    parser.add_argument("--improved_dir", type=str, required=True,
                        help="Directory to find improved policies.")
    parser.add_argument("--dataset_size", type=int, required=True,
                        help="Number of transitions in the behaviour dataset. This is used to retrieve "
                             "the correct policy file from the directory of improved policies.")
    parser.add_argument("--seed_batch_nr", type=int, required=True,
                        help="The number of the batch, domain = {0, 1, ...}. This is used to select the datasets (identifier by their seeds) for which we evaluate the improved policies. "
                             "The seed used to evaluate the policy is the dataset seed + 5000. "
                             "The dataset seeds will be {batch_nr * seeds_per_batch + 1, ..., batch_nr * seeds_per_batch + seeds_per_batch}")
    parser.add_argument("--num_seeds", type=int, required=True,
                        help="Number of dataset seeds to evaluate in this batch.")
    parser.add_argument("--num_traj_per_seed", type=int, required=True,
                        help="The number of trajectories evaluated per dataset seed.")
    parser.add_argument("--nwedge", type=int, required=True,
                        help=("The nwedge that was used for the experiments. This is used to retrieve "
                             "the correct policy file from the directory of improved policies."))
    parser.add_argument("--num_iter", type=int, required=True,
                        help="Number of steps that the policy iteration performed. This is used to retrieve "
                             "the correct policy file from the directory of improved policies.")

    # multithreading
    parser.add_argument("--num_threads", type=int, required=True,
                        help="Number of threads to use during evaluation.")


    parser.add_argument("--behaviour_policy_path", type=str, required=False, default=None,
                        help="Path to the behaviour policy. If not specified, then a random policy is used.")

    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to store the resulting trajectories.")


    parser.add_argument("--big_action_space", type=int, required=True,
                        help="If true, then the 27 actions are used, 8 actions otherwise. 1=True, 0=False")


    args = parser.parse_args()

    if args.big_action_space == 1:
        big_action_space = True
    elif args.big_action_space == 0:
        big_action_space = False
    else:
        raise ValueError(f"Invalid big_action_space: {args.big_action_space}")

    # args
    dataset_dir = Path(args.dataset_dir)
    improved_dir = Path(args.improved_dir)
    output_dir = Path(args.output_dir)

    if args.behaviour_policy_path is None:
        print("Behaviour policy path not specified, using random policy.")
        behaviour_policy_path = None
    else:
        behaviour_policy_path = Path(args.behaviour_policy_path)

    dataset_size = args.dataset_size
    num_iter = args.num_iter
    nwedge = args.nwedge
    num_threads = args.num_threads
    num_traj_per_seed = args.num_traj_per_seed

    num_seeds = args.num_seeds
    seed_batch_nr = args.seed_batch_nr
    seed_min = seed_batch_nr * num_seeds + 1
    seed_max = seed_batch_nr * num_seeds + num_seeds
    batch_seeds = list(range(seed_min, seed_max+1))
    print(f"Batch seeds: '{batch_seeds}'")

    if behaviour_policy_path and not behaviour_policy_path.is_file():
        print(f"Error: behavior policy file '{behaviour_policy_path}' does not exist.")
        print(f"Either specify an existing behavior policy file or use random behaviour policy.")
        exit(1)

    if not output_dir.is_dir():
        print(f"Error, output directory '{output_dir}' does not exist.")
        exit(1)

    if not improved_dir.is_dir():
        print(f"Error, improved policy directory '{improved_dir}' does not exist.")
        exit(1)

    if not dataset_dir.is_dir():
        print(f"Error, dataset directory '{dataset_dir}' does not exist.")
        exit(1)

    # we will have twice as many work packages as threads, to ensure that
    #   "faster" threads can do more work instead of idling.
    num_work_packages = 2 * num_threads
    num_seeds_per_wp = ceil(len(batch_seeds) / num_work_packages)

    work_packages = _create_work_packages_(num_work_packages=num_work_packages, num_seeds_per_wp=num_seeds_per_wp,
                                           batch_seeds=batch_seeds, behaviour_policy_path=behaviour_policy_path,
                                           improved_dir=improved_dir, dataset_dir=dataset_dir,
                                           dataset_size=dataset_size,
                                           num_traj_eval=num_traj_per_seed, num_iter=num_iter, nwedge=nwedge,
                                           output_dir=output_dir, big_action_space=big_action_space)

    print("Processing work packages.")

    with Pool(processes=num_threads) as pool:
        pool.map(_mapper_, work_packages)


def _create_work_packages_(num_work_packages: int, num_seeds_per_wp: int, batch_seeds: list[int],
                           behaviour_policy_path: Optional[Path], improved_dir: Path, dataset_dir: Path,
                           dataset_size: int, num_iter: int, output_dir: Path, nwedge: int, num_traj_eval: int,
                           big_action_space: bool):
    """
        Go over the different work packages, and create dicts that contain all the work package arguments
        for each set of seeds. These arguments can then be passed to "process_work_package()".
    """
    # prepare the arguments for each work package
    work_package_dicts: list[dict] = []
    for wp_nr in range(num_work_packages):
        begin = wp_nr * num_seeds_per_wp
        end = min(begin + num_seeds_per_wp, len(batch_seeds))
        work_package_seeds = batch_seeds[begin:end]

        # do not add any empty work packages.
        if len(work_package_seeds) == 0:
            continue

        # append threads
        work_package_dicts.append(dict(
            num_wp=num_work_packages,
            wp_nr=wp_nr,
            wp_dataset_seeds=work_package_seeds,
            behaviour_policy_path=behaviour_policy_path,
            improved_policy_dir=improved_dir,
            dataset_dir=dataset_dir,
            dataset_size=dataset_size,
            num_iter=num_iter,
            output_dir=output_dir,
            nwedge=nwedge,
            num_traj_eval=num_traj_eval,
            big_action_space=big_action_space
        ))

    assert sum(len(work_package["wp_dataset_seeds"]) for work_package in work_package_dicts) == len(batch_seeds), \
        "Error: some seeds are missing."

    return work_package_dicts


def _mapper_(data: dict):
    """
        Calls "process_work_package" using the arguments contain in the "data" dict.
    """
    return process_work_package(**data)


def _retrieve_policy_(improved_pol_path: Optional[Path], ppo_policy_path: Optional[Path],
                      dataset: Optional[EpidemDataset], env: Env) -> Union[UniRand, PPO, SparsePol]:
    """
        Retrieve the policy that needs to be evaluated.

        If 'improved_pol_path' is None, a uniform random policy is used as the behaviour policy.
        Otherwise, a PPO policy is loaded.

        If 'improved_pol_path' is not None, then the improved policy is used in certain states, and the behaviour
        policy only in the uncertain states.
    """
    if ppo_policy_path is not None:
        pol: PPO = PPO.load(ppo_policy_path)
        print("Loaded PPO behaviour policy")
    else:
        pol: UniRand = UniRand(env)
        print("Loaded random behaviour policy")

    if improved_pol_path is not None:
        improved_pol = sp.sparse.load_npz(improved_pol_path)
        pol: SparsePol = SparsePol(old_pol=pol, sparse_pol=improved_pol, reached_states=dataset.reached_states)
        print("Loaded improved policy")

    return pol


def find_file(suffix: str, dir: Path) -> Path:
    file_path = next(dir.rglob("*" + suffix), None)

    if file_path is None:
        raise FileNotFoundError(f"suffix '{suffix}' not found in dir '{dir.absolute()}'")

    return file_path


def process_work_package(num_wp: int, wp_nr: int, wp_dataset_seeds: list[int], dataset_dir: Path, nwedge: int,
                         output_dir: Path, improved_policy_dir: Path, dataset_size: int, num_iter: int,
                         behaviour_policy_path: Optional[Path], num_traj_eval: int, big_action_space: bool):
    """
        Evaluate the policy of the specified (seed, nwedge) combination. This will simulate 'num_traj_eval' trajectories
        and save them in the directory "output_dir" under the name
            "improvedResult_size{dataset_size}_seed{dataset_seed}_nwedge{nwedge}_maxiter{num_iter}.pickle"
        the improved policy is expected to be called
            "improved_size{dataset_size}_seed{dataset_seed}_nwedge{nwedge}_maxiter{num_iter}.npz"

        If the behavioural policy path is None, then a uniform random policy is used.

    """
    print(f"[{wp_nr}/{num_wp}] Begin. {len(wp_dataset_seeds)} dataset seeds in WP.")

    for dataset_seed in wp_dataset_seeds:
        dataset_path = dataset_dir / f"dataset_seed{dataset_seed}"
        dataset = read_epidem_dataset(file=dataset_path)

        # load the sparce policy matrix
        # improved_policy_path = improved_policy_dir / (f"improved_size{dataset_size}_"
        #                                               f"seed{dataset_seed}_nwedge{nwedge}_maxiter{num_iter}.npz")

        # very ugly fix
        improved_policy_path = find_file(
            f"seed{dataset_seed}_nwedge{nwedge}_maxiter{num_iter}.npz",
            dir=improved_policy_dir
        )

        # set seed, load environment, and load the improved bootstrapped policy
        eval_seed = dataset_seed + 5000  # choose a different seed than the one we generated the dataset with
        np.random.seed(eval_seed)
        set_seed_numba(eval_seed)

        env: Env = abs_env(small_action_space=not big_action_space)
        pol = _retrieve_policy_(improved_policy_path, behaviour_policy_path, dataset, env)
        pol.set_random_seed(seed=eval_seed)

        print(f"[{wp_nr}/{num_wp}]\tnwedge={nwedge}")
        print(f"[{wp_nr}/{num_wp}]\tImproved policy = {improved_policy_path}")
        print(f"[{wp_nr}/{num_wp}]\tDataset seed = {dataset_seed}")
        print(f"[{wp_nr}/{num_wp}]\tBehaviour policy eval seed = {eval_seed}")

        # simulation
        states = []
        print(f"[{wp_nr}/{num_wp}]\t Total evals = {num_traj_eval}")

        # this tracks for each week how many bootstraps took place during that week.
        bootstraps_per_week = [0 for _ in range(EPIDEM_CONSTANTS.num_weeks)]

        for i in range(num_traj_eval):
            if i % 50 == 0:
                print(f"[{wp_nr}/{num_wp}]\t Evals done = {i}")
            pol.reset_stats()
            ss, _ = sample_trajectory(env, pol, traj_length=EPIDEM_CONSTANTS.num_weeks, seed=eval_seed)
            states.append(ss)

            bootstrapped_prediction_ids = pol.get_booststrapped_steps()
            for bootstrapped_prediction_id in bootstrapped_prediction_ids:
                # NOTE: this IDs are all unique, no duplicates in this list.
                bootstraps_per_week[bootstrapped_prediction_id] += 1

        print("Bootstrapping:")
        bootstraps_stats_out = dict()
        for week_id in range(EPIDEM_CONSTANTS.num_weeks):
            print(f"\tWeek {week_id}: {(bootstraps_per_week[week_id]/num_traj_eval)*100:.2f}%")
            bootstraps_stats_out[week_id] = bootstraps_per_week[week_id]/num_traj_eval

        stats_output_path = output_dir / (f"bootstrapStats_size{dataset_size}_seed{dataset_seed}_nwedge{nwedge}_"
                                    f"maxiter{num_iter}_bigAction{big_action_space}.json")
        with open(stats_output_path, "w") as f:
            json.dump(bootstraps_stats_out, f, indent=4)

        # store trajectories as pickle (to maintain compatibility with existing workflow)
        traj_output_path = output_dir / (f"improvedTraj_size{dataset_size}_seed{dataset_seed}_nwedge{nwedge}_"
                                    f"maxiter{num_iter}_bigAction{big_action_space}.pickle")
        with open(traj_output_path, 'wb') as out_file:
            pickle.dump(states, out_file, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[{wp_nr}/{num_wp}]\tsaved trajectory '{traj_output_path}'")
        break  # TPDP remove

    print(f"[{wp_nr}/{num_wp}] Finished.")



if __name__ == '__main__':
    main()
