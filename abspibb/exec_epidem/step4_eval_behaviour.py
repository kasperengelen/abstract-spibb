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

import numpy as np
import scipy as sp
from gymnasium import Env
from stable_baselines3 import PPO

from abspibb.src.epidem_env.abs import abs_env, set_seed_numba, UniRand, SparsePol
from abspibb.src.epidem_env.dataset.epidem_dataset_gen_traj import sample_trajectory
from abspibb.src.epidem_env.epidem_constants import EPIDEM_CONSTANTS
from abspibb.src.epidem_env.dataset.epidem_dataset import EpidemDataset


def main():
    parser = argparse.ArgumentParser(
        prog="Utility to compute trajectories for the baselines of the epidemiology benchmark.",
        description="")

    parser.add_argument("--behaviour_policy_path", type=str, required=False, default=None,
                        help="Path to the behaviour policy. If not specified, then a random policy is used.")


    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to store the resulting trajectories.")

    # an evaluation is performed for each seed
    parser.add_argument("--seed_batch_nr", type=int, required=True,
                        help="The number of the batch, domain = {0, 1, ...}. These are the seeds used to sample the policy."
                             "The seeds will be {batch_nr * seeds_per_batch + 1, ..., batch_nr * seeds_per_batch + seeds_per_batch}")
    parser.add_argument("--num_seeds", type=int, required=True,
                        help="Number of seeds to evaluate in this batch.")
    parser.add_argument("--num_traj_per_seed", type=int, required=True,
                        help="The number of trajectories evaluated per seed.")

    parser.add_argument("--num_threads", type=int, required=True,
                        help="Number of threads to use during evaluation.")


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
    output_dir = Path(args.output_dir)

    if args.behaviour_policy_path is None:
        behaviour_policy_path = None
    else:
        behaviour_policy_path = Path(args.behaviour_policy_path)

    num_threads = args.num_threads
    num_traj_eval = args.num_traj_per_seed

    num_seeds = args.num_seeds
    seed_batch_nr = args.seed_batch_nr
    seed_min = seed_batch_nr * num_seeds + 1
    seed_max = seed_batch_nr * num_seeds + num_seeds
    batch_seeds = list(range(seed_min, seed_max+1))
    print(f"Batch seeds: '{batch_seeds}'")

    if not output_dir.is_dir():
        print(f"Error, output directory '{output_dir}' does not exist.")
        exit(1)

    if behaviour_policy_path and not behaviour_policy_path.is_file():
        print(f"Error: behavior policy file '{behaviour_policy_path}' does not exist.")
        print(f"Either specify an existing behavior policy file or use random behaviour policy.")
        exit(1)

    # we will have twice as many work packages as threads, to ensure that
    #   "faster" threads can do more work instead of idling.
    num_work_packages = 2 * num_threads
    num_seeds_per_wp = ceil(len(batch_seeds) / num_work_packages)

    work_packages = _create_work_packages_(num_work_packages=num_work_packages, num_seeds_per_wp=num_seeds_per_wp,
                                           batch_seeds=batch_seeds, behaviour_policy_path=behaviour_policy_path,
                                           output_dir=output_dir, num_traj_eval=num_traj_eval,
                                           big_action_space=big_action_space)

    print("Processing work packages.")

    with Pool(processes=num_threads) as pool:
        pool.map(_mapper_, work_packages)

    # for work_package in work_packages:
    #     process_work_package(**work_package)


def _create_work_packages_(num_work_packages: int, num_seeds_per_wp: int, batch_seeds: list[int],
                           behaviour_policy_path: Optional[Path], output_dir: Path, num_traj_eval: int,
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
            wp_eval_seeds=work_package_seeds,
            behaviour_policy_path=behaviour_policy_path,
            output_dir=output_dir,
            num_traj_eval=num_traj_eval,
            big_action_space=big_action_space
        ))

    assert sum(len(work_package["wp_eval_seeds"]) for work_package in work_package_dicts) == len(batch_seeds), \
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


def process_work_package(num_wp: int, wp_nr: int, wp_eval_seeds: list[int], output_dir: Path,
                         behaviour_policy_path: Optional[Path], num_traj_eval: int, big_action_space: bool):
    """
        Evaluate the policy of the specified (seed, nwedge) combination. This will simulate 'num_traj_eval' trajectories
        and save them in the directory "output_dir" under the name
            "baselineTrajectories_rand{behaviour_policy_path is None}_seed{eval_seed}_numTraj{num_traj_eval}.pickle"

        If the behavioural policy path is None, then a uniform random policy is used.
    """
    print(f"[{wp_nr}/{num_wp}] Begin. {len(wp_eval_seeds)} eval seeds in WP.")

    for eval_seed in wp_eval_seeds:
        # set seed, load environment, and load the improved bootstrapped policy
        eval_seed = eval_seed + 5000  # choose a different seed than the one we generated the dataset with
        np.random.seed(eval_seed)
        set_seed_numba(eval_seed)

        env: Env = abs_env(small_action_space=not big_action_space)
        pol = _retrieve_policy_(improved_pol_path=None, ppo_policy_path=behaviour_policy_path, dataset=None, env=env)
        pol.set_random_seed(seed=eval_seed)

        print(f"[{wp_nr}/{num_wp}]\tBehaviour policy eval seed = {eval_seed}")

        # simulation
        states = []  # this is a list of ndarrays. Each ndarray is a trajectory
        print(f"[{wp_nr}/{num_wp}]\t Total evals = {num_traj_eval}")

        for i in range(num_traj_eval):
            if i % 100 == 0:
                print(f"[{wp_nr}/{num_wp}]\tDone = {i}")
            # Note: we generate trajectories for the full length of the epidemic, even if we did not learn on such a length!!
            ss, _ = sample_trajectory(env=env, pol=pol, reach_states=dict(), seed=eval_seed, traj_length=EPIDEM_CONSTANTS.num_weeks)

            # ss, _ = sim(env, pol)
            states.append(ss)

        # store trajectories as pickle (to maintain compatibility with existing workflow)
        output_path = output_dir / (f"baselineTrajectories_rand{behaviour_policy_path is None}_seed{eval_seed}_numTraj{num_traj_eval}_bigAction{big_action_space}.pickle")
        with open(output_path, 'wb') as out_file:
            pickle.dump(states, out_file, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[{wp_nr}/{num_wp}]\tsaved trajectory '{output_path}'")
    print(f"[{wp_nr}/{num_wp}] Finished.")


if __name__ == '__main__':
    main()
