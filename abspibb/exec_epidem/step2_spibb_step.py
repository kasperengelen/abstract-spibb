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

from scipy.sparse import save_npz, load_npz

from abspibb.src.epidem_env.dataset.epidem_dataset import read_epidem_dataset
from abspibb.src.epidem_env.epidem_policy import get_epidem_behaviour_policy
from abspibb.src.epidem_env.epidem_policy_iter import sparse_policy_iter
from abspibb.src.epidem_env.epidem_transition_counter import EpidemTransitionCounter


def main():
    parser = argparse.ArgumentParser(
        prog="Utility to perform the SPIBB step on the epidemiology environment.",
        description="")

    parser.add_argument("--behaviour_policy_path", type=str, required=False, default=None,
                        help="Path to the saved policy zip file.")

    parser.add_argument("--improved_dir", type=str, required=True,
                        help="Directory to store improved policies.")
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Directory to find datasets.")

    parser.add_argument("--num_seeds", type=int, required=True,
                        help="Number of seeds to generate in this batch.")
    parser.add_argument("--seed_batch_nr", type=int, required=True,
                        help="The number of the batch, domain = {0, 1, ...}. "
                             "The seeds will be {batch_nr * seeds_per_batch + 1, ..., batch_nr * seeds_per_batch + 8}")
    parser.add_argument("--num_threads", type=int, required=True,
                        help="Number of threads to use during dataset generation.")
    parser.add_argument("--nwedge", type=int, required=True,
                        help=("The nwedge to compute the uncertainty set."))

    parser.add_argument("--num_iters", type=int, required=True,
                        help="Number of iterations to perform.")

    resume_group = parser.add_argument_group("Policy improvement resumption arguments")
    resume_group.add_argument("--resume_dir", type=str, required=False, default=None,
                              help="Path to the directory with individual policies that can be improved.")
    resume_group.add_argument("--resume_prev_iter", type=int, required=False, default=0,
                              help="The previous iteration number of the policy.")

    args = parser.parse_args()

    # collect arguments
    num_seeds = args.num_seeds
    seed_batch_nr = args.seed_batch_nr
    seed_min = seed_batch_nr * num_seeds + 1
    seed_max = seed_batch_nr * num_seeds + num_seeds
    batch_seeds = list(range(seed_min, seed_max+1))
    print(f"Batch seeds: '{batch_seeds}'")
    nwedge = args.nwedge

    dataset_dir = Path(args.dataset_dir)

    if args.behaviour_policy_path is not None:
        behaviour_policy_path = Path(args.behaviour_policy_path)
    else:
        behaviour_policy_path = None

    improved_dir = Path(args.improved_dir)
    num_threads = args.num_threads
    num_iters = args.num_iters

    if args.resume_dir is not None:
        resume_dir = Path(args.resume_dir)
    else:
        resume_dir = None

    resume_prev_iter = args.resume_prev_iter

    if not dataset_dir.is_dir():
        print(f"Error: dataset directory '{dataset_dir}' does not exist.")
        exit(1)

    if behaviour_policy_path and not behaviour_policy_path.is_file():
        print(f"Error: behavior policy file '{behaviour_policy_path}' does not exist.")
        print(f"Either specify an existing behavior policy file or use random behaviour policy.")
        exit(1)

    if not improved_dir.is_dir():
        print(f"Error: improved policy directory '{improved_dir}' does not exist.")
        exit(1)

    # we will have twice as many work packages as threads, to ensure that
    #   "faster" threads can do more work instead of idling.
    num_work_packages = 2 * num_threads
    num_seeds_per_wp = ceil(len(batch_seeds) / num_work_packages)

    work_packages = _create_work_packages_(num_work_packages=num_work_packages, num_seeds_per_wp=num_seeds_per_wp,
                                           batch_seeds=batch_seeds, improved_dir=improved_dir,
                                           dataset_dir=dataset_dir,
                                           behaviour_policy_path=behaviour_policy_path,
                                           resume_dir=resume_dir, resume_prev_iter=resume_prev_iter,
                                           num_iters=num_iters,
                                           nwedge=nwedge)

    print("Processing work packages.")

    if args.num_threads <= 1:
        for work_package in work_packages:
            process_work_package(**work_package)
    else:
        with Pool(processes=num_threads) as pool:
            pool.map(_mapper_, work_packages)


def _create_work_packages_(num_work_packages: int, num_seeds_per_wp: int, batch_seeds: list[int],
                           behaviour_policy_path: Optional[Path], improved_dir: Path, dataset_dir: Path,
                           resume_dir: Path, resume_prev_iter: int,
                           num_iters: int, nwedge: int) -> list[dict]:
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
            wp_seeds=work_package_seeds,
            behaviour_policy_path=behaviour_policy_path,  # PPO behaviour policy
            improved_dir=improved_dir,  # directory to store the improved policies
            dataset_dir=dataset_dir,
            resume_dir=resume_dir,
            resume_prev_iter=resume_prev_iter,
            num_iters_to_run=num_iters,  # do n iterations
            nwedge=nwedge
        ))

    assert sum(len(work_package["wp_seeds"]) for work_package in work_package_dicts) == len(batch_seeds), \
        "Error: some seeds are missing."

    return work_package_dicts


def _mapper_(data: dict):
    """
        Calls "process_work_package" using the arguments contain in the "data" dict.
    """
    return process_work_package(**data)


def process_work_package(num_wp: int, wp_nr: int, wp_seeds: list[int], behaviour_policy_path: Optional[Path],
                         improved_dir: Path, dataset_dir: Path,
                         resume_dir: Path, resume_prev_iter: int, num_iters_to_run: int, nwedge: int):
    """
        Process a single work package.

        "resume_dir" is a directory where policies are stored. If not None, the policy iter will improve these
        policies instead of the behavioural policy. "resume_prev_iter" is the number of iterations that was done
        previously. The policy iter will start at iteration "resume_prev_iter + 1".
    """
    discount = 0.99

    print(f"[{wp_nr}/{num_wp}] Begin")

    for dataset_seed in wp_seeds:
        # read dataset
        dataset_path = dataset_dir / f"dataset_seed{dataset_seed}"
        print(f"[{wp_nr}/{num_wp}]\tloading dataset '{dataset_path}'")
        dataset = read_epidem_dataset(file=dataset_path)
        transitions = dataset.transitions
        rewards = dataset.rewards
        reached_states = dataset.reached_states
        num_actions = dataset.metadata["num_actions"]

        num_states = len(reached_states)
        print(f"[{wp_nr}/{num_wp}]\tSeed={dataset_seed}, num reached states={num_states}")

        num_transitions = dataset.transitions.shape[0]

        # construct counter
        epi_counter = EpidemTransitionCounter()

        # num_used_transitions = traj_length * 70000
        # num_used_transitions = traj_length * num_traj_total
        print(f"[{wp_nr}/{num_wp}]\tUsing '{num_transitions}' transitions.")


        # update counter
        epi_counter.update(
            transitions=transitions[0:num_transitions],
            rewards=rewards[0:num_transitions])

        # nwedge = 10
        # for nwedge in nwedge_values:
        print(f"[{wp_nr}/{num_wp}]\tRunning nwedge={nwedge}")
        # get behaviour policy. We use a different seed than the one we generated the dataset with,
        #   although I suspect we do not actually use the seed since we just retrieve the probabilities.

        mle_result = epi_counter.get_mle_result(num_states=num_states, num_actions=num_actions)
        certainty_set = mle_result.get_certainty_set(min_count=nwedge)

        print(f"[{wp_nr}/{num_wp}]\t\tNum states={num_states}")
        print(f"[{wp_nr}/{num_wp}]\t\tNum certain states: ", len(certainty_set.get_interesting_states()))
        print(f"[{wp_nr}/{num_wp}]\t\tImproving states:", len(certainty_set.get_improving_states()))

        # This is an (S,A) array of action probabilities
        if resume_dir is None:
            # NOTE: if the behaviour policy path is None, then this will just return a uniformly random vector
            #   The number of actions depends on the discretization that was used
            base_policy = get_epidem_behaviour_policy(behaviour_policy_path=behaviour_policy_path,
                                                          reached_states=reached_states, num_actions=num_actions)
        else:
            # load existing policy
            base_pol_path = resume_dir / (f"improved_size{num_transitions}_seed{dataset_seed}_"
                                          f"nwedge{nwedge}_maxiter{resume_prev_iter}.npz")
            print(f"[{wp_nr}/{num_wp}]\tLoading base policy '{base_pol_path}'")
            base_policy = load_npz(base_pol_path)

        print(f"[{wp_nr}/{num_wp}]\tRunning {num_iters_to_run} iterations")
        max_iter = resume_prev_iter + num_iters_to_run  # do n additional iterations.
        result_policy = sparse_policy_iter(
            behaviour_policy=base_policy,
            discount=discount,
            n_s=mle_result.get_num_states(),
            n_a=mle_result.get_num_actions(),
            probs=mle_result.get_probs(),
            certainty_set=certainty_set,
            sa_rews=mle_result.get_sa_reward_matrix(),
            begin_iter=resume_prev_iter + 1,  # if we finished at iteration n we begin at n+1
            max_iter=max_iter,
            wp_nr=wp_nr
        )

        save_npz(improved_dir / f"improved_size{num_transitions}_seed{dataset_seed}_nwedge{nwedge}_"
                                f"maxiter{max_iter}.npz", result_policy)


if __name__ == '__main__':
    main()
