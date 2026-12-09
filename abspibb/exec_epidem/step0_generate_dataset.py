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
from dataclasses import dataclass
from math import ceil
from multiprocessing import Pool
from pathlib import Path
from typing import Optional, Union

import numpy as np
from gymnasium import Env
from stable_baselines3 import PPO

from abspibb.src.epidem_env.abs import set_seed_numba, abs_env, UniRand
from abspibb.src.epidem_env.dataset.epidem_dataset import write_epidem_dataset, PolicyType
from abspibb.src.epidem_env.dataset.epidem_dataset_gen import create_epi_dataset_2
from abspibb.src.epidem_env.dataset.epidem_dataset_gen_traj import create_epi_dataset


@dataclass
class TrajectorySpec:
    num_traj: int
    traj_length: int


@dataclass
class LayerSpec:
    num_layers: int
    num_states_per_layer: int
    num_transitions_per_state: int


def main():
    parser = argparse.ArgumentParser(
        prog="Utility to generate datasets for the epidemiology experiment.",
        description="")

    parser.add_argument("--num_seeds", type=int, required=True,
                        help="Number of seeds to generate in this batch.")
    parser.add_argument("--seed_batch_nr", type=int, required=True,
                        help="The number of the batch, domain = {0, 1, ...}. "
                             "The seeds will be {batch_nr * seeds_per_batch + 1, ..., batch_nr * seeds_per_batch + 8}")

    parser.add_argument("--behaviour_policy_path", type=str, required=False, default=None,
                        help="Path to the saved policy zip file.")

    parser.add_argument("--num_threads", type=int, required=True,
                        help="Number of threads to use during dataset generation.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to save the generated datasets.")


    # specify the number of trajectories
    parser.add_argument("--num_traj", type=int,
                            help="The number of trajectories to generate.")
    parser.add_argument("--traj_len", type=int,
                            help="The length of the trajectories to generate. This is the number of weeks in a "
                                 "trajectory.")

    # generate data using queues and layers
    parser.add_argument("--num_layers", type=int,
                              help="Number of steps of the epidemic to simulate.")
    parser.add_argument("--states_per_layer", type=int,
                              help="The number of states to store per layer.")
    parser.add_argument("--trans_per_state", type=int,
                              help="The number of transitions to generate per state.")

    parser.add_argument("--big_action_space", type=int, required=True,
                        help="If true, then the 27 actions are used, 8 actions otherwise. 1=True, 0=False")


    args = parser.parse_args()

    if args.big_action_space == 1:
        big_action_space = True
    elif args.big_action_space == 0:
        big_action_space = False
    else:
        raise ValueError(f"Invalid big_action_space: {args.big_action_space}")

    assert (all([args.num_traj is None, args.traj_len is None]) != all([args.num_layers is None, args.states_per_layer is None, args.trans_per_state is None]))

    if args.num_traj is not None:
        dataset_size = TrajectorySpec(
            num_traj=args.num_traj,
            traj_length=args.traj_len
        )
    elif args.num_layers is not None:
        dataset_size = LayerSpec(
            num_layers=args.num_layers,
            num_states_per_layer=args.states_per_layer,
            num_transitions_per_state=args.trans_per_state
        )
    else:
        raise ValueError("Must specify either '--num_traj' or '--num_layers'.")

    if args.behaviour_policy_path is None:
        behaviour_policy_path = None
    else:
        behaviour_policy_path = Path(args.behaviour_policy_path)

    output_dir = Path(args.output_dir)
    num_threads: int = args.num_threads

    num_seeds = args.num_seeds
    seed_batch_nr = args.seed_batch_nr
    seed_min = seed_batch_nr * num_seeds + 1
    seed_max = seed_batch_nr * num_seeds + num_seeds
    batch_seeds = list(range(seed_min, seed_max+1))
    print(f"Batch seeds: '{batch_seeds}'")

    # some input checks.
    if behaviour_policy_path and not behaviour_policy_path.is_file():
        print(f"Error: policy file '{behaviour_policy_path}' does not exist.")
        print(f"Either specify an existing behavior policy file or use random behaviour policy.")
        exit(1)

    if not output_dir.is_dir():
        print(f"Error: output directory '{output_dir}' does not exist.")
        exit(1)

    if num_threads < 1:
        print("Error: num_threads must be >= 1. Setting to 1.")
        num_threads = 1

    if len(batch_seeds) == 0:
        print("Error: no seeds specified.")
        exit(1)

    print("Dataset size: ", dataset_size)

    # we will have twice as many work packages as threads, to ensure that
    #   "faster" threads can do more work instead of idling.
    num_work_packages = 2 * num_threads
    num_seeds_per_wp = ceil(len(batch_seeds) / num_work_packages)

    print("Preparing work packages.")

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
            seeds=work_package_seeds,
            policy_path=behaviour_policy_path,
            dataset_size=dataset_size,
            output_dir=output_dir,
            big_action_space=big_action_space
        ))

    assert sum(len(work_package["seeds"]) for work_package in work_package_dicts) == len(batch_seeds), \
        "Error: some seeds are missing."

    print("Processing work packages.")

    with Pool(processes=num_threads) as pool:
        pool.map(__mapper__, work_package_dicts)
    # __mapper__(work_package_dicts[0])


def __mapper__(data: dict) -> None:
    """
        Calls "process_work_package" using the arguments in the "data" dict.
    """
    process_work_package(**data)


def process_work_package(wp_nr: int, num_wp: int, seeds: list[int], policy_path: Optional[Path],
                         dataset_size: Union[TrajectorySpec, LayerSpec], big_action_space: bool, output_dir: Path):
    """
        Process a single "work package" of seeds.

        The "dataset_size" argument specifies the size of the dataset and comes in the form of a
        "TrajectorySpec" object in case trajectories from the starting state are needed, or a "LayerSpec"
        in case one wants to use the layered queue approach for dataset generation.

        The work package number and total number of work packages are passed for status messages.
    """

    for i, seed in enumerate(seeds):
        print(f"[WP {wp_nr + 1}/{num_wp}]: dataset {i + 1}/{len(seeds)}")
        print(f"[WP {wp_nr + 1}/{num_wp}]:\tGenerating dataset for seed '{seed}' with 'big_action_space' set to {big_action_space}")
        # set seed
        np.random.seed(seed)
        set_seed_numba(seed)

        # load environments and behavioural policy
        if isinstance(dataset_size, TrajectorySpec):
            traj_length = dataset_size.traj_length
        elif isinstance(dataset_size, LayerSpec):
            traj_length = dataset_size.num_layers
        else:
            raise ValueError(f"Dataset size '{dataset_size}' is not a TrajectorySpec or LayerSpec.")


        env: Env = abs_env(traj_length=traj_length, small_action_space=(not big_action_space))

        if policy_path is not None:
            print("Using PPO policy.")
            ppo: PPO = PPO.load(policy_path)
        else:
            print("Using Random policy.")
            ppo: UniRand = UniRand(env)

        ppo.set_random_seed(seed=seed)  # set seed for policy


        if isinstance(dataset_size, TrajectorySpec):
            num_traj = dataset_size.num_traj
            traj_length = dataset_size.traj_length
            # the +1 is due to some inconsistencies where the first state is or is not taken into account...
            dataset = create_epi_dataset(env=env, ppo=ppo, num_traj=num_traj, seed=seed, traj_length=traj_length,
                                         num_oversample=50)
            num_transitions = num_traj * traj_length
        elif isinstance(dataset_size, LayerSpec):
            num_layers = dataset_size.num_layers
            num_states_per_layer = dataset_size.num_states_per_layer
            num_transitions_per_state = dataset_size.num_transitions_per_state

            dataset = create_epi_dataset_2(env=env, ppo=ppo, num_layers=num_layers,
                                           num_transitions_per_state=num_transitions_per_state, seed=seed,
                                           num_states_per_layer=num_states_per_layer)

            # Every week we have x amount of states in the layer that are each sampled y amount of times.
            #   In the first layer, we only have the initial states, in the other layers we have 'num_states_per_layer'
            #   states.
            num_transitions = (((num_layers - 1) * num_states_per_layer * num_transitions_per_state)
                               + num_transitions_per_state)
        else:
            raise ValueError(f"Dataset size '{dataset_size}' is not a TrajectorySpec or LayerSpec.")

        if policy_path is None:
            dataset.policy_type = PolicyType.RAND
        else:
            dataset.policy_type = PolicyType.PPO

        if dataset.transitions.shape[0] != num_transitions:
            print(f"Warning: incorrect dataset length. Actual transitions '{dataset.transitions.shape[0]}'. "
             f"Expected '{num_transitions}'.")


        # prefix of the path. The IO utility will add suffixes.
        path_prefix = output_dir / f"dataset_seed{seed}"

        write_epidem_dataset(data=dataset, file=path_prefix)
        print(f"[WP {wp_nr + 1}/{num_wp}]: Storing {dataset.transitions.shape[0]} transitions.")
        print(f"[WP {wp_nr + 1}/{num_wp}]: Done generating dataset for seed {seed}")


if __name__ == '__main__':
    main()
