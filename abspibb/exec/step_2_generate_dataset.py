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

import numpy as np

from abspibb.src.benchmarks.benchmark_common import read_mdp_pickle
from abspibb.src.experiments.dataset_gen_spec import read_dataset_gen_spec_list, DatasetGenSpec
from abspibb.src.spibb.Policy import read_policy_from_file
from abspibb.src.spibb.dataset import write_dataset
from abspibb.src.spibb.dataset_gen import gen_trajectories


def main():
    """
        Utility to randomly generate datasets in a reproducible manner.
    """

    parser = argparse.ArgumentParser(
        prog='Dataset Generation Utility',
        description='This program can be used to generate datasets, based on dataset generation specifications.')

    parser.add_argument('--spec', type=str, required=True,
                        help="JSON file with a list of dataset generation specifications.")
    parser.add_argument('--num_threads', type=int, default=1,
                        help="Number of threads to use.")
    parser.add_argument('--benchmark_dir', type=str, required=True,
                        help="Directory where all the benchmark pickle files are stored.")
    parser.add_argument('--dataset_dir', type=str, required=True)

    args = parser.parse_args()

    spec_file = Path(args.spec)
    benchmark_dir = Path(args.benchmark_dir)
    dataset_dir = Path(args.dataset_dir)

    if not spec_file.is_file():
        raise ValueError(f"Spec file '{spec_file}' does not exist.")

    if not dataset_dir.is_dir():
        print(f"Dataset dir '{dataset_dir}' does not exist. Creating dir.")
        dataset_dir.mkdir(parents=True, exist_ok=True)

    if not benchmark_dir.is_dir():
        raise ValueError(f"Benchmark directory '{benchmark_dir}' does not exist.")

    num_threads = args.num_threads
    assert num_threads >= 1

    specifications = read_dataset_gen_spec_list(path=spec_file)

    num_specs = len(specifications)
    num_work_packages = num_threads * 2
    num_datasets_per_wp = ceil(num_specs / num_work_packages)

    work_packages = []
    for wp_nr in range(num_work_packages):
        begin = wp_nr * num_datasets_per_wp
        end = begin + num_datasets_per_wp
        work_package = []
        for specification in specifications[begin:end]:
            work_package.append(specification)
        work_packages.append(work_package)

    # Sanity check: number of created work packages is OK
    assert len(work_packages) == num_work_packages

    # Remove all empty work packages
    work_packages = list(filter(lambda l: len(l) > 0, work_packages))

    # Sanity check that all datasets are present
    assert sum(len(work_package) for work_package in work_packages) == len(specifications)
    assert set(spec.seed for work_package in work_packages
               for spec in work_package) == set(spec.seed for spec in specifications)

    data_list = []
    for i, work_package in enumerate(work_packages):
        data_list.append(dict(work_package=work_package, wp_nr=i, num_work_packages=len(work_packages),
                              benchmark_dir=benchmark_dir, dataset_dir=dataset_dir))

    with Pool(processes=num_threads) as pool:
        pool.map(__mapper__, data_list)


def __mapper__(data: dict) -> None:
    """
        Calls "generate_datasets" using the arguments in the "data" dict.
    """
    generate_datasets(**data)


def generate_datasets(work_package: list[DatasetGenSpec], wp_nr: int, num_work_packages: int,
                      benchmark_dir: Path, dataset_dir: Path):
    """
        Generate each of the datasets in the work package.

        MDPs will be retrieved from the specified directory of benchmarks, based on the benchmark names listed in
        the specification. The resulting datasets are stored in the dataset directory. All filenames are
        retrieved from the specifications.
    """
    for i, specification in enumerate(work_package):
        batch_br = specification.batch_nr
        num_batches = specification.num_batches
        work_package_progress = f"{wp_nr+1}/{num_work_packages}"
        print(f"[batch {batch_br + 1}/{num_batches}] [wp {work_package_progress}]: dataset {i + 1}/{len(work_package)}")
        print(f"Generating dataset '{specification.dataset_file}'...")
        mdp = read_mdp_pickle(file=benchmark_dir / specification.mdp_file)
        policy = read_policy_from_file(file=benchmark_dir / specification.behaviour_policy_file)

        num_trajectories = specification.traj_count
        generator = np.random.default_rng(seed=specification.seed)
        dataset = gen_trajectories(mdp=mdp, policy=policy,
                                   trajectory_length=specification.trajectory_length, num_trajectories=num_trajectories,
                                   gen=generator)
        write_dataset(file=dataset_dir / specification.dataset_file, data=dataset)
        print(f"Done generating '{specification.dataset_file}'.")


if __name__ == '__main__':
    main()
