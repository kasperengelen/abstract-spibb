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
from dataclasses import dataclass
from math import ceil
from pathlib import Path

from abspibb.src.experiments.exp_spec_gen import ExperimentSpecGenerator


@dataclass
class DatasetGenSpec:
    """
        Contains information for generating a single dataset.
    """
    traj_count: int
    seed: int
    batch_nr: int
    num_batches: int

    # The benchmark name is used as a prefix for various pickle files
    benchmark_name: str
    trajectory_length: int

    @property
    def dataset_file(self) -> Path:
        return Path(f"data_{self.benchmark_name}_seed{self.seed}_size{self.traj_count}.npy")

    @property
    def mdp_file(self) -> Path:
        return Path(f"{self.benchmark_name}_mdp.pickle")

    @property
    def behaviour_policy_file(self) -> Path:
        return Path(f"{self.benchmark_name}_behaviourPolicy.pickle")


def _parse_dataset_gen_spec_(data: dict) -> DatasetGenSpec:
    """
        Parse a dataset generation specification from the specified dictionary.
    """

    dataset_size = data["datasetSize"]
    assert isinstance(dataset_size, int)

    seed = data["seed"]
    assert isinstance(seed, int)

    benchmark_name = data["benchmarkName"]
    assert isinstance(benchmark_name, str)

    batch_nr = data["batchNr"]
    assert isinstance(batch_nr, int)

    num_batches = data["numBatches"]
    assert isinstance(num_batches, int)

    trajectory_length = data["trajectoryLength"]
    assert isinstance(trajectory_length, int)

    return DatasetGenSpec(
        traj_count=dataset_size,
        seed=seed,
        benchmark_name=benchmark_name,
        trajectory_length=trajectory_length,
        num_batches=num_batches,
        batch_nr=batch_nr
    )


def read_dataset_gen_spec_list(path: Path) -> list[DatasetGenSpec]:
    """
        Read a list of dataset generation specifications from the specified JSON file.
    """
    with open(path, "r") as f_in:
        data_list = json.load(fp=f_in)

    retval = []

    for data in data_list:
        spec = _parse_dataset_gen_spec_(data)
        retval.append(spec)

    return retval


def _dataset_gen_spec_to_dict_(spec: DatasetGenSpec) -> dict:
    return {
        "datasetSize": spec.traj_count,
        "seed": spec.seed,
        "benchmarkName": spec.benchmark_name,
        "numBatches": spec.num_batches,
        "batchNr": spec.batch_nr,
        "trajectoryLength": spec.trajectory_length
    }


def write_dataset_gen_spec_list(specs: list[DatasetGenSpec], path: Path):
    """
        Write a list of dataset generation specifications to a JSON file.
    """

    data = []
    for spec in specs:
        data.append(_dataset_gen_spec_to_dict_(spec=spec))

    with open(path, "w") as f_out:
        json.dump(data, f_out, indent=4)


def _create_datagen_spec_(gen: ExperimentSpecGenerator, traj_count: int, seed: int,
                          batch_nr: int, num_batches: int) -> DatasetGenSpec:
    """
        Create a dataset generation specification, which contains all the necessary info for generating a single
        dataset.
    """
    return DatasetGenSpec(
        traj_count=traj_count,
        seed=seed,
        benchmark_name=gen.benchmark_name,
        trajectory_length=gen.trajectory_length,
        num_batches=num_batches,
        batch_nr=batch_nr
    )


def generate_dataset_specifications(gen: ExperimentSpecGenerator, num_batches: int
                                    ) -> list[list[DatasetGenSpec]]:
    """
        Generate specifications for every dataset needed by the experiments.

        We generate one dataset per seed. If different dataset sizes are needed for a single seed,
        then one single dataset is generated of the maximal required size. All other datasets of smaller size
        are then a prefix of the bigger dataset.

        The dataset generation specifications will be stored in lists of lists. Each list of specifications is a
        "batch".

        Note that all experiments of the same seed are guaranteed to be stored in the same batch.
    """

    batches = []
    # num_batches = ceil(len(gen.seeds) / num_seeds_per_batch)
    num_seeds_per_batch = ceil(len(gen.seeds) / num_batches)

    # for each seed, we generate a different dataset
    for batch_nr in range(num_batches):
        begin = batch_nr * num_seeds_per_batch
        end = min(begin + num_seeds_per_batch, len(gen.seeds))
        seeds = gen.seeds[begin:end]
        cur_batch = []

        for seed in seeds:
            cur_batch.append(_create_datagen_spec_(gen=gen, traj_count=gen.dataset_size, seed=seed,
                                                   batch_nr=batch_nr, num_batches=num_batches))

        batches.append(cur_batch)

    return batches
