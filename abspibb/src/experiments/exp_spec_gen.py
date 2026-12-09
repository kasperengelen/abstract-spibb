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
from typing import Optional

from abspibb.src.experiments.exp_spec_list import ExperimentSpecList
from abspibb.src.experiments.experiment_spec import ExperimentSpec


@dataclass
class ExperimentSpecGenerator:
    """
        Experiment specification. These are the settings for one single SPIBB experiment.
    """
    traj_counts: list[int]  # number of trajectories for each experiment
    seeds: list[int]
    n_wedges: list[int]
    abstraction_types: list[int]  # 0 = no abstraction, 1... = other abstractions

    # parameters that are fixed for each benchmark
    confidence: float
    benchmark_name: str
    trajectory_length: int
    # alpha_perturbation: Fraction
    discount: float

    @property
    def mdp_file(self) -> Path:
        return Path(f"{self.benchmark_name}_mdp.pickle")

    @property
    def behaviour_policy_file(self) -> Path:
        return Path(f"{self.benchmark_name}_behaviourPolicy.pickle")

    @property
    def opt_policy_file(self) -> Path:
        return Path(f"{self.benchmark_name}_optPolicy.pickle")

    def get_abstraction_file(self, abstraction_type: int) -> Path:
        """
            Retrieve the path where the abstraction file is located. Only non-zero abstraction types
            have a file path.
        """
        assert abstraction_type != 0, "Error: abstraction type 0 does not have a path"
        return Path(f"{self.benchmark_name}_abstraction_{abstraction_type}.pickle")

    @property
    def dataset_size(self) -> int:
        """
            Number of trajectories in the dataset associated with the experiments of this generator.
        """
        return max(self.traj_counts)


def _read_int_list_(data: dict, key: str) -> list[int]:
    """
        Retrieve a list of integers.
    """
    elems = data[key]
    assert isinstance(elems, list)
    for i, elem in enumerate(elems):
        assert isinstance(elem, int), f"{i}-th element is not of type 'int'"

    return elems


def _read_bool_list_(data: dict, key: str) -> list[bool]:
    """
        Retrieve a list of booleans.
    """
    elems = data[key]
    assert isinstance(elems, list), "Must be of type 'list'"
    assert len(elems) <= 2, "Length of list of booleans must be at most 2"
    for i, elem in enumerate(elems):
        assert isinstance(elem, bool), f"{i}-th element is not of type 'bool'"

    return elems


def read_exp_spec_generator(path: Path) -> ExperimentSpecGenerator:
    """
        Read an experiment specification generator from the specified Path.
    """
    with open(path, "r") as f_in:
        data = json.load(fp=f_in)

    n_wedge_vals = _read_int_list_(data, "nWedge")
    traj_counts = _read_int_list_(data, "trajCount")

    # seeds are given as a list [min, max]. We generate everything in between.
    seeds = _read_int_list_(data, "seed")
    assert len(seeds) == 2
    seed_min = min(seeds)
    seed_max = max(seeds)
    seeds = list(range(seed_min, seed_max + 1))

    abstraction_type = _read_int_list_(data, "abstractionType")

    confidence = data["confidence"]
    assert isinstance(confidence, float)

    benchmark_name = data["benchmarkName"]
    assert isinstance(benchmark_name, str)

    discount = data["discount"]
    assert isinstance(discount, float)

    trajectory_length = data["trajectoryLength"]
    assert isinstance(trajectory_length, int)

    return ExperimentSpecGenerator(
        traj_counts=traj_counts,
        seeds=seeds,
        n_wedges=n_wedge_vals,
        abstraction_types=abstraction_type,
        confidence=confidence,
        benchmark_name=benchmark_name,
        trajectory_length=trajectory_length,
        discount=discount
    )


def write_exp_spec_generator(gen: ExperimentSpecGenerator, path: Path):
    """
        Store the specified experiment specification generator as a JSON file at
        the specified path.
    """
    data = {
        "nWedge": gen.n_wedges,
        "trajCount": gen.traj_counts,
        "seed": [min(gen.seeds), max(gen.seeds)],
        "abstractionType": gen.abstraction_types,
        "confidence": gen.confidence,
        "benchmarkName": gen.benchmark_name,
        "trajectoryLength": gen.trajectory_length,
        "discount": gen.discount
    }

    with open(path, "w") as f_out:
        json.dump(data, f_out, indent=4)


def generate_experiments(gen: ExperimentSpecGenerator, num_batches: int) -> list[ExperimentSpecList]:
    """
        Generate all possible experiment specifications.

        The experiments will be stored in lists of experiment lists. Each list of experiments is a
        "batch".

        Note that all experiments of the same seed are guaranteed to be stored in the same batch. A batch is
        therefore a group of seeds.
    """

    batches: list[ExperimentSpecList] = []
    num_seeds_per_batch = ceil(len(gen.seeds) / num_batches)

    for batch_nr in range(num_batches):
        exp_nr = 0  # experiment numbers are consecutive across seeds, but relative to the batch number
        begin = batch_nr * num_seeds_per_batch
        end = min(begin + num_seeds_per_batch, len(gen.seeds))
        seeds = gen.seeds[begin:end]
        cur_batch = []

        for seed in seeds:
            # experiments needs to be grouped by whether they do abstraction or not. Everytime we between
            #   abstract and concrete, the transition counts have to be re-computed, since we have a different
            #   state space.
            for abstraction_type in gen.abstraction_types:
                # we first sort the trajectory counts. This makes it so that later we can incrementally compute the
                #   transition count matrices.
                for num_traj_exp in sorted(gen.traj_counts):
                    for n_wedge in gen.n_wedges:
                        exp = ExperimentSpec(
                            exp_nr=exp_nr,
                            n_wedge=n_wedge,
                            trajectory_length=gen.trajectory_length,
                            num_traj_exp=num_traj_exp,
                            num_traj_dataset=gen.dataset_size,
                            seed=seed,
                            confidence=gen.confidence,
                            benchmark_name=gen.benchmark_name,
                            batch_nr=batch_nr,
                            num_batches=num_batches,
                            discount=gen.discount,
                            abstraction_type=abstraction_type,
                        )
                        exp_nr += 1
                        cur_batch.append(exp)

        batches.append(ExperimentSpecList(
            experiments=cur_batch,
            batch_nr=batch_nr,
            num_batches=num_batches,
            benchmark_name=gen.benchmark_name,
            discount=gen.discount
        ))

    return batches
