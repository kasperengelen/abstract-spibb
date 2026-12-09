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

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExperimentSpec:
    """
        Experiment specification. These are the settings for one single SPIBB experiment.
    """
    exp_nr: int
    seed: int

    num_traj_exp: int  # this is the number of trajectories we will read from the dataset

    n_wedge: int
    abstraction_type: int

    num_traj_dataset: int  # this is the number of trajectories that exist in the dataset
    trajectory_length: int  # number of transitions per trajectory
    confidence: float
    benchmark_name: str
    batch_nr: int
    num_batches: int
    discount: float

    @property
    def dataset_file(self) -> Path:
        return Path(f"data_{self.benchmark_name}_seed{self.seed}_size{self.num_traj_dataset}.npy")

    @property
    def improved_policy_file(self) -> Path:
        return Path(f"{self.benchmark_name}_batch{self.batch_nr}_exp{self.exp_nr}_improvedPolicy.pickle")

    @property
    def abstraction_file(self) -> Path:
        return Path(f"{self.benchmark_name}_abstraction_{self.abstraction_type}.pickle")


def parse_experiment_spec(data: dict, benchmark_name: str, discount: float) -> ExperimentSpec:
    """
        Parse an experiment specification from the specified dict.
    """

    exp_nr = data["exprNr"]
    assert isinstance(exp_nr, int)

    n_wedge = data["nWedge"]
    assert isinstance(n_wedge, int)

    batch_nr = data["batchNr"]
    assert isinstance(batch_nr, int)

    num_batches = data["numBatches"]
    assert isinstance(num_batches, int)

    num_traj_dataset = data["numTrajDataset"]
    assert isinstance(num_traj_dataset, int)

    num_traj_experiment = data["numTrajExperiment"]
    assert isinstance(num_traj_experiment, int)

    traj_length = data["trajLength"]
    assert isinstance(traj_length, int)

    seed = data["seed"]
    assert isinstance(seed, int)

    abstraction_type = data["abstractionType"]
    assert isinstance(abstraction_type, int)

    confidence = data["confidence"]
    assert isinstance(confidence, float)

    return ExperimentSpec(
        exp_nr=exp_nr,
        n_wedge=n_wedge,
        num_traj_dataset=num_traj_dataset,
        seed=seed,
        confidence=confidence,
        benchmark_name=benchmark_name,
        trajectory_length=traj_length,
        num_traj_exp=num_traj_experiment,
        batch_nr=batch_nr,
        num_batches=num_batches,
        discount=discount,
        abstraction_type=abstraction_type
    )


def experiment_spec_to_dict(spec: ExperimentSpec) -> dict:
    """
        Convert an experiment specification into a dictionary.
    """
    return {
        "exprNr": spec.exp_nr,
        "nWedge": spec.n_wedge,
        "numTrajDataset": spec.num_traj_dataset,
        "numTrajExperiment": spec.num_traj_exp,
        "trajLength": spec.trajectory_length,
        "seed": spec.seed,
        "confidence": spec.confidence,
        "experimentName": spec.benchmark_name,
        "batchNr": spec.batch_nr,
        "numBatches": spec.num_batches,
        "abstractionType": spec.abstraction_type
    }
