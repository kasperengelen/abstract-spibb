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
from pathlib import Path

from abspibb.src.experiments.experiment_spec import experiment_spec_to_dict, parse_experiment_spec, ExperimentSpec


@dataclass
class ExperimentSpecList:
    """
        A list of experiment specifications. One experiment spec list corresponds to a single "batch".
    """
    experiments: list[ExperimentSpec]

    batch_nr: int
    num_batches: int

    # The experiment name is used as a prefix for various pickle files. It is also stored in the
    #   different experiment specifications themselves.
    benchmark_name: str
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

    @property
    def improved_policy_list_file(self) -> Path:
        return Path(f"{self.benchmark_name}_batch{self.batch_nr}_improvedPolicy.pickle")


def read_experiment_spec_list(path: Path) -> ExperimentSpecList:
    """
        Read a list of experiment specifications from the specified JSON file.
    """
    with open(path, "r") as f_in:
        exp_list = json.load(fp=f_in)

    benchmark_name = exp_list["benchmarkName"]
    assert isinstance(benchmark_name, str)

    discount = exp_list["discount"]
    assert isinstance(discount, float)

    batch_nr = exp_list["batchNr"]
    assert isinstance(batch_nr, int)

    num_batches = exp_list["numBatches"]
    assert isinstance(num_batches, int)

    experiments_specs = []
    for exp_data in exp_list["experiments"]:
        spec = parse_experiment_spec(data=exp_data, benchmark_name=benchmark_name, discount=discount)
        experiments_specs.append(spec)

    return ExperimentSpecList(
        experiments=experiments_specs,
        benchmark_name=benchmark_name,
        batch_nr=batch_nr,
        num_batches=num_batches,
        discount=discount
    )


def write_exp_spec_list(specs: ExperimentSpecList, path: Path):
    """
        Write a list of experiment specifications to a JSON file.
    """

    data = {
        "benchmarkName": specs.benchmark_name,
        "discount": specs.discount,
        "batchNr": specs.batch_nr,
        "numBatches": specs.num_batches,
        "experiments": [experiment_spec_to_dict(spec) for spec in specs.experiments],
    }

    with open(path, "w") as f_out:
        json.dump(data, f_out, indent=4)
