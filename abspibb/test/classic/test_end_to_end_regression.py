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

import contextlib
import os
import sys

import numpy as np
import pandas as pd

from abspibb.test.conftest import get_test_root
from abspibb.exec.step_0_prepare_benchmarks import main as step_0_main_prep
from abspibb.exec.step_1_generate_experiments import main as step_1_main_gen_exp
from abspibb.exec.step_2_generate_dataset import main as step_2_main_gen_dataset
from abspibb.exec.step_3_run_spib_experiment import main as step_3_main_spibb
from abspibb.exec.step_4_compute_performance import main as step_4_main_eval


@contextlib.contextmanager
def redirect_argv(args: dict[str, str]):
    sys._argv_backup_ = sys.argv[:]  # backup

    # NOTE: first argument is the script name!
    sys.argv = [None] + [item for key, value in args.items() for item in (key, value)]  # set new argument vector
    yield  # handover
    sys.argv = sys._argv_backup_  # restore


def test_end_to_end_regression(tmp_path):
    """
        End-to-end regression test.
    """
    # create temporary working dir
    working_dir = tmp_path / "working_dir"
    if not working_dir.is_dir():
        working_dir.mkdir(parents=True, exist_ok=True)

    waterfall_small_dir = working_dir / "waterfall_small"
    if not waterfall_small_dir.is_dir():
        waterfall_small_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = (waterfall_small_dir / "datasets").absolute()
    benchmark_dir = (waterfall_small_dir / "benchmarks").absolute()
    results_dir = (waterfall_small_dir / "results").absolute()
    improved_dir = (waterfall_small_dir / "improved").absolute()
    specs_dir = (waterfall_small_dir / "specifications").absolute()

    num_batches = 8
    num_threads = 4

    gen_spec_path = get_test_root() / "test_cases" / "waterfall_small_gen_test.json"

    # gen benchmark
    with redirect_argv({
        "--gen_spec": str(gen_spec_path),
        "--output_dir": str(benchmark_dir)
    }):
        step_0_main_prep()

    # gen specs
    with redirect_argv({
        "--gen_spec": str(gen_spec_path),
        "--spec_dir": str(specs_dir),
        "--num_batches": str(num_batches)
    }):
        step_1_main_gen_exp()

    # gen data
    for i in range(num_batches):
        with redirect_argv({
            "--spec": str(specs_dir / f"datasets_waterfall_small_batch{i}.json"),
            "--benchmark_dir": str(benchmark_dir),
            "--dataset_dir": str(dataset_dir),
            "--num_threads": str(num_threads)
        }):
            step_2_main_gen_dataset()

    for i in range(num_batches):
        with redirect_argv({
            "--exp_specs": str(specs_dir / f"exps_waterfall_small_batch{i}.json"),
            "--improved_dir": str(improved_dir),
            "--benchmark_dir": str(benchmark_dir),
            "--dataset_dir": str(dataset_dir),
            "--num_threads": str(num_threads)
        }):
            step_3_main_spibb()

    for i in range(num_batches):
        with redirect_argv({
            "--exp_specs": str(specs_dir / f"exps_waterfall_small_batch{i}.json"),
            "--improved_dir": str(improved_dir),
            "--benchmark_dir": str(benchmark_dir),
            "--results_dir": str(results_dir),
        }):
            step_4_main_eval()

    # merge outputs from different batches
    first_output = results_dir / "waterfall_small_batch0_performance.csv"
    merged_output = results_dir / "waterfall_small_performance.csv"

    os.system(f"cat {first_output} > {merged_output}")
    if num_batches > 1:
        for i in range(1, num_batches):
            output_i = results_dir / f"waterfall_small_batch{i}_performance.csv"
            os.system(f"tail -n+2 {output_i} >> {merged_output}")

    # read the result
    df_actual = pd.read_csv(merged_output)
    df_expected = pd.read_csv(get_test_root() / "test_cases" / "waterfall_small_performance_reference.csv")

    # check columns and order
    assert list(df_actual.columns) == ["benchmarkName", "nWedge", "abstractionType", "trajCount", "seed",
                                       "improvedValue"]
    assert list(df_expected.columns) == ["benchmarkName", "nWedge", "abstractionType", "trajCount", "seed",
                                         "improvedValue"]

    # check that the output still matches.
    assert all(df_actual["benchmarkName"] == df_expected["benchmarkName"])
    assert all(df_actual["nWedge"] == df_expected["nWedge"])
    assert all(df_actual["abstractionType"] == df_expected["abstractionType"])
    assert all(df_actual["trajCount"] == df_expected["trajCount"])
    assert all(df_actual["seed"] == df_expected["seed"])
    assert np.allclose(df_actual["improvedValue"], df_expected["improvedValue"])
