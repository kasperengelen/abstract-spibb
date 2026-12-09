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
import json
from pathlib import Path

import pandas as pd

from abspibb.src.experiments.plotting import plot_spibb
from abspibb.src.experiments.exp_spec_gen import read_exp_spec_generator


def _tail_size_(cvar: int, num_values: int):
    """
        For cVar we first sort and then take the average over the bottom x% values. This function
        will return how many rows make up the bottom x% values.

        This is useful when doing data manipulation in Pandas (e.g., sort and then take the tail).
    """
    return max(cvar * num_values // 100, 1)


def main():
    parser = argparse.ArgumentParser(
        prog='Utility to generate a report.',
        description='')

    parser.add_argument('--gen_spec', type=str, required=True)
    parser.add_argument('--baseline_json', type=str, required=True,
                        help="Baseline JSON file.")
    parser.add_argument('--performance_csv', type=str, required=True,
                        help="CSV file with all the performance information.")
    parser.add_argument('--output_dir', type=str, required=True,
                        help="Directory where all the plots will be stored.")

    args = parser.parse_args()

    gen_spec_file = Path(args.gen_spec)
    if not gen_spec_file.is_file():
        raise ValueError('Generator specification file does not exist.')

    performance_csv_path = Path(args.performance_csv)
    if not performance_csv_path.is_file():
        raise ValueError(f"Specified file '{performance_csv_path}' with performance does not exist.")

    baseline_json_path = Path(args.baseline_json)
    if not baseline_json_path.is_file():
        raise ValueError('Specified file with the baseline does not exist.')

    output_dir = Path(args.output_dir)
    if not output_dir.is_dir():
        output_dir.mkdir(parents=True, exist_ok=True)

    gen_spec = read_exp_spec_generator(path=gen_spec_file)

    df = pd.read_csv(performance_csv_path)

    # sanity check
    assert list(df.columns) == ["benchmarkName", "nWedge", "abstractionType", "trajCount", "seed",
                                "improvedValue"], "Error: expected columns "

    # read baseline values
    with open(baseline_json_path, "r") as in_file:
        data = json.load(in_file)

        behaviour_value = data["behaviour"]
        optimal_value = data["optimal"]

    for n_wedge_val in gen_spec.n_wedges:
        plot_spibb(behaviour_value=behaviour_value, optimal_value=optimal_value, experimental_data=df,
                   output_dir=output_dir, n_wedge_val=n_wedge_val, gen_spec=gen_spec)


if __name__ == '__main__':
    main()
