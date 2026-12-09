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
from pathlib import Path

from abspibb.src.experiments.dataset_gen_spec import write_dataset_gen_spec_list, generate_dataset_specifications
from abspibb.src.experiments.exp_spec_gen import read_exp_spec_generator, generate_experiments
from abspibb.src.experiments.exp_spec_list import write_exp_spec_list


def main():
    """
        Utility to generate experiment JSON files, based on a generator JSON file.
    """

    parser = argparse.ArgumentParser(
        prog='Experiment and dataset specification generation utility.',
        description='This program can be used to generate experiment and dataset specifications.')

    parser.add_argument('--gen_spec', type=str, required=True)
    parser.add_argument('--spec_dir', type=str, required=True,
                        help="Where the specifications will be stored.")
    parser.add_argument('--num_batches', type=int, required=True,
                        help="The number of batches.")

    args = parser.parse_args()

    gen_spec_file = Path(args.gen_spec)
    if not gen_spec_file.is_file():
        raise ValueError('Generator specification file does not exist.')

    spec_dir = Path(args.spec_dir)
    if not spec_dir.is_dir():
        spec_dir.mkdir(parents=True, exist_ok=True)

    num_batches = args.num_batches
    assert num_batches > 0

    generator_spec = read_exp_spec_generator(path=gen_spec_file)
    experiment_specs = generate_experiments(gen=generator_spec, num_batches=num_batches)

    dataset_specs = generate_dataset_specifications(gen=generator_spec, num_batches=num_batches)

    for i, batch in enumerate(experiment_specs):
        write_exp_spec_list(specs=batch, path=spec_dir / f"exps_{generator_spec.benchmark_name}_batch{i}.json")
    for i, batch in enumerate(dataset_specs):
        write_dataset_gen_spec_list(specs=batch,
                                    path=spec_dir / f"datasets_{generator_spec.benchmark_name}_batch{i}.json")


if __name__ == '__main__':
    main()
