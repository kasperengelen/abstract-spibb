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
from fractions import Fraction

from abspibb.src.abstractions.error_bound import get_error_bounds
from abspibb.src.benchmarks.benchmark_7state_example import get_7state_abstraction, \
    get_7state_example_rational
from abspibb.src.benchmarks.benchmark_rps import get_rps_benchmark_rational, get_rps_abstraction_new, \
    get_rps_abstraction_old

from abspibb.src.benchmarks.benchmark_waterfall import get_waterfall_rational, get_waterfall_abstraction_rows, \
    get_waterfall_abstraction_column


def main():
    parser = argparse.ArgumentParser(
        prog='Utility check the error bounds for an abstraction.',
        description='')

    parser.add_argument('--benchmark', type=str, required=True, help="The name of the benchmark.")
    parser.add_argument('--tol', type=int, required=True,
                        help="Integer, such that the tolerance will be 1/(2**tol).")

    args = parser.parse_args()

    benchmark_name = args.benchmark
    tol = args.tol

    assert tol >= 0

    # get benchmark
    if benchmark_name == "rps_a_new":
        mdp_rat = get_rps_benchmark_rational(case="a")
        abstraction = get_rps_abstraction_new(case="a")
    elif benchmark_name == "rps_b_new":
        mdp_rat = get_rps_benchmark_rational(case="b")
        abstraction = get_rps_abstraction_new(case="b")
    elif benchmark_name == "rps_c_new":
        mdp_rat = get_rps_benchmark_rational(case="c")
        abstraction = get_rps_abstraction_new(case="c")

    elif benchmark_name == "rps_a_old":
        mdp_rat = get_rps_benchmark_rational(case="a")
        abstraction = get_rps_abstraction_old(case="a")
    elif benchmark_name == "rps_b_old":
        mdp_rat = get_rps_benchmark_rational(case="b")
        abstraction = get_rps_abstraction_old(case="b")
    elif benchmark_name == "rps_c_old":
        mdp_rat = get_rps_benchmark_rational(case="c")
        abstraction = get_rps_abstraction_old(case="c")

    elif benchmark_name == "waterfall_small_new":
        mdp_rat = get_waterfall_rational(big=False)
        abstraction = get_waterfall_abstraction_rows(big=False)
    elif benchmark_name == "waterfall_big_new":
        mdp_rat = get_waterfall_rational(big=True)
        abstraction = get_waterfall_abstraction_rows(big=True)

    elif benchmark_name == "waterfall_small_old":
        mdp_rat = get_waterfall_rational(big=False)
        abstraction = get_waterfall_abstraction_column(big=False)
    elif benchmark_name == "waterfall_big_old":
        mdp_rat = get_waterfall_rational(big=True)
        abstraction = get_waterfall_abstraction_column(big=True)
        
    elif benchmark_name == "7state_example":
        mdp_rat = get_7state_example_rational(make_ergodic=False)
        abstraction = get_7state_abstraction(make_ergodic=False)
    elif benchmark_name == "7state_example_ergodic":
        mdp_rat = get_7state_example_rational(make_ergodic=True)
        abstraction = get_7state_abstraction(make_ergodic=True)
    else:
        raise ValueError(f"Benchmark name '{benchmark_name}' not recognized")

    print(f"Computing bounds for benchmark '{benchmark_name}' with tolerance '1/(2**{tol}).'")

    # compute the bounds
    eta_p, eta_r = get_error_bounds(mdp=mdp_rat, abstract_states=abstraction.get_abstract_states(), debug_print=True,
                                    tol=Fraction(1, 2**tol))

    print("Eta_p", eta_p)
    print("eta_r", eta_r)
    print("rmax", mdp_rat.get_rmax(), float(mdp_rat.get_rmax()))


if __name__ == "__main__":
    main()
