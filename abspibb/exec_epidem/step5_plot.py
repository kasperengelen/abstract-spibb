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
import pickle
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from gym_covid.scenarios.run import plot_states_small, plot_states
import json

def main():
    parser = argparse.ArgumentParser(
        prog="Utility to plot trajectories.",
        description="")

    parser.add_argument("--trajectory_path", type=str, required=True,
                        help="Path to the trajectory file.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to the output directory that will contain the plots.")
    parser.add_argument("--big", action="store_true",
                        help="If true, then the plots have y-scale [0, 2000] for hosp. and [0, 600] for mort. "
                             "If False, then the scales are [0, 1000] and [0, 300], respectively.")

    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    trajectory_path = Path(args.trajectory_path)
    plot_big = args.big

    if not output_dir.is_dir():
        print(f"Error, output directory '{output_dir}' does not exist.")
        exit(1)

    # read trajectory
    with open(trajectory_path, 'rb') as in_file:
        states = pickle.load(file=in_file)

    if plot_big:
        ylim = [2000, 600]
    else:
        ylim = [1000, 300]

    print(f"Plotting '{output_dir / (trajectory_path.name + f"_plotSim_big{plot_big}.{{pdf,png}}")}'")
    plot_simulation(states, ylim=ylim, xlim=183,
                    output_path=output_dir / (trajectory_path.name + f"_plotSim_big{plot_big}.png"))
    plot_simulation(states, ylim=ylim, xlim=183,
                    output_path=output_dir / (trajectory_path.name + f"_plotSim_big{plot_big}.pdf"))

    print(f"Plotting '{output_dir / (trajectory_path.name + f"_plotSmaller_big{plot_big}.{{png,pdf}}")}'")
    plot_smaller(states, ylim=ylim, xlim=183,
                 output_path=output_dir / (trajectory_path.name + f"_plotSmaller_big{plot_big}.png"))
    plot_smaller(states, ylim=ylim, xlim=183,
                 output_path=output_dir / (trajectory_path.name + f"_plotSmaller_big{plot_big}.pdf"))

    get_statistics(states, output_path=output_dir / (trajectory_path.name + f"_plotStatistics.json"))


def plot_simulation(states_per_stoch_run, xlim: int, ylim: list[int], output_path: Path):
    """
        Plot the simulation, with hospitalisations and mortality in separate plots.
    """

    _, axs = plt.subplots(2, 1)

    states_array = np.array(states_per_stoch_run)

    # this handles the stdev area and averaging of trajectories
    plot_states(states_array)

    axs[0].set_ylabel('hospitalizations')

    axs[1].set_xlabel('days')
    axs[1].set_ylabel('deaths')
    for ax in axs:
        ax.set_xlim([0, xlim])
    axs[0].set_ylim([0, ylim[0]])
    axs[1].set_ylim([0, ylim[1]])

    plt.legend(loc="best")
    plt.savefig(output_path)
    plt.close()


def plot_smaller(states_per_stoch_run, xlim: int, ylim: list[int], output_path: Path):
    """
        Plot the simulation, with hospitalisations and mortality in one compact plot.
    """

    plt.rcParams.update({'font.size': 20})
    _, axs = plt.subplots(1, 1, constrained_layout=True)
    axs.xaxis.label.set_fontsize(20)
    axs.yaxis.label.set_fontsize(20)

    states_array = np.array(states_per_stoch_run)

    # this handles the stdev area and averaging of trajectories
    plot_states_small(states_array)

    axs.set_xlabel('days')
    axs.set_ylabel('people')
    axs.set_xlim([0, xlim])
    axs.set_ylim([0, ylim[0]])

    plt.legend(loc="best")
    plt.subplots_adjust(bottom=0.2)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def get_statistics(states_per_stoch_run, output_path: Path):
    trajectories = np.array(states_per_stoch_run)
    i_hosp = trajectories[:, :, -3].sum(axis=2)
    i_icu = trajectories[:, :, -2].sum(axis=2)
    deaths = trajectories[:, :, -1].sum(axis=2)
    i_hosp_std = i_hosp.std(axis=0)
    i_hosp = i_hosp.mean(axis=0)
    i_icu_std = i_icu.std(axis=0)
    i_icu = i_icu.mean(axis=0)
    deaths_std = deaths.std(axis=0)
    deaths = deaths.mean(axis=0)

    deaths_up = deaths + deaths_std

    i_icu_up = i_icu + i_icu_std
    i_hosp_up = i_hosp + i_hosp_std

    print("Curve information:")
    print(f"\tMaximum Deaths: {deaths.max()} on day {deaths.argmax()}")
    print(f"\tMaximum (Deaths + sigma): {deaths_up.max()} on day {deaths_up.argmax()}")

    print(f"\tMaximum Hosp Other: {i_hosp.max()} on day {i_hosp.argmax()}")
    print(f"\tMaximum (Hosp other + sigma): {i_hosp_up.max()} on day {i_hosp_up.argmax()}")

    print(f"\tMaximum ICU: {i_icu.max()} on day {i_icu.argmax()}")
    print(f"\tMaximum (ICU + sigma): {i_icu_up.max()} on day {i_icu_up.argmax()}")

    out = {
        "deaths": {
            "max": float(deaths.max()),
            "day": float(deaths.argmax()),
        },
        "deaths+sigma": {
            "max": float(deaths_up.max()),
            "day": float(deaths_up.argmax()),
        },
        "i_hosp": {
            "max": float(i_hosp.max()),
            "day": float(i_hosp.argmax()),
        },
        "i_hosp+sigma": {
            "max": float(i_hosp_up.max()),
            "day": float(i_hosp_up.argmax()),
        },
        "i_icu": {
            "max": float(i_icu.max()),
            "day": float(i_icu.argmax()),
        },
        "i_icu+sigma": {
            "max": float(i_icu_up.max()),
            "day": float(i_icu_up.argmax()),
        },
        "num_traj": len(trajectories)
    }

    with open(output_path, "w") as f:
        json.dump(out, f, indent=4)


if __name__ == '__main__':
    main()
