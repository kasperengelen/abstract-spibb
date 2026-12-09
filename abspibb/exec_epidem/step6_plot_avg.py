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
        prog="Utility to plot the average of multiple trajectories.",
        description="")

    parser.add_argument("--trajectory_dir", type=str, required=True,
                        help="Directory with trajectories. All pickle files will be considered.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to the output directory that will contain the plots.")
    parser.add_argument("--big", action="store_true",
                        help="If true, then the plots have y-scale [0, 2000] for hosp. and [0, 600] for mort. "
                             "If false, then the scales are [0, 1000] and [0, 300], respectively.")

    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    plot_big = args.big
    trajectory_dir = Path(args.trajectory_dir)

    if not trajectory_dir.is_dir():
        print(f"Error, trajectory directory '{trajectory_dir}' does not exist.")
        exit(1)

    if not output_dir.is_dir():
        print(f"Error, output directory '{output_dir}' does not exist.")
        exit(1)

    trajectories = []
    for trajectory_path in trajectory_dir.iterdir():
        if not trajectory_path.name.endswith(".pickle"):
            continue

        # read trajectories
        with open(trajectory_path, 'rb') as in_file:
            states = pickle.load(file=in_file)
            # each "states" is a list of trajectories, so we just merge those lists
            trajectories.extend(states)

    if plot_big:
        ylim = [2000, 600]
    else:
        ylim = [1000, 300]

    big_filename = f"averaged_plotSim_big{plot_big}"
    print(f"Plotting '{output_dir / f"{big_filename}.{{pdf,png}}"}'")
    plot_simulation(trajectories, ylim=ylim, xlim=183, output_path=output_dir / f"{big_filename}.png")
    plot_simulation(trajectories, ylim=ylim, xlim=183, output_path=output_dir / f"{big_filename}.pdf")

    small_filename = f"averaged_plotSmaller_big{plot_big}"
    print(f"Plotting '{output_dir / f"{small_filename}.{{pdf,png}}"}'")
    plot_smaller(trajectories, ylim=ylim, xlim=183, output_path=output_dir / f"{small_filename}.png")
    plot_smaller(trajectories, ylim=ylim, xlim=183, output_path=output_dir / f"{small_filename}.pdf")

    get_statistics_json(trajectories, output_path=output_dir / f"averaged_plotStatistics.json")


def plot_simulation(trajectories: list[np.ndarray], xlim: int, ylim: list[int], output_path: Path):
    """
        Plot the simulation, with hospitalisations and mortality in separate plots.

        Each trajectory is a ndarray that represents a single trajectory.
    """

    _, axs = plt.subplots(2, 1)

    trajectories = np.array(trajectories)

    # this handles the stdev area and averaging of trajectories
    plot_states(trajectories)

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


def plot_smaller(trajectories, xlim: int, ylim: list[int], output_path: Path):
    """
        Plot the simulation, with hospitalisations and mortality in one compact plot.
    """

    plt.rcParams.update({'font.size': 20})
    _, axs = plt.subplots(1, 1, constrained_layout=True)
    axs.xaxis.label.set_fontsize(20)
    axs.yaxis.label.set_fontsize(20)

    trajectories = np.array(trajectories)

    # this handles the stdev area and averaging of trajectories
    plot_states_small(trajectories)

    axs.set_xlabel('days')
    axs.set_ylabel('people')
    axs.set_xlim([0, xlim])
    axs.set_ylim([0, ylim[0]])

    plt.legend(loc="best")
    plt.subplots_adjust(bottom=0.2)
    plt.savefig(output_path)
    plt.close()


def get_statistics_json(trajectories, output_path: Path):
    trajectories = np.array(trajectories)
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
