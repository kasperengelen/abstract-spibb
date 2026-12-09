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

import numpy as np
import matplotlib.pyplot as plt

from abspibb.src.epidem_env.dataset.epidem_dataset import read_epidem_dataset
from abspibb.src.epidem_env.dataset.epidem_dataset_gen import WeekInfo
from abspibb.src.epidem_env.epidem_transition_counter import EpidemTransitionCounter


def main():
    parser = argparse.ArgumentParser(
        prog="Utility to compute statistics for the epidemiology benchmark. Specifically, this will compute how "
             "many improvements SPIBB can make.",
        description="")

    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Directory to find datasets.")
    parser.add_argument("--plot_dir", type=str, required=True,
                        help="Directory to store the plots.")

    parser.add_argument("--num_seeds", type=int, required=True,
                        help="Number of seeds to generate in this batch.")
    parser.add_argument("--seed_batch_nr", type=int, required=True,
                        help="The number of the batch, domain = {0, 1, ...}. "
                             "The seeds will be {batch_nr * seeds_per_batch + 1, ..., batch_nr * seeds_per_batch + 8}")



    args = parser.parse_args()

    # collect arguments
    dataset_dir = Path(args.dataset_dir)

    plot_dir = Path(args.plot_dir)
    if not plot_dir.is_dir():
        print(f"Error: Plot directory '{plot_dir}' does not exist.")
        exit(1)

    num_seeds = args.num_seeds
    seed_batch_nr = args.seed_batch_nr
    seed_min = seed_batch_nr * num_seeds + 1
    seed_max = seed_batch_nr * num_seeds + num_seeds
    batch_seeds = list(range(seed_min, seed_max+1))
    print(f"Batch seeds: '{batch_seeds}'")
    # nwedge_values = [2, 5, 10, 15, 20, 35, 50, 100]
    nwedge_values = [20, 35, 50, 70]

    for dataset_seed in batch_seeds:
        compute_nwedge_stats_for_dataset(dataset_seed=dataset_seed, dataset_dir=dataset_dir, nwedge_values=nwedge_values,
                                         plot_dir=plot_dir)
        compute_epi_stats_for_dataset(dataset_seed=dataset_seed, dataset_dir=dataset_dir, plot_dir=plot_dir)


def one_two_five(max_value):
    """
        Produces sequence [1,2,5,10,20,50,...,max_value]
    """
    k = 0
    while True:
        for base in (1, 2, 5):
            value = base * 10**k
            if value > max_value:
                return
            yield value
        k += 1


def compute_nwedge_stats_for_dataset(dataset_seed: int, dataset_dir: Path, nwedge_values: list[int],
                                     plot_dir: Path):
    """
        Compute nwedge statistics for the specified dataset. The dataset with the specified seed is expected to be
        located in the directory "dataset_dir" under the filename "dataset_seed<SEED>_<SUFFIX>" where
        <SUFFIX> is the suffixes used by "read_epidem_dataset()".

        The resulting statistics will be stored in the directory "plot_dir".
    """

    # read dataset
    dataset_path = dataset_dir / f"dataset_seed{dataset_seed}"
    dataset = read_epidem_dataset(file=dataset_path)
    reached_states = dataset.reached_states

    print(f"Read dataset '{dataset_path}'.")
    print("\tNum states", len(reached_states))

    num_transitions_in_dataset = dataset.transitions.shape[0]

    print(f"Considering different (nwedge, num_traj) values.")

    retval = dict()

    for nwedge in nwedge_values:
        certain_rows = []
        improving_rows = []
        counter = EpidemTransitionCounter()
        # prev_num_transitions = 0
        # for cur_num_transitions in one_two_five(num_transitions_in_dataset*2):
        # for cur_num_transitions in [2_000_000]:
        cur_num_transitions = 2_000_000
        # if prev_num_transitions >= num_transitions_in_dataset:
        #     print("\tDone")
        #     break
        print(f"\tComputing stats for nwedge='{nwedge}', num_transitions='{cur_num_transitions}'")
        counter.update(
            transitions=dataset.transitions[0:cur_num_transitions],
            rewards=dataset.rewards[0:cur_num_transitions]
        )

        mle_res = counter.get_mle_result(num_states=len(reached_states), num_actions=27)
        uncertainty = mle_res.get_certainty_set(min_count=nwedge)
        uncertainty.get_improving_states()

        # print("\t\t", [num_traj, num_certain])
        certain_rows.append([cur_num_transitions, len(uncertainty.get_interesting_states())])
        improving_states = uncertainty.get_improving_states()
        improving_rows.append([cur_num_transitions, len(improving_states)])
        # for state in improving_states:
        #     print(f"\t\tState {state} certain mask:", uncertainty.get_certain_mask(state=state))

        num_traj_vals = np.array([num_traj for num_traj, _ in certain_rows])
        num_certain_vals = np.array([num_certain for _, num_certain in certain_rows])
        num_improving_vals = np.array([num_improving for _, num_improving in improving_rows])

        width = 0.3  # width in log space (as fraction of x)

        # Compute left edges for bars (log-scale-aware)
        bar_widths = num_traj_vals * width  # so width is proportional in log scale
        left_edges = num_traj_vals - bar_widths / 2

        fig, ax = plt.subplots()
        ax.bar(left_edges, num_certain_vals, width=bar_widths, align='edge')
        ax.set_title("States with at least one certain sa pair.")
        ax.set_xscale("log")
        ax.set_xlabel('numTransitions')
        ax.set_ylabel('numCertain')
        fig.savefig(plot_dir / f"dataset_seed{dataset_seed}_nwedge{nwedge}_certain.png")
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.bar(left_edges, num_improving_vals, width=bar_widths, align='edge')
        ax.set_title("States with at least two certain sa pairs.")
        ax.set_xscale("log")
        ax.set_xlabel('numTransitions')
        ax.set_ylabel('numImproving')
        fig.savefig(plot_dir / f"dataset_seed{dataset_seed}_nwedge{nwedge}_improving.png")
        plt.close(fig)

        retval[f"nwedge{nwedge}"] = {
            "certain_states": int(num_certain_vals),
            "improving_states": int(num_improving_vals),
        }

    with open(plot_dir / f"dataset_seed{dataset_seed}_nwedge_stats.json", "w") as f:
        json.dump(retval, f, indent=4)


def compute_epi_stats_for_dataset(dataset_seed: int, dataset_dir: Path, plot_dir: Path):
    """
        Compute epidemiological statistics for the specified dataset. The dataset with the specified seed is expected
        to be located in the directory "dataset_dir" under the filename "dataset_seed<SEED>_<SUFFIX>" where
        <SUFFIX> is the suffixes used by "read_epidem_dataset()".

        The resulting statistics will be stored in the directory "plot_dir".
    """

    dataset_path = dataset_dir / f"dataset_seed{dataset_seed}"
    dataset = read_epidem_dataset(file=dataset_path)

    if "weekly_info" not in dataset.metadata:
        print("Skipping weekly info calculation.")
        return

    weekly_infos = [WeekInfo(**week_info) for week_info in dataset.metadata["weekly_info"]]

    # this is the number of days, one day per week
    time_vals = [7*k for k in range(len(weekly_infos))]

    deaths_avg = np.array([week_info.deaths.average for week_info in weekly_infos])
    deaths_stddev = np.array([week_info.deaths.stddev for week_info in weekly_infos])
    deaths_min = np.array([week_info.deaths.minimum for week_info in weekly_infos])
    deaths_max = np.array([week_info.deaths.maximum for week_info in weekly_infos])

    plt.plot(time_vals, deaths_avg, label="Average")
    plt.fill_between(time_vals, deaths_avg-deaths_stddev, deaths_avg+deaths_stddev, alpha=0.2)
    plt.plot(time_vals, deaths_min, label="Min")
    plt.plot(time_vals, deaths_max, label="Max")

    plt.title("Deaths")
    plt.legend()
    plt.xlabel("Days")
    plt.ylabel("Deaths")
    plt.ylim(top=600)
    plt.savefig(plot_dir / f"dataset_seed{dataset_seed}_weeklyDeaths.png")
    plt.close()

    hosp_icu_avg = np.array([week_info.hosp_icu.average for week_info in weekly_infos])
    hosp_icu_stddev = np.array([week_info.hosp_icu.stddev for week_info in weekly_infos])
    hosp_icu_min = np.array([week_info.hosp_icu.minimum for week_info in weekly_infos])
    hosp_icu_max = np.array([week_info.hosp_icu.maximum for week_info in weekly_infos])

    plt.plot(time_vals, hosp_icu_avg, label="Average")
    plt.fill_between(time_vals, hosp_icu_avg-hosp_icu_stddev, hosp_icu_avg+hosp_icu_stddev, alpha=0.2)
    plt.plot(time_vals, hosp_icu_min, label="Min")
    plt.plot(time_vals, hosp_icu_max, label="Max")

    plt.title("Hosp ICU")
    plt.legend()
    plt.xlabel("Days")
    plt.ylabel("Hosp ICU")
    plt.ylim(top=2000)
    plt.savefig(plot_dir / f"dataset_seed{dataset_seed}_weeklyHospICU.png")
    plt.close()

    hosp_other_avg = np.array([week_info.hosp_other.average for week_info in weekly_infos])
    hosp_other_stddev = np.array([week_info.hosp_other.stddev for week_info in weekly_infos])
    hosp_other_min = np.array([week_info.hosp_other.minimum for week_info in weekly_infos])
    hosp_other_max = np.array([week_info.hosp_other.maximum for week_info in weekly_infos])

    plt.plot(time_vals, hosp_other_avg, label="Average")
    plt.fill_between(time_vals, hosp_other_avg-hosp_other_stddev, hosp_other_avg+hosp_other_stddev, alpha=0.2)
    plt.plot(time_vals, hosp_other_min, label="Min")
    plt.plot(time_vals, hosp_other_max, label="Max")

    plt.title("Hosp Other")
    plt.legend()
    plt.xlabel("Days")
    plt.ylabel("Hosp Other")
    plt.ylim(top=2000)
    plt.savefig(plot_dir / f"dataset_seed{dataset_seed}_weeklyHospOther.png")
    plt.close()


if __name__ == '__main__':
    main()
