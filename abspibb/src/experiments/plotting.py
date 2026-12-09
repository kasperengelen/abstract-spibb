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


from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from abspibb.src.experiments.exp_spec_gen import ExperimentSpecGenerator


def _tail_size_(cvar: int, num_values: int):
    """
        For cVar we first sort and then take the average over the bottom x% values. This function
        will return how many rows make up the bottom x% values.

        This is useful when doing data manipulation in Pandas (e.g., sort and then take the tail).
    """
    return max(cvar * num_values // 100, 1)


def plot_spibb(behaviour_value: float, optimal_value: float, experimental_data,
               output_dir: Path, n_wedge_val: int, gen_spec: ExperimentSpecGenerator):
    """
        Experimental data cols:
            "benchmarkName", "nWedge", "abstractionType", "trajCount", "seed", "improvedValue"

        Note that we only count the number of trajectories, the length of the trajectories might differ
        from benchmark to benchmark.
    """

    assert output_dir.is_dir(), "Error: the output directory does not exist."

    assert n_wedge_val in gen_spec.n_wedges, f"Error: the nWedge value '{n_wedge_val}' is not part of the experiments."

    # sanity check
    assert list(experimental_data.columns) == ["benchmarkName", "nWedge", "abstractionType", "trajCount",
                                               "seed", "improvedValue"]

    # sanity check: experimental data and specification file must correspond
    for value in experimental_data["benchmarkName"]:
        if not value == gen_spec.benchmark_name:
            raise ValueError(f"Error: benchmarkName '{value}' is not the same as the specified "
                             f"generator file '{gen_spec.benchmark_name}'.")
    experimental_data = experimental_data.drop(columns=["benchmarkName"])  # drop the benchmark name. Not needed anymore

    num_seeds = len(experimental_data["seed"].unique())
    df = experimental_data.drop(columns=["seed"])  # drop the seed, since we will not need it anymore

    # Sanity check: for every combination of (nWedge, abstractionType) we need to try out all seeds.
    assert len(df) % num_seeds == 0

    # Sanity check: all seeds present
    assert len(gen_spec.seeds) == num_seeds, f"Error, expected {len(gen_spec.seeds)} seeds but got {num_seeds}"

    # maps (abstraction_type) onto a style
    styles = {
        0: dict(color="rebeccapurple", marker="o", linestyle="solid"),
        1: dict(color="teal", marker="o", linestyle="dashed"),
        2: dict(color="brown", marker="o", linestyle="dashdot"),
    }

    styles_cvar_10 = {
        0: dict(color="rebeccapurple", marker="x", linestyle="solid"),
        1: dict(color="teal", marker="x", linestyle="dashed"),
        2: dict(color="brown", marker="x", linestyle="dashdot"),
    }

    styles_cvar_1 = {
        0: dict(color="rebeccapurple", marker="s", linestyle="solid"),
        1: dict(color="teal", marker="s", linestyle="dashed"),
        2: dict(color="brown", marker="s", linestyle="dashdot"),
    }

    configurations = []
    for abs_type in gen_spec.abstraction_types:
        # add values and style
        configurations.append((n_wedge_val, abs_type, styles[abs_type],
                               styles_cvar_10[abs_type], styles_cvar_1[abs_type]))

    plt.rcParams['mathtext.fontset'] = 'stix'  # fixes the LaTeX font
    plt.rc('font', size=16)

    plot_mean(behaviour_value=behaviour_value, optimal_value=optimal_value, experimental_data=experimental_data,
              output_dir=output_dir, num_seeds=num_seeds, n_wedge_val=n_wedge_val, configurations=configurations,
              gen_spec=gen_spec)

    plot_cvar(behaviour_value=behaviour_value, optimal_value=optimal_value, experimental_data=experimental_data,
              output_dir=output_dir, num_seeds=num_seeds, n_wedge_val=n_wedge_val, configurations=configurations,
              gen_spec=gen_spec)

    _export_legend_(legend_filename=output_dir / f"{gen_spec.benchmark_name}_legend.png")
    _export_legend_(legend_filename=output_dir / f"{gen_spec.benchmark_name}_legend.pdf")

    print(f"Storing legend in '{output_dir}'.")


def plot_mean(behaviour_value: float, optimal_value: float, configurations: list[tuple], experimental_data,
              output_dir: Path, n_wedge_val: int, num_seeds: int, gen_spec: ExperimentSpecGenerator):
    """
        Plot the average behaviour.
    """
    fig, ax = plt.subplots()

    # set plot settings
    # ax.set_title(f"{benchmark_name_fancy[gen_spec.benchmark_name]}, $N_{{\wedge}} = {n_wedge_val}$")
    ax.axhline(y=behaviour_value, color='r', linestyle='dashdot')
    ax.axhline(y=optimal_value, color='r', linestyle='dotted')
    ax.set_xlabel("Number of trajectories")
    ax.set_ylabel("Performance")
    ax.set_xscale("log")
    ax.tick_params(axis='both', which='major', width=2.5, length=10)

    for n_wedge, abstraction_type, style_mean, _, _ in configurations:
        # only select the values we want
        mask = (experimental_data["nWedge"] == n_wedge) & (experimental_data["abstractionType"] == abstraction_type)
        df_masked = experimental_data.loc[mask]

        # we will plot the "datasetSize" as the x-axis. The y-axis is the performance. The performance is some aggregation
        #   of all the "improvedValue" values of one and the same datasetSize.
        mean_per_size = df_masked.groupby("trajCount")["improvedValue"].mean()

        # add hyperparameters to label
        mean_label = f"mean: do_abs={abstraction_type}"

        ax.plot(mean_per_size, label=mean_label, **style_mean)

    fig.tight_layout()
    fig.savefig(output_dir / f"{gen_spec.benchmark_name}_{n_wedge_val}_{num_seeds}_mean.png", bbox_inches='tight')
    fig.savefig(output_dir / f"{gen_spec.benchmark_name}_{n_wedge_val}_{num_seeds}_mean.pdf", bbox_inches='tight')

    print(f"Storing mean plots in '{output_dir}'.")


def plot_cvar(behaviour_value: float, optimal_value: float, configurations: list[tuple], experimental_data,
              output_dir: Path, n_wedge_val: int, num_seeds: int, gen_spec: ExperimentSpecGenerator):
    """
        Plot the 10% and 1% worst behaviours.
    """
    # create new plot
    fig, ax = plt.subplots()
    # ax.set_title(f"{benchmark_name_fancy[gen_spec.benchmark_name]}, $N_{{\wedge}} = {n_wedge_val}$")
    ax.axhline(y=behaviour_value, color='r', linestyle='dashdot')
    ax.axhline(y=optimal_value, color='r', linestyle='dotted')
    ax.set_xlabel("Number of trajectories")
    ax.set_ylabel("Performance")
    ax.set_xscale("log")
    ax.tick_params(axis='both', which='major', width=1.7, length=5)
    ax.tick_params(axis='both', which='minor', width=1.2, length=3.5)

    for n_wedge, abstraction_type, style_mean, style_cvar_10, style_cvar_1 in configurations:
        # only select the values we want
        mask = (experimental_data["nWedge"] == n_wedge) & (experimental_data["abstractionType"] == abstraction_type)
        df_masked = experimental_data.loc[mask]

        # compute the size of the tails (i.e., the last n values over which we need to take the mean).
        num_values_in_bottom_10pct = _tail_size_(10, num_seeds)
        num_values_in_bottom_1pct = _tail_size_(1, num_seeds)

        # add hyperparameters to label
        cvar1_label = f"1%-CVaR: do_abs={abstraction_type}"
        cvar10_label = f"10%-CVaR: do_abs={abstraction_type}"

        # Note: we do some sort of lexicographical sort here on tuples (size, value). This groups together the
        # sizes, and then sorts on performance within that size. This is then grouped, tailed, and the mean
        # is taken.
        cvar10_per_size = (df_masked.sort_values(["trajCount", "improvedValue"], ascending=False)
                           .groupby("trajCount")
                           .tail(num_values_in_bottom_10pct)
                           .groupby("trajCount")
                           ["improvedValue"]
                           .mean())
        ax.plot(cvar10_per_size, label=cvar10_label, **style_cvar_10)

        cvar1_per_size = (df_masked.sort_values(["trajCount", "improvedValue"], ascending=False)
                          .groupby("trajCount")
                          .tail(num_values_in_bottom_1pct)
                          .groupby("trajCount")
                          ["improvedValue"]
                          .mean())
        ax.plot(cvar1_per_size, label=cvar1_label, **style_cvar_1)

        # We plot mean again.
        # we will plot the "datasetSize" as the x-axis. The y-axis is the performance. The performance is some aggregation
        #   of all the "improvedValue" values of one and the same datasetSize.
        mean_per_size = df_masked.groupby("trajCount")["improvedValue"].mean()

        # add hyperparameters to label
        mean_label = f"mean: do_abs={abstraction_type}"

        ax.plot(mean_per_size, label=mean_label, **style_mean)

    fig.tight_layout()
    fig.savefig(output_dir / f"{gen_spec.benchmark_name}_{n_wedge_val}_{num_seeds}_cvar.png", bbox_inches='tight')
    fig.savefig(output_dir / f"{gen_spec.benchmark_name}_{n_wedge_val}_{num_seeds}_cvar.pdf", bbox_inches='tight')

    print(f"Storing CVaR plots in '{output_dir}'.")


def _export_legend_(legend_filename: Path):
    """
        Implements a custom legend. This is saved to the specified path.
    """
    # do_abstraction = True/False
    algo_styles = {
        0: dict(color="rebeccapurple", linestyle="solid"),
        1: dict(color="teal", linestyle="dashed"),
        2: dict(color="brown", linestyle="dashdot"),
    }

    behaviour_style = dict(color="red", linestyle="dashdot")  # no marker
    optimal_style = dict(color="red", linestyle="dotted")  # no marker

    metric_markers = {
        "mean": "o",
        "cvar10": "x",
        "cvar1": "s"  # square
    }

    fig2 = plt.figure()
    ax2 = fig2.add_subplot()
    ax2.axis('off')

    legend_elements = [
        Line2D([0], [0], color="w", label="Algorithms"),
        Line2D([0], [0], **algo_styles[0], label="SPIBB"),
        Line2D([0], [0], **algo_styles[1], label='abSPIBB (1)'),
        Line2D([0], [0], **algo_styles[2], label='abSPIBB (2)'),
        # Line2D([0], [0], color="w", label=""),

        Line2D([0], [0], color="w", label="Metrics"),
        Line2D([0], [0], color="black", marker=metric_markers["mean"], label='Mean'),
        Line2D([0], [0], color="black", marker=metric_markers["cvar10"], label='10%-CVaR'),
        Line2D([0], [0], color="black", marker=metric_markers["cvar1"], label='1%-CVaR'),

        Line2D([0], [0], color="w", label="Baselines"),
        Line2D([0], [0], **behaviour_style, label='Behaviour policy $\\pi_{B}$'),
        Line2D([0], [0], **optimal_style, label='Optimal policy $\\pi^*$'),
    ]

    legend = ax2.legend(handles=legend_elements, frameon=True, loc='lower center', ncol=6, handleheight=2.4)
    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_linewidth(0.0)

    fig = legend.figure
    fig.canvas.draw()
    bbox = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(legend_filename, dpi="figure", bbox_inches=bbox)
