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
import math
from pathlib import Path
import json
from statistics import mean


def main():
    """
        Just a quick utility to merge the JSON files created inside the "./working_dir" directory.
    """

    parser = argparse.ArgumentParser(
        prog="Utility to summarise statistics.",
        description="")

    parser.add_argument("--experiment_dir", type=str, required=True,
                        help="Directory with the experiment data.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to the output directory that will contain the statistics.")

    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir)
    output_dir = Path(args.output_dir)

    baseline_and_improved_dirs = ["plots_baseline", "plots_maxiter50"]



    total_data = dict()
    for subdir in baseline_and_improved_dirs:
        # initialise entry
        total_data[subdir] = dict()

        directory = experiment_dir / subdir

        seeds = []

        for file in directory.iterdir():
            file_name = file.name
            if not file_name.endswith(".json"):
                continue

            if not (file_name.startswith("improvedTraj") or file_name.startswith("baselineTrajectories")):
                continue

            with open(file) as json_file:
                data = json.load(json_file)

            print(file_name)

            if "seed5001_" in file_name or "seed1_" in file_name:
                total_data[subdir]["seed1"] = data
                seeds.append("seed1")
            elif "seed5002_" in file_name or "seed2_" in file_name:
                total_data[subdir]["seed2"] = data
                seeds.append("seed2")
            elif "seed5003_" in file_name or "seed3_" in file_name:
                total_data[subdir]["seed3"] = data
                seeds.append("seed3")
            elif "seed5004_" in file_name or "seed4_" in file_name:
                total_data[subdir]["seed4"] = data
                seeds.append("seed4")
            elif "seed5005_" in file_name or "seed5_" in file_name:
                total_data[subdir]["seed5"] = data
                seeds.append("seed5")
            elif "seed5006_" in file_name or "seed6_" in file_name:
                total_data[subdir]["seed6"] = data
                seeds.append("seed6")
            elif "seed5007_" in file_name or "seed7_" in file_name:
                total_data[subdir]["seed7"] = data
                seeds.append("seed7")
            elif "seed5008_" in file_name or "seed8_" in file_name:
                total_data[subdir]["seed8"] = data
                seeds.append("seed8")
            else:
                print(f"Error: cannot recognize '{file_name}'.")

        # take the average
        total_data[subdir]["average"] = dict()
        for entry in ["deaths", "deaths+sigma", "i_hosp", "i_hosp+sigma", "i_icu", "i_icu+sigma"]:
            total_data[subdir]["average"][entry] = dict()
            values = []
            print(subdir)
            for seed in seeds:
                values.append(
                total_data[subdir][seed][entry]["max"]
                )
            total_data[subdir]["average"][entry]["max"] = mean(values)

            values = []
            for seed in seeds:
                values.append(
                total_data[subdir][seed][entry]["day"]
                )
            total_data[subdir]["average"][entry]["day"] = mean(values)

        total_data[subdir]["average"]["num_traj"] = sum(
            total_data[subdir][seed]["num_traj"]
            for seed in seeds)

    with open(output_dir / "summary.json", "w") as json_file:
        json.dump(total_data, json_file, indent=4)

    rows = []
    for seed in ["seed1", "seed2", "seed3", "seed4", "seed5", "seed6", "seed7", "seed8", "average"]:
        rows.append([seed, "", "", ""])

        for entry in ["deaths", "deaths+sigma", "i_hosp", "i_hosp+sigma", "i_icu", "i_icu+sigma"]:
            assert len(baseline_and_improved_dirs) == 2

            print(f"\t{entry}")
            for subdir in baseline_and_improved_dirs:
                if seed not in total_data[subdir]:
                    continue
                rows.append([entry, subdir, total_data[subdir][seed][entry]["max"], total_data[subdir][seed][entry]["day"]])
                value = total_data[subdir][seed][entry]["max"]
                day = total_data[subdir][seed][entry]["day"]
                print(f"\t\t{subdir}: {value} on day {day}")


            with open(output_dir / "summary.csv", "w") as csvfile:
                for row in rows:
                    csvfile.write(",".join(str(elem) for elem in row) + "\n")
                csvfile.write("\n")


if __name__ == "__main__":
    main()
