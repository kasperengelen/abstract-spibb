#! /bin/sh

#  MIT License
#
#  Copyright (c) 2025 Kasper Engelen, Marnix Suilen, Guillermo A. Pérez
#
#  Permission is hereby granted, free of charge, to any person obtaining a copy
#  of this software and associated documentation files (the "Software"), to deal
#  in the Software without restriction, including without limitation the rights
#  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#  copies of the Software, and to permit persons to whom the Software is
#  furnished to do so, subject to the following conditions:
#
#  The above copyright notice and this permission notice shall be included in all
#  copies or substantial portions of the Software.
#
#  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#  SOFTWARE.

if [ "$#" -ne 2 ]; then
  echo "Script to plot and compute stats for all experiment data for an experiment."
  echo "Usage: ./run_epidem_generic_long.sh <BENCHMARK_NAME> <USE_PPO>"
  echo "Error: expected 2 arguments, only recieved ${#}."
  exit 1
fi

# terminate if anything goes wrong
set -e

# this is the name of the directory in which the experiments take place
BENCHMARK_NAME=$1

USE_PPO=$2

NEXT_NUM_ITERS=50

# where to store the improved policies trajectories and plots
IMPROVED_TRAJ_DIR="./working_dir/${BENCHMARK_NAME}/improvedTraj_maxiter${NEXT_NUM_ITERS}"
IMPROVED_PLOT_DIR="./working_dir/${BENCHMARK_NAME}/plots_maxiter${NEXT_NUM_ITERS}"

# where to store the baseline trajectories and plots
BASELINE_EVAL_TRAJ="./working_dir/${BENCHMARK_NAME}/baselineTraj/"
BASELINE_PLOT_DIR="./working_dir/${BENCHMARK_NAME}/plots_baseline"


if ! [ -d "${IMPROVED_PLOT_DIR}" ]; then
  echo "Creating plots dir '${IMPROVED_PLOT_DIR}'."
  mkdir -p "${IMPROVED_PLOT_DIR}"

  echo "=========================== Running improved plotting ==========================="
  for FILE in "${IMPROVED_TRAJ_DIR}"/*.pickle; do
    echo "plotting '${FILE}'"

    if [ "$USE_PPO" -eq 1 ]; then
      python -m abspibb.exec_epidem.step5_plot --output_dir "${IMPROVED_PLOT_DIR}" --trajectory_path "${FILE}"
    else
      python -m abspibb.exec_epidem.step5_plot --output_dir "${IMPROVED_PLOT_DIR}" --trajectory_path "${FILE}" --big
    fi
  done

  if [ "$USE_PPO" -eq 1 ]; then
    python -m abspibb.exec_epidem.step6_plot_avg --output_dir "${IMPROVED_PLOT_DIR}" --trajectory_dir "${IMPROVED_TRAJ_DIR}"
  else
    python -m abspibb.exec_epidem.step6_plot_avg --output_dir "${IMPROVED_PLOT_DIR}" --trajectory_dir "${IMPROVED_TRAJ_DIR}" --big
  fi
else
  echo "Improved policy already plotted. Skipping"
fi

if ! [ -d "${IMPROVED_PLOT_DIR}" ]; then
  echo "Error while creating '${IMPROVED_PLOT_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${IMPROVED_PLOT_DIR})" ]; then
  echo "Error while filling '${IMPROVED_PLOT_DIR}'. Terminating."
  exit 1
fi

if ! [ -d "${BASELINE_PLOT_DIR}" ]; then
  echo "Creating plots dir '${BASELINE_PLOT_DIR}'."
  mkdir -p "${BASELINE_PLOT_DIR}"

  echo "=========================== Running baseline plotting ==========================="
  for FILE in "${BASELINE_EVAL_TRAJ}"/*.pickle; do
    echo "plotting '${FILE}'"

    if [ "$USE_PPO" -eq 1 ]; then
      python -m abspibb.exec_epidem.step5_plot --output_dir "${BASELINE_PLOT_DIR}" --trajectory_path "${FILE}"
    else
      python -m abspibb.exec_epidem.step5_plot --output_dir "${BASELINE_PLOT_DIR}" --trajectory_path "${FILE}" --big
    fi
  done

  if [ "$USE_PPO" -eq 1 ]; then
    python -m abspibb.exec_epidem.step6_plot_avg --output_dir "${BASELINE_PLOT_DIR}" --trajectory_dir "${BASELINE_EVAL_TRAJ}"
  else
    python -m abspibb.exec_epidem.step6_plot_avg --output_dir "${BASELINE_PLOT_DIR}" --trajectory_dir "${BASELINE_EVAL_TRAJ}" --big
  fi
else
  echo "Baseline already plotted. Skipping"
fi

if ! [ -d "${BASELINE_PLOT_DIR}" ]; then
  echo "Error while creating '${BASELINE_PLOT_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${BASELINE_PLOT_DIR})" ]; then
  echo "Error while filling '${BASELINE_PLOT_DIR}'. Terminating."
  exit 1
fi

SUMMARY_STATS_DIR="./working_dir/${BENCHMARK_NAME}/summary_stats"

if ! [ -d "${SUMMARY_STATS_DIR}" ]; then
  echo "Creating plots dir '${SUMMARY_STATS_DIR}'."
  mkdir -p "${SUMMARY_STATS_DIR}"
  EXPERIMENT_DIR="./working_dir/${BENCHMARK_NAME}/"
  python -m abspibb.exec_epidem.step7_collect_stats --experiment_dir "${EXPERIMENT_DIR}" --output_dir "${SUMMARY_STATS_DIR}"
else
  echo "Summarised statistics already computed. Skipping."
fi


if ! [ -d "${SUMMARY_STATS_DIR}" ]; then
  echo "Error while creating '${SUMMARY_STATS_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${SUMMARY_STATS_DIR})" ]; then
  echo "Error while filling '${SUMMARY_STATS_DIR}'. Terminating."
  exit 1
fi
