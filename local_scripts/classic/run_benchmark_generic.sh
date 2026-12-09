#! /bin/sh

#  MIT License
#
#  Copyright (c) 2025 ANONYMISED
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

if [ "$#" -ne 3 ]; then
  echo "Script to run the end-to-end experimental pipeline for a benchmark, making use of multi-threading."
  echo "Usage: ./run_benchmark_generic.sh <benchmark name> <experiment_name> <num batches>"
  exit 1
fi

BENCHMARK_NAME=$1
EXPERIMENT_NAME=$2
NUM_BATCHES=$3

DATASET_DIR="./working_dir/${EXPERIMENT_NAME}/datasets"
BENCHMARK_DIR="./working_dir/${EXPERIMENT_NAME}/benchmarks"
RESULTS_DIR="./working_dir/${EXPERIMENT_NAME}/results"
IMPROVED_DIR="./working_dir/${EXPERIMENT_NAME}/improved"
SPEC_DIR="./working_dir/${EXPERIMENT_NAME}/specifications"
GEN_SPEC="./experiment_data/${BENCHMARK_NAME}/${EXPERIMENT_NAME}_gen.json"
PLOT_DIR="./working_dir/${EXPERIMENT_NAME}/plots"

if ! [ -f "${GEN_SPEC}" ]; then
  echo "Error: gen spec file '${GEN_SPEC}' does not exist. Terminating."
  exit 1
fi

# takes GEN_SPEC, creates and fills BENCHMARK DIR
python -m abspibb.exec.step_0_prepare_benchmarks --gen_spec "${GEN_SPEC}" --output_dir "${BENCHMARK_DIR}"

if ! [ -d "${BENCHMARK_DIR}" ]; then
  echo "Error while creating '${BENCHMARK_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${BENCHMARK_DIR})" ]; then
  echo "Error while filling '${BENCHMARK_DIR}'. Terminating."
  exit 1
fi

# create and fill SPEC DIR
python -m abspibb.exec.step_1_generate_experiments --gen_spec "${GEN_SPEC}" --spec_dir "${SPEC_DIR}" --num_batches "${NUM_BATCHES}"

if ! [ -d "${SPEC_DIR}" ]; then
  echo "Error while creating '${SPEC_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${SPEC_DIR})" ]; then
  echo "Error while filling '${SPEC_DIR}'. Terminating."
  exit 1
fi

# generate the datasets. The for loop is since we have multiple batches.
#   in a non-local setting, each batch would be handled by a different workstation
for SPEC_FILE_I in "${SPEC_DIR}"/datasets_*.json; do
  python -m abspibb.exec.step_2_generate_dataset --spec "${SPEC_FILE_I}" --benchmark_dir "${BENCHMARK_DIR}" --dataset_dir "${DATASET_DIR}" --num_threads 4
done

if ! [ -d "${DATASET_DIR}" ]; then
  echo "Error while creating '${DATASET_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${DATASET_DIR})" ]; then
  echo "Error while filling '${DATASET_DIR}'. Terminating."
  exit 1
fi

# run the actual SPIBB experiments
for SPEC_FILE_I in "${SPEC_DIR}"/exps_*.json; do
  python -m abspibb.exec.step_3_run_spib_experiment --exp_specs "${SPEC_FILE_I}" --benchmark_dir "${BENCHMARK_DIR}" --dataset_dir "${DATASET_DIR}" --improved_dir "${IMPROVED_DIR}" --num_threads 4
done

if ! [ -d "${IMPROVED_DIR}" ]; then
  echo "Error while creating '${IMPROVED_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${IMPROVED_DIR})" ]; then
  echo "Error while filling '${IMPROVED_DIR}'. Terminating."
  exit 1
fi

# run policy evaluation for the improved policies
for SPEC_FILE_I in "${SPEC_DIR}"/exps_*.json; do
  python -m abspibb.exec.step_4_compute_performance --exp_specs "${SPEC_FILE_I}" --benchmark_dir "${BENCHMARK_DIR}" --results_dir "${RESULTS_DIR}" --improved_dir "${IMPROVED_DIR}"
done

if ! [ -d "${RESULTS_DIR}" ]; then
  echo "Error while creating '${RESULTS_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${RESULTS_DIR})" ]; then
  echo "Error while filling '${RESULTS_DIR}'. Terminating."
  exit 1
fi

# we re-compute the batches
NUM_FILES_IN_SPEC_DIR=$(find "${SPEC_DIR}" -maxdepth 1 ! -name . -exec echo \; | wc -l | tr -d ' ')
NUM_BATCHES=$((NUM_FILES_IN_SPEC_DIR / 2))

echo "Merging CSV files in '${RESULTS_DIR}'"
cat ${RESULTS_DIR}/${BENCHMARK_NAME}_batch0_performance.csv > ${RESULTS_DIR}/${BENCHMARK_NAME}_performance_merged.csv
for i in $(seq 1 $((NUM_BATCHES-1))); do
  tail -n+2 "${RESULTS_DIR}/${BENCHMARK_NAME}_batch${i}_performance.csv" >> "${RESULTS_DIR}/${BENCHMARK_NAME}_performance_merged.csv"
done

# generate plots
python -m abspibb.exec.step_5_generate_report --gen_spec "${GEN_SPEC}" --performance_csv "${RESULTS_DIR}/${BENCHMARK_NAME}_performance_merged.csv" --baseline_json "${BENCHMARK_DIR}/${BENCHMARK_NAME}_baselines.json" --output_dir "${PLOT_DIR}"

if ! [ -d "${PLOT_DIR}" ]; then
  echo "Error while creating '${PLOT_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${PLOT_DIR})" ]; then
  echo "Error while filling '${PLOT_DIR}'. Terminating."
  exit 1
fi


