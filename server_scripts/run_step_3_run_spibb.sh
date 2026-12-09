#! /bin/bash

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

if [ "$#" -ne 3 ] || [ "$1" = "--help" ]; then
  echo "Run the SPIBB step for the specified batch."
  echo "This process is parallelized using the specified amount of threads."
  echo "The benchmarks are expected to be stored in './experiment_data/<benchmark name>/benchmarks'."
  echo "The specifications are expected to be stored in './experiment_data/<benchmark name>/specifications'."
  echo "The datasets are expected to be stored in './working_dir/<benchmark name>/datasets'."
  echo "The improved policies will be stored in './working_dir/<benchmark name>/improved'."
  echo "Arguments: <benchmark name> <batch nr> <num threads>"
  exit 1
fi

# this is needed to get conda working remotely
source /opt/conda/etc/profile.d/conda.sh

# prepare the conda env
conda init bash
conda create -n myenv python=3.12 --yes
conda activate myenv

# install all requirements. No epidem requirements to save time.
pip install -r requirements_312_classic.txt

BENCHMARK_NAME=$1
BATCH_NR=$2
NUM_THREADS=$3

BENCHMARK_DIR="./experiment_data/${BENCHMARK_NAME}/benchmarks"
SPEC_DIR="./experiment_data/${BENCHMARK_NAME}/specifications"
DATASET_DIR="./working_dir/${BENCHMARK_NAME}/datasets"
IMPROVED_DIR="./working_dir/${BENCHMARK_NAME}/improved"

echo "Running 'run SPIBB' using:"
echo "    PWD=$(pwd)"
echo "    USER=$(whoami)"
echo "    BENCHMARK_DIR='${BENCHMARK_DIR}'"
echo "    SPEC_DIR='${SPEC_DIR}'"
echo "    DATASET_DIR='${DATASET_DIR}'"
echo "    IMPROVED_DIR='${IMPROVED_DIR}'"

python -m abspibb.exec.step_3_run_spib_experiment --exp_specs "${SPEC_DIR}/exps_${BENCHMARK_NAME}_batch${BATCH_NR}.json" --benchmark_dir "${BENCHMARK_DIR}" --dataset_dir "${DATASET_DIR}" --improved_dir "${IMPROVED_DIR}" --num_threads "${NUM_THREADS}"
