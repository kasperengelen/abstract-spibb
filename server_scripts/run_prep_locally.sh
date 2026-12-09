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

if [ "$#" -ne 2 ] || [ "$1" = "--help" ]; then
  echo "This will prepare the benchmarks and generate the experiment files."
  echo "The experiment generator file is expected to be './experiment_gen_specs/<benchmark name>_gen.json'."
  echo "The benchmarks will be stored in './persistent_experiment_data/<benchmark name>/benchmarks'."
  echo "The specifications will be stored in './persistent_experiment_data/<benchmark name>/specifications'."
  echo "Arguments: <benchmark name> <num batches>"
  exit 1
fi

BENCHMARK_NAME=$1
NUM_BATCHES=$2

GEN_SPEC="./experiment_data/${BENCHMARK_NAME}/${BENCHMARK_NAME}_gen.json"
BENCHMARK_DIR="./experiment_data/${BENCHMARK_NAME}/benchmarks"
SPEC_DIR="./experiment_data/${BENCHMARK_NAME}/specifications"

echo "Running 'prep locally' using:"
echo "    GEN_SPEC='${GEN_SPEC}'"
echo "    BENCHMARK_DIR='${BENCHMARK_DIR}'"
echo "    SPEC_DIR='${SPEC_DIR}'"

echo "Preparing benchmark."
python -m abspibb.exec.step_0_prepare_benchmarks --gen_spec "${GEN_SPEC}" --output_dir "${BENCHMARK_DIR}"

if ! [ -d "${BENCHMARK_DIR}" ]; then
  echo "Error while creating '${BENCHMARK_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${BENCHMARK_DIR})" ]; then
  echo "Error while filling '${BENCHMARK_DIR}'. Terminating."
  exit 1
fi

echo "Preparing experiments."
python -m abspibb.exec.step_1_generate_experiments --gen_spec "${GEN_SPEC}" --spec_dir "${SPEC_DIR}" --num_batches "${NUM_BATCHES}"

if ! [ -d "${SPEC_DIR}" ]; then
  echo "Error while creating '${SPEC_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${SPEC_DIR})" ]; then
  echo "Error while filling '${SPEC_DIR}'. Terminating."
  exit 1
fi
