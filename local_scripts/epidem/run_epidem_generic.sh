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

if [ "$#" -ne 9 ]; then
  echo "Script to run the end-to-end experimental pipeline for the epidem experiment. This uses a random baseline "
          + "policy."
  echo "If x policy iteration steps have been performed already, then this can be passed as 'PREV_NUM_ITERS'."
  echo "Otherwise 'PREV_NUM_ITERS' should be zero. If zero, then a dataset is generated."
  echo "If 'PPO_BASELINE' is 1 then PPO is used as the baseline."
  echo "If 'BIG_ACTION_SPACE' is 1 then the full 27 actions are used.."
  echo "Usage: ./run_epidem_generic_long.sh <EXPERIMENT_NAME> <BATCH_NR> <NUM_TRAJ> <TRAJ_LENGTH> <PREV_NUM_ITERS> <NUM_ADDITIONAL_ITERS> <NUM_THREADS> <PPO_BASELINE> <BIG_ACTION_SPACE>"
  echo "Error: expected 9 arguments, only recieved ${#}."
  exit 1
fi

# terminate if anything goes wrong
set -e

# this is the name of the directory in which the experiments take place
BENCHMARK_NAME=$1

# there is different batches of seeds. Each batch has 4 seeds so batch 0 has seeds 1,2,3,4; batch 1 has
#   seeds 5,6,7,8; etc.
SEED_BATCH_NR=$2

# number of trajectories
NUM_TRAJ=$3

# number of steps per trajectory
TRAJ_LENGTH=$4

# every batch uses 4 seeds
NUM_SEEDS=4

# amount of iterations that were run previously
PREV_NUM_ITERS=$5

# number of additional iterations we wish to run
NUM_ADDITIONAL_ITERS=$6

# number of threads
NUM_THREADS=$7

# whether to use the PPO baseline
USE_PPO=$8

# whether to use the big action space
USE_BIG_ACTION_SPACE=${9}

# compute the total amount of iters that will have been completed
NEXT_NUM_ITERS=$((PREV_NUM_ITERS + NUM_ADDITIONAL_ITERS))

NWEDGE=35

if [ "$USE_BIG_ACTION_SPACE" -eq 1 ]; then
  PPO_POLICY_PATH="./experiment_data/ppo_epi_a27.zip"
else
  PPO_POLICY_PATH="./experiment_data/ppo_epi_a8.zip"
fi
DATASET_DIR="./working_dir/${BENCHMARK_NAME}/datasets"
STATS_DIR="./working_dir/${BENCHMARK_NAME}/stats"

# where to retrieve the policies produced by old iterations
RESUME_DIR="./working_dir/${BENCHMARK_NAME}/improved_maxiter${PREV_NUM_ITERS}"

# where to store policies produced during the new iterations
IMPROVED_DIR="./working_dir/${BENCHMARK_NAME}/improved_maxiter${NEXT_NUM_ITERS}"

# where to store the improved policies trajectories and plots
IMPROVED_TRAJ_DIR="./working_dir/${BENCHMARK_NAME}/improvedTraj_maxiter${NEXT_NUM_ITERS}"
IMPROVED_PLOT_DIR="./working_dir/${BENCHMARK_NAME}/plots_maxiter${NEXT_NUM_ITERS}"

# where to store the baseline trajectories and plots
BASELINE_EVAL_TRAJ="./working_dir/${BENCHMARK_NAME}/baselineTraj/"
BASELINE_PLOT_DIR="./working_dir/${BENCHMARK_NAME}/plots_baseline"

if [ "$USE_PPO" -eq 1 ]; then
  # NOT NEEDED WHEN USING RANDOM POLICY
  if ! [ -f "${PPO_POLICY_PATH}" ]; then
    echo "Error: PPO policy file '${PPO_POLICY_PATH}' does not exist. Terminating."
    exit 1
  fi
fi

if ! [ -d "${DATASET_DIR}" ]; then
  echo "Creating dataset dir '${DATASET_DIR}'."
  mkdir -p "${DATASET_DIR}"
fi

#NUM_TRANSITIONS=$(((($NUM_LAYERS - 1) * $NUM_STATES_PER_LAYER * $NUM_TRANS_PER_STATE) + $NUM_TRANS_PER_STATE))
NUM_TRANSITIONS=$(($NUM_TRAJ * $TRAJ_LENGTH))

if ! [ "$(ls -A ${DATASET_DIR})" ]; then
  # if dataset dir is empty => start filling it
  echo "=========================== Generating datasets ==========================="

  if [ "$USE_PPO" -eq 1 ]; then
      # Generate the dataset using the PPO policy.
      python -m abspibb.exec_epidem.step0_generate_dataset --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --num_threads "${NUM_THREADS}" --output_dir "${DATASET_DIR}" --num_traj "${NUM_TRAJ}" --traj_len "${TRAJ_LENGTH}" --behaviour_policy_path "${PPO_POLICY_PATH}" --big_action_space "$USE_BIG_ACTION_SPACE"
  else
      # generate the dataset using the random policy
      python -m abspibb.exec_epidem.step0_generate_dataset --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --num_threads "${NUM_THREADS}" --output_dir "${DATASET_DIR}" --num_traj "${NUM_TRAJ}" --traj_len "${TRAJ_LENGTH}" --big_action_space "$USE_BIG_ACTION_SPACE"
  fi
else
  echo "Using cached dataset"
fi

if ! [ -d "${DATASET_DIR}" ]; then
  echo "Error while creating '${DATASET_DIR}'. Terminating."
  exit 1
fi


if ! [ "$(ls -A ${DATASET_DIR})" ]; then
  echo "Error while filling '${DATASET_DIR}'. Terminating."
  exit 1
fi


if ! [ -d "${STATS_DIR}" ]; then
  echo "Creating stats dir '${STATS_DIR}'."
  mkdir -p "${STATS_DIR}"

  echo "=========================== Compute nwedge stats ==========================="
  # compute statistics about the
  python -m abspibb.exec_epidem.step1_nwedge_stats --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --dataset_dir "${DATASET_DIR}" --plot_dir "${STATS_DIR}"
else
  echo "Using cached stats"
fi
if ! [ -d "${STATS_DIR}" ]; then
  echo "Error while creating '${STATS_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${STATS_DIR})" ]; then
  echo "Error while filling '${STATS_DIR}'. Terminating."
  exit 1
fi

if ! [ -d "${IMPROVED_DIR}" ]; then
  echo "Creating improved dir '${IMPROVED_DIR}'."
  mkdir -p "${IMPROVED_DIR}"
fi

if ! [ "$(ls -A ${IMPROVED_DIR})" ]; then
  # The "SPIBB STEP" is what learns from the baseline to create the improved policy
  # checker whether we start from scratch or resume
  if [ "${PREV_NUM_ITERS}" -eq 0 ]; then
    # no iterations have been done previously => start from scratch,
    echo "=========================== Running SPIBB step from scratch ==========================="
#    python3.12 -m cProfile -o "./working_dir/spibb_step.prof" -m abspibb.exec_epidem.step2_spibb_step --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --dataset_dir "${DATASET_DIR}" --total_num_traj "${NUM_TRAJ}" --improved_dir "${IMPROVED_DIR}" --num_threads 4 --traj_length "${TRAJ_LENGTH}" --num_iters "${NUM_ADDITIONAL_ITERS}"
#   echo "--num_seeds ${NUM_SEEDS} --seed_batch_nr ${SEED_BATCH_NR} --dataset_dir ${DATASET_DIR} --total_num_traj ${NUM_TRAJ} --improved_dir ${IMPROVED_DIR} --num_threads 4 --traj_length ${TRAJ_LENGTH} --num_iters ${NUM_ADDITIONAL_ITERS}"
    python -m abspibb.exec_epidem.step2_spibb_step --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --dataset_dir "${DATASET_DIR}" --improved_dir "${IMPROVED_DIR}" --num_threads "${NUM_THREADS}" --num_iters "${NUM_ADDITIONAL_ITERS}" --nwedge "${NWEDGE}"
  else
    # there are some previous iterations
    if ! [ -d "${RESUME_DIR}" ]; then
      echo "Error '${RESUME_DIR}' does not exist."
      exit 1
    fi
    echo "=========================== Resuming SPIBB step ==========================="
    python -m abspibb.exec_epidem.step2_spibb_step --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --dataset_dir "${DATASET_DIR}" --improved_dir "${IMPROVED_DIR}" --num_threads "${NUM_THREADS}" --resume_dir "${RESUME_DIR}" --resume_prev_iter "${PREV_NUM_ITERS}" --num_iters "${NUM_ADDITIONAL_ITERS}" --nwedge "${NWEDGE}"
#    python3.12 -m cProfile -o "./working_dir/spibb_step.prof" -m abspibb.exec_epidem.step2_spibb_step --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --dataset_dir "${DATASET_DIR}" --total_num_traj "${NUM_TRAJ}" --improved_dir "${IMPROVED_DIR}" --num_threads 4 --traj_length "${TRAJ_LENGTH}" --resume_dir "${RESUME_DIR}" --resume_prev_iter "${PREV_NUM_ITERS}" --num_iters "${NUM_ADDITIONAL_ITERS}"
  fi
else
  echo "Using cached improved dir"
fi



if ! [ -d "${IMPROVED_DIR}" ]; then
  echo "Error while creating '${IMPROVED_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${IMPROVED_DIR})" ]; then
  echo "Error while filling '${IMPROVED_DIR}'. Terminating."
  exit 1
fi

if ! [ -d "${IMPROVED_TRAJ_DIR}" ]; then
  echo "Creating improved trajectory dir '${IMPROVED_TRAJ_DIR}'."
  mkdir -p "${IMPROVED_TRAJ_DIR}"
fi

if ! [ "$(ls -A ${IMPROVED_TRAJ_DIR})" ]; then
  echo "=========================== Running improved policy eval step ==========================="
  # run policy evaluation for the improved policies
  #python3.12 -m abspibb.exec_epidem.step3_eval_improved --dataset_dir "${DATASET_DIR}" --dataset_size "${NUM_TRAJ}" --nwedge 10 --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --behaviour_policy_path "${PPO_POLICY_PATH}" --num_threads 4 --traj_length "${TRAJ_LENGTH}" --improved_dir "${IMPROVED_DIR}" --output_dir "${IMPROVED_TRAJ_DIR}" --num_iter "${NEXT_NUM_ITERS}" --num_traj_per_seed 500
  # this one has the behaviour policy commented out in order to use the random policy as the behaviour policy
  if [ "$USE_PPO" -eq 1 ]; then
    python -m abspibb.exec_epidem.step3_eval_improved --dataset_dir "${DATASET_DIR}" --dataset_size "${NUM_TRANSITIONS}" --nwedge "${NWEDGE}" --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --num_threads "${NUM_THREADS}" --improved_dir "${IMPROVED_DIR}" --output_dir "${IMPROVED_TRAJ_DIR}" --num_iter "${NEXT_NUM_ITERS}" --num_traj_per_seed 100 --big_action_space "$USE_BIG_ACTION_SPACE" --behaviour_policy_path "${PPO_POLICY_PATH}"
  else
    python -m abspibb.exec_epidem.step3_eval_improved --dataset_dir "${DATASET_DIR}" --dataset_size "${NUM_TRANSITIONS}" --nwedge "${NWEDGE}" --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --num_threads "${NUM_THREADS}" --improved_dir "${IMPROVED_DIR}" --output_dir "${IMPROVED_TRAJ_DIR}" --num_iter "${NEXT_NUM_ITERS}" --num_traj_per_seed 100 --big_action_space "$USE_BIG_ACTION_SPACE"
  fi
else
  echo "Using cached trajectories for the improved policy"
fi

if ! [ -d "${IMPROVED_TRAJ_DIR}" ]; then
  echo "Error while creating '${IMPROVED_TRAJ_DIR}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${IMPROVED_TRAJ_DIR})" ]; then
  echo "Error while filling '${IMPROVED_TRAJ_DIR}'. Terminating."
  exit 1
fi

if ! [ -d "${BASELINE_EVAL_TRAJ}" ]; then
  echo "Creating improved trajectory '${BASELINE_EVAL_TRAJ}'."
  mkdir -p "${BASELINE_EVAL_TRAJ}"
fi

if ! [ "$(ls -A ${BASELINE_EVAL_TRAJ})" ]; then
  echo "=========================== Running baseline policy eval step ==========================="
  if [ "$USE_PPO" -eq 1 ]; then
    echo "  -> PPO"
    python -m abspibb.exec_epidem.step4_eval_behaviour --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --num_threads "${NUM_THREADS}" --output_dir "${BASELINE_EVAL_TRAJ}" --num_traj_per_seed 100 --big_action_space "$USE_BIG_ACTION_SPACE" --behaviour_policy_path "${PPO_POLICY_PATH}"
  else
    echo "  -> Random"
    python -m abspibb.exec_epidem.step4_eval_behaviour --num_seeds "${NUM_SEEDS}" --seed_batch_nr "${SEED_BATCH_NR}" --num_threads "${NUM_THREADS}" --output_dir "${BASELINE_EVAL_TRAJ}" --num_traj_per_seed 100 --big_action_space "$USE_BIG_ACTION_SPACE"
  fi
else
  echo "Using cached baseline trajectories"
fi

if ! [ -d "${BASELINE_EVAL_TRAJ}" ]; then
  echo "Error while creating '${BASELINE_EVAL_TRAJ}'. Terminating."
  exit 1
fi

if ! [ "$(ls -A ${BASELINE_EVAL_TRAJ})" ]; then
  echo "Error while filling '${BASELINE_EVAL_TRAJ}'. Terminating."
  exit 1
fi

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
