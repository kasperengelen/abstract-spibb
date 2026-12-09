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

EXPERIMENT_NAME="epidem_rand_a8_seeds5678"
BATCH_NR=1
NUM_TRAJ=30000
TRAJ_LENGTH=26
PREV_NUM_ITERS=0
NUM_ADDITIONAL_ITERS=50
NUM_THREADS=4
PPO_BASELINE=0
BIG_ACTION_SPACE=0

#./run_epidem_generic.sh <EXPERIMENT_NAME> <BATCH_NR> <NUM_TRAJ> <TRAJ_LENGTH> <PREV_NUM_ITERS> <NUM_ADDITIONAL_ITERS> <NUM_THREADS> <PPO_BASELINE> <BIG_ACTION_SPACE>
./local_scripts/epidem/run_epidem_generic.sh "${EXPERIMENT_NAME}" "${BATCH_NR}" "${NUM_TRAJ}" "${TRAJ_LENGTH}" "${PREV_NUM_ITERS}" "${NUM_ADDITIONAL_ITERS}" "${NUM_THREADS}" "${PPO_BASELINE}" "${BIG_ACTION_SPACE}"
