# Abstract SPIBB

Implementation for the paper "Safe Policy Improvement From Abstracted Observations: Reliable Offline Reinforcement 
Learning at Scale". In this README you will find useful information on how to reproduce the experiments from our
paper.

## Compatibility

The scripts in this project make use of Python 3.12 by invoking the `python` command.
Additionally, we use Julia 1.12 through the `julia` command. 
If you run the code locally, then we recommend using a [uv](https://docs.astral.sh/uv/) virtual environment for the
Python packages.
We recommend using the files `requirements_312_classic.txt` and `requirements_312_epidem.txt` to install
the requirements of the classical and epidemiology benchmarks, respectively.

In case of compatibility issues:
- other Python versions might also work,
- a plain venv with pip (or a conda environment) might work instead of the uv environment,
- the file `requirements_312_merged.txt` contains all packages of the other two requirements file without the 
version numbers and can thus be used if needed.


## Quick overview of commands to run a (very) small example

Classic benchmarks:
```
uv venv .venv_312_classic --python 3.12
source .venv_312_classic/bin/activate
uv pip install -r requirements_312_classic.txt
./local_scripts/classic/run_small_example_waterfall.sh
```

Initialise the Julia subproject from the project root:
```bash
julia --project=./juliaSolver -e 'using Pkg; Pkg.instantiate()'
```

Epidem benchmarks:
```
uv venv .venv_312_epidem --python 3.12
source .venv_312_epidem/bin/activate
uv pip install -r requirements_312_epidem.txt
./local_scripts/epidem/run_epidem_small.sh 
```

Unittests:
```
uv venv .venv_312_epidem --python 3.12
source .venv_312_epidem/bin/activate
uv pip install -r requirements_312_epidem.txt
python -m pytest abspibb/test
```

## Classic benchmarks

The classical benchmarks are the Waterfall benchmark and Rock-paper-scissors (RPS) benchmarks. The waterfall benchmark
is defined in the file `abspibb/src/benchmarks/benchmark_waterfall.py` together with its abstractions. 
The RPS benchmark can be found in `abspibb/src/benchmarks/benchmark_rps.py`.

The classic benchmarks require Python 3.12 together with the packages listed in `requirements_312_classic.txt`. 
The experiments will run on 4 different threads, in order to leverage the multiprocessor capabilities of 
your workstation.

In the subdirectories of the folder `experiment_data` there is a JSON file for each of the benchmarks. 
These "generation specifications" contain various values for different experimental hyperparameters. 
When running the experiments for a classic benchmark, our tool will iterate over all possible combinations of values, 
and run experiments for those combinations of hyperparameters.

### Running a small example of the classic benchmarks

The full experiments in the paper took multiple hours to run. For convenience, a smaller experiment has been prepared.
After installing Python 3.12 and the requirements in `requirements_312_classic.txt`, 
the experiment can be run with the following shell script:

```bash
./local_scripts/classic/run_small_example_waterfall.sh
```

During the experiment, a directory `working_dir` with a subdirectory `small_example_waterfall` will be created. Inside,
you can find the following file structure:
- `benchmarks`: the MDP, abstractions, policies, baselines,
- `specifications`: the experimental specifications (JSON files with experimental hyperparameters),
- `datasets`: the generated datasets with transitions and rewards,
- `improved`: the improved policies, produced by the policy iteration,
- `results`: CSV files with experimental data (dataset size, seed, expected reward, ...),
- `plots`: the plots, in the same format as in the paper.

### Running the classic benchmarks

In order to re-produce the exact experiments of the paper, there are different shell scripts available in the
directory `local_scripts/classic/`. Each of the shell scripts runs the full experiments of one of the benchmarks.

During the experiment, a directory `working_dir` with a subdirectory with the name of the benchmark will be created. 
Inside, you can find the following file structure:
- `benchmarks`: the MDP, abstractions, policies, baselines,
- `specifications`: the experimental specifications (JSON files with experimental hyperparameters),
- `datasets`: the generated datasets with transitions and rewards,
- `improved`: the improved policies, produced by the policy iteration,
- `results`: CSV files with experimental data (dataset size, seed, expected reward, ...),
- `plots`: the plots, in the same format as in the paper.

### Computing the abstract bounds

In lemma 2.3 we demonstrate the effect of the quality of the abstraction on the value of the MDP. This involves
two values $\eta_P$ and $\eta_R$. We have implemented a utility to compute upper bounds on those values.

For example, to compute the bounds for the second abstraction of the `waterfall_small` benchmark, 
up to 1/(2^10) precision, we can use the command:
```bash
python -m abspibb.exec.get_abstraction_bounds --benchmark "waterfall_small_new" --tol 10
```

In the standard output you will see how the binary search converges to values for $\eta_P$ and $\eta_R$.

## Epidemiology benchmark

The epidemiology benchmark can be run with Python 3.12 and the requirements in `requirements_312_epidem.txt`. Note
that these requirements are more extensive than the ones for the classic benchmarks and take longer to install.

The experimental pipeline of the epidemiology experiment is coded in the directory `abspibb/exec_epidem/` and the
code for the associated MLE-estimation, policy iteration, etc. can be found in the directory `abspibb/src/epidem_env`.

In the directory `experiment_data` there are files `ppo_epi_a8.zip` and `ppo_epi_a27.zip` that are required for these experiments.
These files contain the PPO behaviour policies, as described in the paper.

### Running a small example of the epidemiology benchmark

The full epidemiology experiments requires multiple hours, even longer than the classic benchmarks.
For convenience, a smaller-scale experiment can be run. After installing Python 3.12 and the requirements in 
`requirements_312_epidem.txt`, the experiment can be run with the following shell script:

```bash
./local_scripts/epidem/run_epidem_small.sh
```

During the experiment, a directory `working_dir` with a subdirectory named `epidem_small` will be created. 
Inside, you can find the following file structure:
- `datasets`: the generated datasets,
- `improved_maxIter5`: the experimental specifications (JSON files with experimental hyperparameters),
- `improvedTraj_maxiter5`: the generated datasets with transitions and rewards,
- `improved`: the improved policies, produced by the policy iteration,
- `results`: CSV files with experimental data (dataset size, seed, expected reward, ...),
- `plots`: the plots, in the same format as in the paper.

### Running the full epidemiology benchmark

In order to re-produce the results of the paper, you can install Python 3.12 and the packages in 
`requirements_312_epidem.txt` and run one of the shell scripts provided:

A very small example to ensure that everything works:
```bash
./local_scripts/epidem/run_epidem_small.sh
```

Seeds 1,2,3,4 with a PPO baseline for the environment with 8 actions:
```bash
./local_scripts/epidem/run_epidem_ppo_a8_batch0.sh
```

Seeds 5,6,7,8 with a PPO baseline for the environment with 8 actions:
```bash
./local_scripts/epidem/run_epidem_ppo_a8_batch1.sh
```

Seeds 1,2,3,4 with a uniform random baseline for the environment with 8 actions:
```bash
./local_scripts/epidem/run_epidem_rand_a8_batch0.sh
```


Seeds 5,6,7,8 with a uniform random baseline for the environment with 8 actions:
```bash
./local_scripts/epidem/run_epidem_rand_a8_batch1.sh
```

A maximum of 50 SPIBB iterations is permitted, but in practice only 3 to 5 iterations will take place.

During the experiment, a directory `working_dir` with a subdirectory named `epidem_small` will be created. 
Inside, you can find the following file structure:
- `datasets`: the generated datasets,
- `improved_maxIter50`: the improved policies, produced by the policy iteration,
- `improvedTraj_maxiter50`: trajectories generated using the improved policies, this is the result of the policy evaluation step,
- `baselineTraj`: trajectories generated using the baseline policy, this is the result of the policy evaluation step,
- `results`: CSV files with experimental data (dataset size, seed, expected reward, ...),
- `plots_baseline`: the plots of the baseline policy, in the same format as in the paper,
- `plots_maxiter50`: the plots of the improved policies, in the same format as in the paper,
- `summary_stats`: a JSON and CSV file with various statistics, as reported in the paper.

### Some technical notes

The entire epidemiology SPIBB pipeline is implemented in `./local_scripts/epidem/run_epidem_generic.sh`. This will invoke the following steps:
- step 0: generating datasets,
- step 1: computing some nwedge statistics,
- step 2: SPIBB step, where the improved policy is computed
- step 3: evaluation generating trajectories using the improved policy)
- step 4: evaluation of the baseline policy
- step 5: plotting the evaluated trajectories and storing the associated statistics in a JSON file
- step 6: plotting the averages over all trajectories and storing the associated statistics in a JSON file
- step 7: computing a CSV and JSON of all statistics (both baseline and improved)

Note that steps 0 and 3 are multithreaded. That is, each call to the utility processes a batch of seeds. Via the CLI
one can specify a "seed_batch_nr" {0, ..., num_batches-1} and "num_seeds" which specifies the number of seeds to
be processed in this batch. The seeds of the batch are then {batch_nr * seeds_per_batch + 1, ..., batch_nr * seeds_per_batch + seeds_per_batch}.

### Training the PPO policy

To train the PPO policy for the 8-action environment:
```
python -m abspibb.exec_epidem.train_ppo
```
This stores the policy in `./experiment_data/ppo_epi_a8.zip`.

To train the PPO policy for the 27-action environment:
```
python -m abspibb.exec_epidem.train_ppo --big_action_space
```
This stores the policy in `./experiment_data/ppo_epi_a27.zip`.

## Running unit-tests

Multiple unit-tests have been provided, including an end-to-end test that verifies the integrity of the 
classic benchmark pipeline. To run the tests, install Python 3.12 and the requirements in `requirements_312_classic.txt` 
and `requirements_312_epidem.txt`.

The tests can be invoked using the following command:
```bash
python -m pytest abspibb/test
```

## Experimental data

In the folder `experimental_data`:
- `epidem`: improved policies of the epidemiology benchmark, after 70 steps of policy iteration,
- `rps_a`: results of policy evaluation, and the specification generation JSON for the big RPS benchmark,
- `rps_b`: results of policy evaluation, and the specification generation JSON for the medium RPS benchmark,
- `rps_c`: results of policy evaluation, and the specification generation JSON for the small RPS benchmark,
- `waterfall_big`: results of policy evaluation, and the specification generation JSON for the big waterfall benchmark,
- `waterfall_small`: results of policy evaluation, and the specification generation JSON for the small waterfall benchmark,
- `ppo_epi_a8.zip`: the behaviour policy for the epidemiology experiments,
- `ppo_epi_a27.zip`: the behaviour policy for the epidemiology experiments.

## Some technical notes regarding the experimental setup for classic benchmarks

This section is a technical section on the experimental pipeline for classic benchmarks. It can be ignored.

For each benchmark there is an "experiment specification generator" `ExperimentSpecGenerator`. This then
produces multiple `ExperimentSpecList` objects, each of which is basically a list of `ExperimentSpecification` objects.
Each `ExperimentSpecification` contains the necessary parameters for a single experiment.

The experiment specification generator contains a few parameters and domains for those parameters. The generation
utility `generate_experiments()` takes the cartesian products of those domains. Each element of that cartesian product
results in a `ExperimentSpecification` object.

There is also the concept of "batches". In order to properly parallelize the experiments, the lists of experiments
are divided across multiple batches. Each "batch" corresponds to a single `ExperimentSpecList`. All experiments
that belong to the same seed are also guaranteed to be part of the same batch. Each batch is intended to be processed
by a single super-computer node (i.e., one workstation).

When a node receives a batch, the batch is then subdivided into work-packages. The number of work-packages is twice
the number of threads. Except, if there is a single thread, then there is also a single work-package. The different
threads on that node then process the different work-packages. All experiments with the same seed are guaranteed
to be in the same work-package. Also, for a given seed, all "abstract" experiments and "concrete" experiments are
guaranteed to be consecutive. This means that abstract and concrete experiments are not interleaved. This is to ensure
efficiency: everytime we switch between seeds or between abstract and concrete experiments, the transitions in the
dataset have to be re-counted.

For efficiency reasons, the experiments are also sorted by number of trajectories. Therefore, the transitions can
be counted incrementally, with the next experiment building upon the counts of the previous experiment.
