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

import pickle
from pathlib import Path
import platform

import numpy as np
import pytest
from gymnasium import Env
from stable_baselines3 import PPO

from abspibb.src.epidem_env.abs import abs_env, set_seed_numba
from abspibb.src.epidem_env.dataset.epidem_dataset_gen_traj import create_epi_dataset
from abspibb.src.epidem_env.epidem_constants import EPIDEM_CONSTANTS
from abspibb.src.epidem_env.dataset.epidem_dataset import write_epidem_dataset, read_epidem_dataset
from abspibb.test.conftest import get_test_root



@pytest.mark.skipif(platform.system() != "Darwin",
                    reason="the PPO.predict() function seems to work differently on Ubuntu.")
@pytest.mark.parametrize("seed", [1, 2, 2349])
def test_epi_dataset_gen(seed: int):
    """
        Test to verify that the epidemiological dataset generation is working as expected.
    """
    np.random.seed(seed)
    set_seed_numba(seed)

    traj_length = EPIDEM_CONSTANTS.num_weeks

    num_sims: int = 50
    env: Env = abs_env(small_action_space=False, traj_length=traj_length)
    ppo: PPO = PPO.load(get_test_root() / "test_cases" / "ppo_epi_a27")
    ppo.set_random_seed(seed=seed)

    dataset = create_epi_dataset(env=env, ppo=ppo, num_traj=num_sims, seed=seed, traj_length=traj_length-1,
                                 num_oversample=0)

    reached_states = dataset.reached_states
    transitions = dataset.transitions
    rewards = dataset.rewards

    with open(get_test_root() / "test_cases" / f"regression_test_transitions_seed{seed}.pickle", "rb") as t_count_file:
        expected_transitions = pickle.load(file=t_count_file)

    with open(get_test_root() / "test_cases" / f"regression_test_rewards_seed{seed}.pickle", "rb") as reward_file:
        expected_rewards = pickle.load(file=reward_file)

    with open(get_test_root() / "test_cases" / f"regression_test_reached_seed{seed}.pickle", "rb") as reward_file:
        expected_reached_states = pickle.load(file=reward_file)

    assert transitions.shape == expected_transitions.shape, f"Error: {transitions.shape} != {expected_transitions.shape}"
    assert rewards.shape == expected_rewards.shape, f"Error: {rewards.shape} != {expected_rewards.shape}"

    assert np.allclose(expected_transitions, transitions), "Error: transitions differ."
    assert np.allclose(expected_rewards, rewards), "Error: rewards differ."
    assert expected_reached_states.keys() == reached_states.keys(), "Error: keys of reached states differ."
    assert all(np.allclose(expected_reached_states[k], reached_states[k]) for k in reached_states.keys()), \
        "Error: reached states differ."


@pytest.mark.skipif(platform.system() != "Darwin",
                    reason="the PPO.predict() function seems to work differently on Ubuntu.")
@pytest.mark.parametrize("seed", [1, 2, 2349])
def test_epi_dataset_gen_loop(seed: int):
    """
        Test to verify that dataset generation can happen properly inside a loop. This ensures
        that every time we re-run the loop and re-set the seed, that the dataset generation respects
        this and does not use any "leftover" state from the previous iteration.
    """

    repeat = 3

    for _ in range(repeat):
        np.random.seed(seed)
        set_seed_numba(seed)

        traj_length = EPIDEM_CONSTANTS.num_weeks

        num_sims: int = 50
        env: Env = abs_env(small_action_space=False, traj_length=traj_length)
        ppo: PPO = PPO.load(get_test_root() / "test_cases" / "ppo_epi_a27")
        ppo.set_random_seed(seed=seed)

        dataset = create_epi_dataset(env=env, ppo=ppo, num_traj=num_sims, seed=seed, traj_length=traj_length-1,
                                 num_oversample=0)

        reached_states = dataset.reached_states
        transitions = dataset.transitions
        rewards = dataset.rewards

        with open(get_test_root() / "test_cases" / f"regression_test_transitions_seed{seed}.pickle", "rb") as t_count_file:
            expected_transitions = pickle.load(file=t_count_file)

        with open(get_test_root() / "test_cases" / f"regression_test_rewards_seed{seed}.pickle", "rb") as reward_file:
            expected_rewards = pickle.load(file=reward_file)

        with open(get_test_root() / "test_cases" / f"regression_test_reached_seed{seed}.pickle", "rb") as reward_file:
            expected_reached_states = pickle.load(file=reward_file)

        assert transitions.shape == expected_transitions.shape, f"Error: {transitions.shape} != {expected_transitions.shape}"
        assert rewards.shape == expected_rewards.shape, f"Error: {rewards.shape} != {expected_rewards.shape}"

        assert np.allclose(expected_transitions, transitions), "Error: transitions differ."
        assert np.allclose(expected_rewards, rewards), "Error: rewards differ."
        assert expected_reached_states.keys() == reached_states.keys(), "Error: keys of reached states differ."
        assert all(np.allclose(expected_reached_states[k], reached_states[k]) for k in reached_states.keys()), \
            "Error: reached states differ."


def test_epi_dataset_io(tmp_path: Path):
    """
        Test the reading and writing of epidemiological dataset files.
    """
    # set up environment
    seed = 5

    np.random.seed(seed)
    set_seed_numba(seed)

    num_sims: int = 50
    env: Env = abs_env(small_action_space=False)
    ppo: PPO = PPO.load(get_test_root() / "test_cases" / "ppo_epi_a27")
    ppo.set_random_seed(seed=seed)

    # generate data
    dataset = create_epi_dataset(env=env, ppo=ppo, num_traj=num_sims, seed=seed, traj_length=4-1,
                                 num_oversample=0)

    # write dataset
    dataset_path = tmp_path / "temp_dataset"
    write_epidem_dataset(file=dataset_path, data=dataset)

    # read dataset
    read_dataset = read_epidem_dataset(file=dataset_path)

    # shapes can be (N, 1) and (N,) and that causes errors...
    if len(read_dataset.transitions.shape) < len(dataset.transitions.shape):
        read_dataset.transitions.shape = tuple([*read_dataset.transitions.shape, 1])

    if len(read_dataset.rewards.shape) < len(dataset.rewards.shape):
        read_dataset.rewards.shape = tuple([*read_dataset.rewards.shape, 1])

    # assert equality
    # commented out since shapes can be (N, 1) and (N,) and that causes errors...
    assert dataset.transitions.shape == read_dataset.transitions.shape, \
        f"Error: {dataset.transitions.shape} != {read_dataset.transitions.shape}"
    assert dataset.rewards.shape == read_dataset.rewards.shape, \
        f"Error: {dataset.rewards.shape} != {read_dataset.rewards.shape}"

    assert np.allclose(dataset.transitions, read_dataset.transitions), "Error: transitions differ."
    assert np.allclose(dataset.rewards, read_dataset.rewards), "Error: rewards differ."
    assert dataset.reached_states.keys() == read_dataset.reached_states.keys(), "Error: keys of reached states differ."
    assert all(np.allclose(dataset.reached_states[k], read_dataset.reached_states[k])
               for k in dataset.reached_states.keys()), "Error: reached states differ."
