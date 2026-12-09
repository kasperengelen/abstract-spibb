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


import datetime
import random
from dataclasses import dataclass
from typing import Union, Optional

import numpy as np
import scipy as sp
import sys

import torch
from gymnasium import Env
from gymnasium.wrappers import TimeLimit, TransformObservation
from gymnasium.spaces import Box

from abspibb.src.epidem_env.epidem_constants import EPIDEM_CONSTANTS
from gym_covid.envs import create_env, until_2020_09_01, discretize_actions
from numba import jit
from stable_baselines3 import PPO

from abspibb.src.epidem_env.dataset.epidem_dataset import read_epidem_dataset
from abspibb.src.spibb.Policy import Policy
from gym_covid.scenarios.run import plot_simulation, plot_smaller
import pickle
from pathlib import Path

# the original observation space is composed of
# (1) days per timestep x compartments x age_groups
# (2) a boolean array for holidays per day
# (3) the previous action
#
# As per section 4 in the AAAI submission titled
#
# Safe Policy Improvement From Abstracted Observations:
# Reliable Offline Reinforcement Learning at Scale
#
# we simplify observations via abstraction:
# (abs1) we collapse all age groups to school and above + take the
# median of the 7 days too + SEIR compartments only + normalize to
# tens place (nearest integer)
obs_space = Box(low=np.zeros((4, 2)),
                high=np.tile(99, (4, 2)),
                dtype=np.int64)

@dataclass
class TransformedState:
    abstract_state: np.ndarray
    concrete_state_last_day: np.ndarray  # 13 compartments x 10 age groups

    def __hash__(self):
        return hash(tuple(self.abstract_state.flatten().tolist()))


def obs_trans(original: tuple[np.ndarray, np.ndarray, np.ndarray]) -> TransformedState:
    """
        Map the concrete states into abstract observations.

        NOTE: the "original" is the state. It MUST be a concrete state!
        NOTE: the "original" is a tuple (pop, events, action). We ONLY return the abstracted population.
    """

    assert isinstance(original, tuple)
    assert len(original) == 3
    assert isinstance(original[0], np.ndarray)  # population
    assert isinstance(original[1], np.ndarray)
    assert isinstance(original[2], np.ndarray)

    pop, _, _ = original
    assert pop.shape == (7, 13, 10)  # 7 days x 13 compartments x 10 age groups

    # First, we merge compartments into S, E, I, R only
    # print("POP SHAPE:", pop.shape)
    Spop = pop[:, 0]
    Epop = pop[:, 1]
    Ipop = pop[:, 2:7].sum(axis=1)  # sum over the "2:7"
    Rpop = pop[:, 8:10].sum(axis=1)  # sum over the 8:10
    assert Spop.shape == (7, 10), f"Error: got shape {Spop.shape}"
    assert Epop.shape == (7, 10), f"Error: got shape {Epop.shape}"
    assert Ipop.shape == (7, 10), f"Error: got shape {Ipop.shape}"
    assert Rpop.shape == (7, 10), f"Error: got shape {Rpop.shape}"

    # Now we merge age groups into school age (including uni) and older
    # otherwise
    Spop = np.stack([Spop[:, :3].sum(axis=1),
                     Spop[:, 3:].sum(axis=1)],
                    axis=1)
    Epop = np.stack([Epop[:, :3].sum(axis=1),
                     Epop[:, 3:].sum(axis=1)],
                    axis=1)
    Ipop = np.stack([Ipop[:, :3].sum(axis=1),
                     Ipop[:, 3:].sum(axis=1)],
                    axis=1)
    Rpop = np.stack([Rpop[:, :3].sum(axis=1),
                     Rpop[:, 3:].sum(axis=1)],
                    axis=1)
    assert Spop.shape == (7, 2)
    assert Epop.shape == (7, 2)
    assert Ipop.shape == (7, 2)
    assert Rpop.shape == (7, 2)

    # We remove days of the week by taking the median
    Spop = np.median(Spop, axis=0)
    Epop = np.median(Epop, axis=0)
    Ipop = np.median(Ipop, axis=0)
    Rpop = np.median(Rpop, axis=0)
    assert Spop.shape == (2,)
    assert Epop.shape == (2,)
    assert Ipop.shape == (2,)
    assert Rpop.shape == (2,)

    # And we scale down to tens places
    def safe_floor_div(a):
        if np.max(a) == 0:
            return a
        else:
            return np.floor_divide(a * 99, np.max(a))

    Spop = safe_floor_div(Spop)
    Epop = safe_floor_div(Epop)
    Ipop = safe_floor_div(Ipop)
    Rpop = safe_floor_div(Rpop)
    assert Spop.shape == (2,) and np.max(Spop) < 100
    assert Epop.shape == (2,) and np.max(Epop) < 100
    assert Ipop.shape == (2,) and np.max(Ipop) < 100
    assert Rpop.shape == (2,) and np.max(Rpop) < 100

    # For our final trick, we stack things into a single array
    res = np.stack([Spop, Epop, Ipop, Rpop], axis=0)
    assert res.shape == (4, 2)  # 4 compartments x 2 age groups
    return TransformedState(abstract_state=res.astype(np.int64), concrete_state_last_day=pop[-1])


def abs_env(small_action_space: bool, traj_length: int = None) -> Env:

    # all environments are based on the continuous MDP
    env = create_env(
        env_type="Binomial",
        discrete_actions=False, # we pass False, since we will add our own discretization
        simulate_lockdown=False,
        until=until_2020_09_01,
        budget=None
    )

    # action values:
    #   0 => fully closed
    #   1 => no restriction

    # determines which action discretisation is applied
    if small_action_space:
        print("Using small action space.")
        env = discretize_actions(
            env=env,
            work=np.array([0, 60]) / 100,
            school=np.array([0, 100]) / 100,
            leisure=np.array([30, 90]) / 100
        )

        try:
            from gym_covid.envs.discrete_actions import DiscreteAction
            env_internal = env
            assert isinstance(env_internal, DiscreteAction), \
                f"Error: expected object of type 'DiscreteAction' but got: '{type(env_internal)}'"
            assert env_internal.action_map is not None, "Error: 'action_map' is not defined."
            assert env_internal.action_map.shape[0] == EPIDEM_CONSTANTS.num_actions_small, "Error: invalid actions."
            num_actions = EPIDEM_CONSTANTS.num_actions_small
        except Exception as e:
            print(str(e))
            print("Error: 'action_map' is not defined in the environment.")
            exit(1)
    else:
        print("Using big action space.")
        env = discretize_actions(env=env)  # default discretization
        try:
            from gym_covid.envs.discrete_actions import DiscreteAction
            from gymnasium.wrappers.common import OrderEnforcing, PassiveEnvChecker
            env_internal = env
            # assert isinstance(env_internal, OrderEnforcing), \
            #     f"Error: expected object of type 'OrderEnforcing', got {type(env_internal)}"
            # env_internal = env_internal.env
            # assert isinstance(env_internal, PassiveEnvChecker), \
            #     f"Error: expected object of type 'PassiveEnvChecker', got {type(env_internal)}"
            # env_internal = env_internal.env
            assert isinstance(env_internal, DiscreteAction), \
                f"Error: expected object of type 'DiscreteAction' but got: '{type(env_internal)}'"
            assert env_internal.action_map is not None, "Error: 'action_map' is not defined."
            assert env_internal.action_map.shape[0] == EPIDEM_CONSTANTS.num_actions_large, "Error: invalid actions."
            num_actions = EPIDEM_CONSTANTS.num_actions_large
        except Exception as e:
            print(str(e))
            print("Error: 'action_map' is not defined in the environment.")
            exit(1)

    env.num_actions = num_actions

    if traj_length is not None and traj_length != EPIDEM_CONSTANTS.num_actions_large:
        timesteps = traj_length
    else:
        traj_length = EPIDEM_CONSTANTS.num_actions_large

        # simulation timesteps in weeks
        start = datetime.date(2020, 3, 1)
        end = datetime.date(2020, 9, 5)

        # I know this is weird code, but the trajectory lengths are confusing,
        # so this is a sort of sanity check to ensure that our "magic number"
        # of 27 steps actually corresponds to the computed amount of timesteps
        # for these dates.
        days_per_timestep = 7
        timesteps = round((end - start).days / days_per_timestep)
        assert timesteps == traj_length, f"Timesteps = {timesteps}"

    # apply timestep limit to environments
    env = TimeLimit(env, timesteps)

    env = TransformObservation(env, obs_trans, obs_space)
    env.num_actions = num_actions

    return env


class WrappedPol:
    """
        Implements an improved policy.
    """
    def __init__(self, old_pol: PPO, better_pol: Policy,
                 reached_states: dict[int, np.ndarray]):
        """
            The "old_pol" will be used in state that were not reached during
            the simulation, the "better_pol" will be used in the states that
            were seen in the dataset.

            The "reached_states" argument encodes which states where seen.
            It is a dict that maps an index to a state.
        """
        self.old_policy = old_pol
        self.new_policy = better_pol
        self.reached = reached_states
        self.state_to_idx = {tuple(s.flatten().tolist()): idx
                             for idx, s in reached_states.items()}

    def predict(self, state: np.ndarray):
        flat_state = tuple(state.flatten().tolist())
        if flat_state not in self.state_to_idx:  # bootstrap then
            # print("Bootstrapping!")
            return self.old_policy.predict(state)
        else:
            idx = self.state_to_idx[flat_state]
            d = self.new_policy.get_distribution_for_state(idx)
            act = list(d.keys())
            probs = list(d.values())
            action = np.random.choice(act, p=probs)
            return action


class UniRand:
    """
        Implements uniformly random policy.
    """
    def __init__(self, env: Env):
        self.env = env
        # print("Created uniform random policy with", self.env.action_space, "actions.")

    def predict(self, state: np.ndarray):
        """
            Uniform over the actions. Ignores the passed state.
        """
        return self.env.action_space.sample()

    def set_random_seed(self, seed: Optional[int] = None) -> None:
        """
        Set the seed of the pseudo-random generators
        (python, numpy, pytorch, gym, action_space)

        :param seed:
        """
        if seed is None:
            return

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.env.action_space.seed(seed)
        self.env.reset(seed=seed)


class SparsePol:
    """
        Encodes a bootstrapped policy. For the reached states,
        the "sparse_pol" is used, for all other states "old_pol" is used.
    """
    def __init__(self, old_pol: Union[UniRand, PPO], sparse_pol, reached_states):
        self.sparse_pol = sparse_pol
        self.old_policy = old_pol
        self.reached = reached_states
        self.state_to_idx = {tuple(s.flatten().tolist()): idx
                             for idx, s in reached_states.items()}

        self.reset_stats()

    def reset_stats(self):
        """
            Reset the bootstrap percentage counter.
        """
        self.bootstrapped_predictions = []
        self.num_predictions = 0

    def get_booststrapped_steps(self) -> list[int]:
        """
            Retrieve a list that indicates for every prediction whether the old policy was used (true) or not (false).
        """
        return self.bootstrapped_predictions

    def predict(self, state: np.ndarray):
        flat_state = tuple(state.flatten().tolist())
        if flat_state not in self.state_to_idx:  # bootstrap then
            # print("Bootstrapping! ", type(self.old_policy))

            # keep track of the predictions that were bootstrapped
            self.bootstrapped_predictions.append(self.num_predictions)
            self.num_predictions += 1  # prediction was made

            return self.old_policy.predict(state)
        else:
            idx = self.state_to_idx[flat_state]
            probs = self.sparse_pol[idx].toarray().flatten()
            probs = probs / probs.sum()
            # print(f"Shape probs is {probs.shape}, sum = {probs.sum()}")
            act = list(range(len(probs)))
            action = np.random.choice(act, p=probs)

            self.num_predictions += 1  # prediction was made
            return action

    def set_random_seed(self, seed: Optional[int] = None) -> None:
        self.old_policy.set_random_seed(seed)
        np.random.seed(seed)  # we use np.random.choice


def predict_dist(model: PPO, state) -> list[float]:
    obs = model.policy.obs_to_tensor(state)[0]
    dis = model.policy.get_distribution(obs)
    probs = dis.distribution.probs[0]
    probs_cpu = probs.cpu()
    probs_np = probs_cpu.detach().numpy()
    return probs_np.tolist()

import numpy as np


@jit(nopython=True)
def set_seed_numba(seed):
    np.random.seed(seed)

