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

from abspibb.src.epidem_env.abs import abs_env, TransformedState, UniRand

import numpy as np
import pytest
from gymnasium import Env
from stable_baselines3 import PPO

from abspibb.src.epidem_env.epidem_constants import EPIDEM_CONSTANTS
from abspibb.test.conftest import get_test_root

def test_policy_shapes_random():
    """
        In the past there were some problems with state shapes not being compatible with the policy.
        This is a small test to see if the current default state (i.e., the initial state) "fits into" the policy.

        This uses the UniRand policy.
    """
    env: Env = abs_env(small_action_space=True, traj_length=27)
    ppo: UniRand = UniRand(env)
    seed = 50
    ppo.set_random_seed(seed=seed)
    s, _ = env.reset(seed=seed)
    assert isinstance(s, TransformedState)

    # if the shape is not correct, then this statement fails.
    action = ppo.predict(s.abstract_state)


def test_policy_shapes_ppo():
    """
        In the past there were some problems with state shapes not being compatible with the policy.
        This is a small test to see if the current default state (i.e., the initial state) "fits into" the policy.

        This uses the PPO policy and the old 27 actions.
    """
    env: Env = abs_env(small_action_space=False, traj_length=EPIDEM_CONSTANTS.num_weeks)
    ppo: PPO = PPO.load(get_test_root() / "test_cases" / "ppo_epi_a27.zip")
    seed = 50
    ppo.set_random_seed(seed=seed)
    s, _ = env.reset(seed=seed)
    assert isinstance(s, TransformedState)

    # if the shape is not correct, then this statement fails.
    action = ppo.predict(s.abstract_state)


