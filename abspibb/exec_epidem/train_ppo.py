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

import argparse

from pathlib import Path
from typing import Any, SupportsFloat

import gymnasium
import numpy as np
import stable_baselines3
from stable_baselines3 import PPO
from abspibb.src.epidem_env.abs import abs_env, TransformedState
from gymnasium import Env
from stable_baselines3.common import env_checker



class UnscrewEnvWrapper(gymnasium.Env):
    """
        Small wrapper environment to make the epidem gym env compatible with PPO.

        This is because our modifications to the epidem gym causes states to be represented by TransformedState objects,
        which is not allowed according to the official specification.
    """
    def __init__(self, env: Env):
        self.env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        s, info = self.env.reset(seed=seed, options=options)
        assert isinstance(s, TransformedState)
        s = s.abstract_state
        assert isinstance(s, np.ndarray)
        return s, info

    def step(self, action) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        """
            Returns ()
        """
        s, r, d, trunc, info = self.env.step(action)
        assert isinstance(s, TransformedState)
        return s.abstract_state, r, d, trunc, info


def main():
    parser = argparse.ArgumentParser(
        prog="Utility to train the PPO policy.",
        description="")

    parser.add_argument("--big_action_space", action="store_true",
                        help="Use the full 27 action space. Otherwise the smaller 8 action space is used.")
    args = parser.parse_args()

    if args.big_action_space:
        print("Training PPO policy with big action space.")
        env: Env = abs_env(small_action_space=False)
        output_dir: Path = Path("./experiment_data/ppo_epi_a27.zip")
    else:
        print("Training PPO policy with small action space.")
        env: Env = abs_env(small_action_space=True)
        output_dir: Path = Path("./experiment_data/ppo_epi_a8.zip")

    env = UnscrewEnvWrapper(env)
    # assert env_checker.check_env(env, warn=False, skip_render_check=True)

    ppo = PPO("MlpPolicy", env,
              verbose=1,
              normalize_advantage=False)

    print("Learning PPO for 15000 time-steps.")
    ppo.learn(total_timesteps=15_000)

    print(f"Saving PPO policy to {output_dir}.")
    ppo.save(output_dir)


if __name__ == "__main__":
    main()
