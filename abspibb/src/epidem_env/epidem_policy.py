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


from pathlib import Path
from typing import Optional

import numpy as np
from scipy.sparse import coo_matrix
from stable_baselines3 import PPO

from abspibb.src.epidem_env.abs import  predict_dist


def _epidem_action_prob_iterator_(ppo: PPO, reached_states: dict[int, np.ndarray]):
    """
        Iterator over (s,a,prob) values.
    """
    for s, nda_encoding in reached_states.items():
        # for a, prob in predict_dist(model=ppo, state=nda_encoding).items():
        for a, prob in enumerate(predict_dist(model=ppo, state=nda_encoding)):
            if prob > 0:
                yield s, a, prob


def _uniform_action_prob_iterator_(num_states: int, num_actions: int):
    """
        Iterate over all state-action pairs and their probabilities. The action probabilities are uniformly distributed:
    """

    for s in range(num_states):
        action_prob = 1/num_actions
        for a in range(num_actions):
            yield s, a, action_prob


def get_epidem_behaviour_policy(behaviour_policy_path: Optional[Path], reached_states: dict[int, np.ndarray],
                                num_actions: Optional[int] = None):
    """
        This goes over all states in the dataset, and then uses
        the PPO policy to get action probabilities for that state. The returned policy no longer uses
        PPO, but instead stores the probabilities.

        The "reached_states" argument maps the state integer identifier to an ndarray that encodes the original
        state encoding the epidem model.
    """
    if behaviour_policy_path is None:
        num_states = len(reached_states)
        assert num_actions is not None, "Error, number of actions must be known to create uniform distribution."

        values = list(_uniform_action_prob_iterator_(num_states=num_states, num_actions=num_actions))

        # we iterate over all values, and then construct s,a, and p sequences from them.
        #   These will be passed to the parse thingy
        states = list(map(lambda x: x[0], values))
        actions = list(map(lambda x: x[1], values))
        probs = list(map(lambda x: x[2], values))

        policy_matrix = coo_matrix((probs, (states, actions))).tocsr()

        return policy_matrix

    else:
        # load environments and behavioural policy
        ppo: PPO = PPO.load(behaviour_policy_path)

        values = list(_epidem_action_prob_iterator_(ppo=ppo, reached_states=reached_states))

        # we iterate over all values, and then construct s,a, and p sequences from them.
        #   These will be passed to the parse thingy
        states = list(map(lambda x: x[0], values))
        actions = list(map(lambda x: x[1], values))
        probs = list(map(lambda x: x[2], values))

        policy_matrix = coo_matrix((probs, (states, actions))).tocsr()

        return policy_matrix
