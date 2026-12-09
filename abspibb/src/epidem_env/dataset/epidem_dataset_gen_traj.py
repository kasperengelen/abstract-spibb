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

from collections import defaultdict, Counter
from dataclasses import asdict
from typing import Union, Optional

import numpy as np
from stable_baselines3 import PPO
from abspibb.src.epidem_env.abs import UniRand, TransformedState

from stable_baselines3.common.base_class import SelfBaseAlgorithm
from abspibb.src.epidem_env.dataset.epidem_dataset import EpidemDataset
from gymnasium import Env

from abspibb.src.epidem_env.dataset.epidem_dataset_gen import apply_policy, sample_transition
from abspibb.src.epidem_env.dataset.epidem_dataset_stats import get_epi_data_from_single_day_state, get_summary_stats, \
    WeekInfo
from abspibb.src.epidem_env.epidem_constants import EPIDEM_CONSTANTS


def create_epi_dataset(env: Env, ppo: SelfBaseAlgorithm,
                       num_traj: int, seed: int, traj_length: int, num_oversample: int) -> EpidemDataset:
    """
        Generate an epidemiology dataset. The resulting transitions and
        rewards are in numpy format.  A dictionary that maps state identifiers
        to states is also returned, this contains only the states that were
        reached during the simulation.

        If 'ppo' is None, then a uniform random policy is used.
    """
    #
    # num_oversample=50

    reached = dict()
    transitions = []
    assert env.num_actions in {EPIDEM_CONSTANTS.num_actions_large, EPIDEM_CONSTANTS.num_actions_small}, \
        "Error, expected 8 or 27 actions"


    counter = Counter()
    reach_states_concrete = dict()
    for i in range(num_traj):
        if i % 500 == 0:
            print(f"Seed={seed}: Done {i} / {num_traj}")
        states, ts = sample_trajectory(env=env, pol=ppo, reach_states=reached, seed=seed, traj_length=traj_length+1,
                                       counter=counter, reach_states_concrete=reach_states_concrete)
        transitions.extend(ts)

        assert len(states) == traj_length * 7, f"Error: got {len(states)} expected {traj_length * 7} "

    print(f"Sampled trajectories with {len(transitions)} transitions.")

    if num_oversample > 0:
        # we now take the top-1000 most common (s,a) pairs
        state_id_to_raw_internal_state = dict()
        most_common = counter.most_common(n=1000)
        print(f"Found {len(most_common)} most common states. Oversampling {num_oversample} times for {env.num_actions} actions.")
        for i, (s, _) in enumerate(most_common):
            if i % 2 == 0:
                print(f"Seed={seed}: Oversampling done {i} / {len(most_common)}")
            # oversample each state
            for a in range(env.num_actions):
                for _ in range(num_oversample):
                    state = reach_states_concrete[s]
                    env.reset(seed=seed, options={"init_state": state})
                    sample_transition(action=a, env=env, transitions=transitions,
                                      state_id_to_raw_internal_state=state_id_to_raw_internal_state, states=list(),
                                      previous_state=None,  reach_states=reached, prev_state_id=s,
                                      reach_states_concrete=None, counter=None)

    print(f"Now have {len(transitions)} transitions.")

    ts = np.array([x[:3] for x in transitions])
    rs = np.array([x[3] for x in transitions])[:, np.newaxis]

    # Let's flip the reached dictionary since it's never used again in this
    # direction
    reached = {v: np.array(k).reshape((4, 2))
               for k, v in reached.items()}

    metadata = {
        "seed": seed,
        "num_actions": env.num_actions,
        # "weekly_info": [asdict(week_info) for week_info in week_infos],
    }

    return EpidemDataset(transitions=ts, rewards=rs, reached_states=reached, metadata=metadata)


def sample_trajectory(env: Env, pol: Union[PPO, UniRand],
        traj_length: int, reach_states: dict[tuple, int] = None,
        seed: int = None, reach_states_concrete: Optional[dict[int, np.ndarray]] = None,
        counter: Optional[Counter] = None) -> tuple[np.ndarray, list]:
    """
        Simulate the environment with the specified policy.

        The "reach_states" argument is a dictionary that maps states to a
        unique integer. During the simulation, this dictionary will be filled
        with additional states. The states are encoded as a tuple, that is
        the result of "state.flatten().tolist()" where "state" is a numpy
        ndarray.

        The returned "states" is a ndarray of shape (Day, Compartment,
        AgeGroup).  The returned "transitions" is a list of tuples (s, a, s',
        r). Here, (s,a,s') are all integers, and r is a float.
    """

    s, _ = env.reset(seed=seed)
    assert isinstance(s, TransformedState)

    states = []
    transitions = []

    if reach_states is None:
        reach_states = dict()

    # Note: it seems the original simulator does n-1 steps?
    for i in range(traj_length-1):
        action = apply_policy(state=s, pol=pol)
        s = sample_transition(action=action, env=env, reach_states=reach_states, transitions=transitions,
                              state_id_to_raw_internal_state=dict(), states=states, previous_state=s,
                              counter=counter, reach_states_concrete=reach_states_concrete)

    # array of shape [Week DayOfWeek Compartment AgeGroup]
    states = np.stack(states, 0)
    # reshape to [Day Compartment AgeGroup]
    states = np.array(states).reshape(states.shape[0] * states.shape[1],
                                      *states.shape[2:])

    return states, transitions

