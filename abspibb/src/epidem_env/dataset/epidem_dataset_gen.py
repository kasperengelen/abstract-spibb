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

from dataclasses import dataclass, asdict
from typing import Union, Counter, Optional

import numpy as np
from stable_baselines3.common.base_class import SelfBaseAlgorithm

from abspibb.src.epidem_env.dataset.epidem_dataset_stats import WeekInfo, get_epi_data_from_single_day_state, \
    get_summary_stats
from abspibb.src.epidem_env.dataset.epidem_dataset import EpidemDataset
from gymnasium import Env
from abspibb.src.epidem_env.abs import UniRand, TransformedState
from stable_baselines3 import PPO


@dataclass
class StateWithId:
    """
        State id integer and state ndarray representation. The latter can be used as input to "env.reset()".
    """
    state_id: int
    state_repr: TransformedState


def get_week_info(list_of_states: list[Union[StateWithId, np.ndarray]]) -> WeekInfo:
    i_hosp_vals = []
    i_icu_vals = []
    death_vals = []
    for state in list_of_states:
        if isinstance(state, StateWithId):
            state_ndarray = state.state_repr.concrete_state_last_day
        elif isinstance(state, np.ndarray):
            assert state.shape == (13, 10)
            state_ndarray = state
        else:
            raise ValueError(f"Unknown state type {type(state)}.")

        assert state_ndarray.shape == (13, 10)

        # i_hosp = state_ndarray[-3].sum()
        # i_icu = state_ndarray[-2].sum()
        # deaths = state_ndarray[-1].sum()

        i_hosp, i_icu, deaths = get_epi_data_from_single_day_state(state_ndarray)

        i_hosp_vals.append(i_hosp)
        i_icu_vals.append(i_icu)
        death_vals.append(deaths)

    i_hosp_vals = np.array(i_hosp_vals)
    i_icu_vals = np.array(i_icu_vals)
    death_vals = np.array(death_vals)

    i_hosp_stats = get_summary_stats(i_hosp_vals)
    i_icu_stats = get_summary_stats(i_icu_vals)
    death_stats = get_summary_stats(death_vals)

    return WeekInfo(
        deaths=death_stats,
        hosp_icu=i_icu_stats,
        hosp_other=i_hosp_stats
    )


def create_epi_dataset_2(env: Env, ppo: SelfBaseAlgorithm, num_layers: int, num_transitions_per_state: int,
                         num_states_per_layer: int, seed: int) -> EpidemDataset:

    reached = dict()
    transitions = []

    s, _ = env.reset(seed=seed)  # this call reset, wrapped by the observer, and returns the abstraction initial state
    print("BEGIN DATASET CREATION 2")
    assert isinstance(s, TransformedState)
    # print("\tInitial state (abstract): ", s.abstract_state.shape)
    # print("\tInitial state (concrete): ", s.concrete_state_last_day.shape)

    current_layer_queue: list[StateWithId] = [StateWithId(state_id=0, state_repr=s)]  # we take the last day
    week_infos = []

    for layer in range(num_layers):
        print(f"Layer {layer}/{num_layers}")
        print("\tQueue", [state.state_id for state in current_layer_queue])

        # this will count the number of times each successor has been seen
        counter = Counter()

        all_state_id_to_raw_state = dict()

        week_info = get_week_info(current_layer_queue)
        week_infos.append(week_info)

        while current_layer_queue:
            if len(current_layer_queue) % 5 == 0:
                print("\tProcessing state. Queue length: ", len(current_layer_queue))
                print("\tNum reached states: ", len(reached))
            # we take a state from the queue
            s0 = current_layer_queue.pop(0)

            # generate successors for s0
            _, new_transitions, state_id_to_raw_state = sample_successors(
                env=env, s0=s0.state_repr, pol=ppo, reach_states=reached, seed=seed,
                num_transitions=num_transitions_per_state)

            # all transitions get added to the dateset
            transitions.extend(new_transitions)

            # keep track of all the state identifier (the trajectories contain the state ids, but we need the entire state ndarray to sample later)
            all_state_id_to_raw_state.update(state_id_to_raw_state)

            # find most promising states for the next layer
            for traj in new_transitions:
                # (s,a,s',r)
                assert len(traj) == 4,  "Error: expected (s,a,s',r)"

                # check if some weird behaviour occurred in the environment
                assert traj[0] == s0.state_id, (f"Error: all transitions should start from the same state! "
                                                f"Expected start state {s0.state_id} but got {traj[0]}.")

                # update counter
                succ = traj[2]
                # counter expects an iterable of seen items
                counter.update([succ])

        # retrieve the top 100 and map onto the original states.
        # move on to next queue
        current_layer_queue = [
            StateWithId(state_id=s, state_repr=all_state_id_to_raw_state[s]) for s, _ in counter.most_common(num_states_per_layer)
        ]
        # assert len(current_layer_queue) == num_states_per_layer, f"Error: expected queue to have '{num_states_per_layer}' states instead got '{len(current_layer_queue)}'. This problem can occur randomly!"
        print("Warning! Queue has less than 100 states!")

        # current_layer_queue = new_layer_queue
        assert len(current_layer_queue) <= num_states_per_layer  # sanity check

    ts = np.array([x[:3] for x in transitions])
    rs = np.array([x[3] for x in transitions])[:, np.newaxis]

    reached = {v: np.array(k).reshape((4, 2))
               for k, v in reached.items()}

    metadata = {
        "seed": seed,
        "num_actions": env.num_actions,
        "weekly_info": [asdict(week_info) for week_info in week_infos],
    }

    return EpidemDataset(transitions=ts, rewards=rs, reached_states=reached, metadata=metadata)


def sample_successors(env: Env, s0: TransformedState, pol: Union[PPO, UniRand], num_transitions: int,
                      reach_states: dict[tuple, int], seed: int) -> tuple[np.ndarray, list, dict[int, TransformedState]]:
    """
        Sample transitions (s0, a, succ, r) from the specified state 's0'.

        The return value is a tuple (states, transitions, state_id_to_raw_internal_state)
        - states: dict that maps state identifiers to flattened internal states. This is used layer to invoke the policy
        - transitions: list of (s0, a, succ, r) tuples
        - state_id_to_raw_internal_state: dict that maps state identifiers to the raw internal states.

        The "internal state dict" is returned such that the most common states in "states" can be identified and
        sampled later. This is important since the sampler needs to know the internal state representation in order
        to call "env.reset()".
    """

    transitions = []
    states = []

    state_id_to_raw_internal_state = dict()

    # s0 needs to be the concrete state at one specific day of the epi simulation
    assert isinstance(s0, TransformedState)
    assert s0.concrete_state_last_day.shape == (13, 10), f"Error, got shape {s0.concrete_state_last_day.shape}"  # compartments x age groups

    for transition_idx in range(num_transitions):
        # print("ENV TYPE:", type(env))
        # print("RESETTING INSIDE SAMPLER")

        env.reset(seed=seed, options={"init_state": s0.concrete_state_last_day})
        # print("DONE RESET INSIDE SAMPLER")

        action = apply_policy(state=s0, pol=pol)
        sample_transition(action=action, env=env, reach_states=reach_states, transitions=transitions,
                          state_id_to_raw_internal_state=state_id_to_raw_internal_state, states=states,
                          previous_state=s0)
    # array of shape [Week DayOfWeek Compartment AgeGroup]
    states = np.stack(states, 0)
    # reshape to [Day Compartment AgeGroup]
    states = np.array(states).reshape(states.shape[0] * states.shape[1],
                                      *states.shape[2:])

    return states, transitions, state_id_to_raw_internal_state



def apply_policy(state: TransformedState, pol: Union[PPO, UniRand]) -> int:
    """
        Apply the policy to the state 'state'.
    """

    action = pol.predict(state.abstract_state)
    if isinstance(action, tuple):  # PPO lands here
        action = action[0]
    if isinstance(action, np.ndarray):
        assert action.size == 1
        action = action.item()

    # print("Using action", action, "of type", type(action), "from policy", type(pol))

    action = int(action)

    assert isinstance(action, int)

    # print("Returning action", action)

    return action


def sample_transition(action: int, env: Env, transitions: list[tuple],
                      state_id_to_raw_internal_state: dict[int, np.ndarray], states: list,
                      previous_state: TransformedState,
                      reach_states: dict[tuple, int], prev_state_id: Optional[int] = None,
                      reach_states_concrete: Optional[dict[int, np.ndarray]] = None, counter: Optional[Counter] = None,
                      ) -> TransformedState:
    """

    :param action: The action that is taken to sample successor state
    :param env: The environment
    :param reach_states: Maps flattened states (i.e. tuple of the result of .flatten() applied to the abstact states) to integer identifiers.
    :param transitions: A list to which the sampled transitions will be added.
    :param state_id_to_raw_internal_state: Maps integer identifiers to the concrete (i.e., non-abstract) ndarray representation of the state.
    :param states: The raw state is appended to this list
    :param previous_state: The previous state of the trajectory. Note: a transition will be taken from the "current state" inside the environment! Use env.reset() to modify that state!
    :return: The TransformedState encoding of the produced successor state.

    The counter and reach_states_concrete are used to re-sample some transitions later.

    If 'previous_state' is None, and 'prev_state_id' is not None, then that will be used instead.
    """
    # we are using different policies so let's check if the action is not
    # wrapped in a tuple or numpy array

    assert isinstance(action, int)

    # Sometimes, we want to keep track of visited states, so we give them an index
    if previous_state is not None:
        # very ugly if-statement
        prev_s_flattened = tuple(previous_state.abstract_state.flatten().tolist())

        if prev_s_flattened not in reach_states:
            reach_states[prev_s_flattened] = len(reach_states)

    # print("STEPPING:")
    next_s_transformed, r, d, trunc, info = env.step(action)

    next_s_abs = next_s_transformed.abstract_state
    next_s_conc = next_s_transformed.concrete_state_last_day

    assert next_s_abs.shape == (4, 2), f"Error, got shape {next_s_abs.shape}"
    assert next_s_conc.shape == (13, 10), f"Error, got shape {next_s_conc.shape}"

    # we keep track of the visited states and the transitions
    # NOTE: this puts the ABSTRACT states into the dataset, since that is what we are generating state ids for.
    next_s_flattened = tuple(next_s_transformed.abstract_state.flatten().tolist())
    if next_s_flattened not in reach_states:
        reach_states[next_s_flattened] = len(reach_states)

    if previous_state is not None:
        prev_state_id = reach_states[prev_s_flattened]

    next_state_id = reach_states[next_s_flattened]

    # if needed, update the counter and
    if reach_states_concrete is not None:
        reach_states_concrete[next_state_id] = next_s_transformed.concrete_state_last_day
    if counter is not None:
        # increase the count for this sa-pair
        counter.update([next_state_id])

    transitions.append((prev_state_id,
                        action,
                        next_state_id,
                        r.item()))

    state_id_to_raw_internal_state[next_state_id] = next_s_transformed
    states.append(info["state"])

    return next_s_transformed
