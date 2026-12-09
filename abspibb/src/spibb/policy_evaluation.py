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

from typing import Literal, Union

import numpy as np

from abspibb.src.spibb.Policy import policy_to_numpy, Policy


def get_state_values_det_policy(probabilities: np.ndarray[tuple[Literal["3"]], np.dtype[float]],
                                sa_rewards: np.ndarray[tuple[Literal["2"]], np.dtype[float]], discount: float,
                                policy: np.ndarray[tuple[Literal["1"]], np.dtype[int]]) -> np.ndarray[tuple[Literal["1"]], np.dtype[float]]:
    """
        Given a transition matrix of shape (S,A,S); reward vector of size S, and policy function S -> A,
        compute the discounted-sum value for every state.
    """

    num_states = probabilities.shape[0]

    # assert S,A,S shape
    assert len(probabilities.shape) == 3, "Error, transition probabilities must be (S,A,S)"
    assert len(sa_rewards.shape) == 2, "Error, rewards must be (S, A)"
    assert sa_rewards.shape[0] == probabilities.shape[0], "Error, transition probabilities must be (S,A,S)"
    assert sa_rewards.shape[1] == probabilities.shape[1], "Error, rewards must be (S, A)"
    assert probabilities.shape[0] == probabilities.shape[2], "Error, transition probabilities must be (S,A,S)"

    markov_chain = probabilities[np.arange(num_states), policy, :]
    state_rewards = sa_rewards[np.arange(num_states), policy]

    assert len(markov_chain.shape) == 2

    assert markov_chain.shape[0] == markov_chain.shape[1]
    assert len(state_rewards.shape) == 1  # A Markov chain has one action per state, and therefore one reward per state
    assert markov_chain.shape[0] == state_rewards.shape[0]

    lhs = np.identity(n=markov_chain.shape[0]) - discount * markov_chain

    state_values = np.linalg.solve(lhs, state_rewards)

    return state_values


def get_q_values_det_policy(sa_rewards: np.ndarray[tuple[Literal["2"]], np.dtype[float]], discount: float,
                            probabilities: np.ndarray[tuple[Literal["3"]], np.dtype[float]],
                            policy: np.ndarray[tuple[Literal["1"]], np.dtype[int]]) -> np.ndarray[tuple[Literal["2"]], np.dtype[float]]:
    """
        Given the discount factor, the SxAxS transition probabilities, and state-action rewards,
        this will compute the discounted-sum value for every state-action pair under the specified policy.

        Q(s,a) = R(s,a) + discount * sum_{s'}[P(s,a,s') * V(s')]
    """

    # assert S,A,S shape
    assert len(probabilities.shape) == 3, "Error, transition probabilities must be (S,A,S)"
    assert len(sa_rewards.shape) == 2, "Error, rewards must be (S, A)"
    assert sa_rewards.shape[0] == probabilities.shape[0], "Error, transition probabilities must be (S,A,S)"
    assert sa_rewards.shape[1] == probabilities.shape[1], "Error, rewards must be (S, A)"
    assert probabilities.shape[0] == probabilities.shape[2], "Error, transition probabilities must be (S,A,S)"

    # get state_values
    state_vals = get_state_values_det_policy(probabilities=probabilities, sa_rewards=sa_rewards, discount=discount,
                                             policy=policy)

    # s = state, a = action, n=next state
    # for every state-action pair, we multiply state-vals with transitions[s,a,:]
    future = np.einsum("san,n->sa", probabilities, state_vals)

    q_values = sa_rewards + discount * future

    return q_values


def get_state_values_stoch_policy(probabilities: np.ndarray[tuple[Literal["3"]], np.dtype[float]],
                                  sa_rewards: np.ndarray[tuple[Literal["2"]], np.dtype[float]],
                                  policy: Union[Policy, np.ndarray],
                                  discount: float) -> np.ndarray[tuple[Literal["1"]], np.dtype[float]]:
    """
        Given a transition matrix of shape (S,A,S); reward vector of size S, and policy function S -> A,
        compute the discounted-sum value for every state.
    """

    num_states = probabilities.shape[0]
    num_actions = probabilities.shape[1]

    if isinstance(policy, Policy):
        assert policy.get_states() == set(range(num_states)), "Error, policy was defined on a different state space."
        policy_numpy = policy_to_numpy(policy=policy, num_states=num_states, num_actions=num_actions)
    elif isinstance(policy, np.ndarray):
        policy_numpy = policy
    else:
        raise TypeError("Error, policy must be either a Policy or a numpy array.")

    assert policy_numpy.shape == (num_states, num_actions), "Error, policy was defined on a different state space."

    assert len(policy_numpy.shape) == 2, "Error: policy must be (S,A) matrix."
    assert len(probabilities.shape) == 3, "Error: transitions must be (S,A,S)."
    assert len(sa_rewards.shape) == 2, "Error: sa rewards must be (S,A)."

    assert policy_numpy.shape[0] == probabilities.shape[0], "Error: policy must be (S,A) matrix."
    assert policy_numpy.shape[1] == probabilities.shape[1], "Error: policy must be (S,A) matrix."
    assert probabilities.shape[0] == probabilities.shape[2], "Error: transitions must be (S,A,S)."

    assert sa_rewards.shape[0] == probabilities.shape[0], "Error: sa_rewards must be (S,A)."
    assert sa_rewards.shape[1] == probabilities.shape[1], "Error: sa_rewards must be (S,A)."

    markov_chain = np.einsum("sa,sak->sk", policy_numpy, probabilities)
    state_rewards = np.einsum("sa,sa->s", policy_numpy, sa_rewards)

    assert len(markov_chain.shape) == 2

    assert markov_chain.shape[0] == markov_chain.shape[1]
    assert len(state_rewards.shape) == 1
    assert markov_chain.shape[0] == state_rewards.shape[0]

    lhs = np.identity(n=markov_chain.shape[0]) - discount * markov_chain

    state_values = np.linalg.solve(lhs, state_rewards)

    return state_values


def get_initial_state_value(probabilities: np.ndarray[tuple[Literal["3"]], np.dtype[float]],
                            sa_rewards: np.ndarray[tuple[Literal["2"]], np.dtype[float]], discount: float,
                            policy: Policy, initial_state: int) -> float:
    """
        Retrieve the value of the initial state.
    """
    return get_state_values_stoch_policy(probabilities=probabilities, sa_rewards=sa_rewards, discount=discount,
                                         policy=policy)[initial_state]


def get_q_values_stoch_policy(sa_rewards: np.ndarray[tuple[Literal["2"]], np.dtype[float]], discount: float,
                              probabilities: np.ndarray[tuple[Literal["3"]], np.dtype[float]],
                              policy: Policy) -> np.ndarray[tuple[Literal["2"]], np.dtype[float]]:
    """
        Given the discount factor, the SxAxS transition probabilities, and state-action rewards,
        this will compute the discounted-sum value for every state-action pair under the specified policy.

        Q(s,a) = R(s,a) + discount * sum_{s'}[P(s,a,s') * V(s')]
    """

    # get state_values
    state_vals = get_state_values_stoch_policy(probabilities=probabilities, sa_rewards=sa_rewards, discount=discount,
                                               policy=policy)

    # s = state, a = action, n=next state
    # for every state-action pair, we multiply state-vals with transitions[s,a,:]
    future = np.einsum("san,n->sa", probabilities, state_vals)

    q_values = sa_rewards + discount * future

    return q_values
