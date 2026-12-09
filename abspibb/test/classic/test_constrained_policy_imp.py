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

from fractions import Fraction

import numpy as np

from abspibb.src.benchmarks.MDP import MDP
from abspibb.src.spibb.behavioural_policy_creation import perturb_policy
from abspibb.src.spibb.constrained_policy_iteration import constrained_policy_iter, EnumPolicyUpdateMethod
from abspibb.src.spibb.exact_policy_iteration import policy_iter
from abspibb.src.spibb.uncertainty_set import UncertaintySet


def get_mdp() -> MDP:
    x = Fraction(1, 3)
    y = Fraction(4, 21)
    transitions = {
        0: {
            0: dict(probs={
                0: Fraction(1)
            }, rewards={
                0: Fraction(-343)
            }),
            1: dict(probs={
                0: Fraction(1, 3),
                1: Fraction(2, 3)
            }, rewards={
                0: Fraction(4),
                1: Fraction(2, 3)
            })
        },
        1: {
            0: dict(probs={
                1: x,
                2: 1-x
            }, rewards={
                1: Fraction(1, 3),
                2: Fraction(2, 3)
            }),
            1: dict(probs={
                0: y,
                2: 1-y
            }, rewards={
                0: Fraction(-34),
                2: Fraction(23)
            })
        },
        2: {
            0: dict(probs={
                1: x,
                2: 1-x
            }, rewards={
                1: Fraction(-23, 3443),
                2: Fraction(12, 23)
            }),
            1: dict(probs={
                2: Fraction(1, 3),
                1: Fraction(2, 3)
            }, rewards={
                2: Fraction(2, 3),
                1: Fraction(-2, 3)
            })
        }
    }

    num_states = 3
    num_actions = 2
    transition_probs = np.zeros((num_states, num_actions, num_states))
    rewards = np.zeros((num_states, num_actions))

    for state, actions in transitions.items():
        for action, outcome in actions.items():
            for succ_state, succ_prob in outcome["probs"].items():
                transition_probs[state, action, succ_state] = float(succ_prob)
            total_reward = 0
            for succ_state, succ_reward in outcome["rewards"].items():
                total_reward += succ_reward
            total_reward /= len(outcome["rewards"])
            rewards[state, action] = total_reward


    return MDP(probabilities=transition_probs, rewards=rewards, initial_state=0)


def test_no_improvement():
    """
        Test to verify that if constrained policy optimisation is applied with a "full" uncertainty set
        (i.e., all sa pairs are uncertain) than the behavioural policy is returned.
    """
    discount = 95 / 100
    mdp = get_mdp()
    uncertainty_set = UncertaintySet(pairs={
        (s, a) for s in mdp.get_states() for a in mdp.get_actions()
    })

    # get numpy repr
    transition_matrix_exact = mdp.get_probs()
    sa_rewards_exact = mdp.get_rewards()

    # get optimal policy
    optimal_policy = policy_iter(probabilities=transition_matrix_exact, sa_rewards=sa_rewards_exact,
                                 discount=discount).policy

    # get behaviour policy
    behaviour_policy = perturb_policy(mdp=mdp, optimal_policy=optimal_policy,
                                      alpha=Fraction(50, 100))

    result = constrained_policy_iter(
        probabilities=transition_matrix_exact,
        sa_rewards=sa_rewards_exact,
        discount=discount,
        behaviour_policy=behaviour_policy,
        uncertainty_set=uncertainty_set,
        update_method=EnumPolicyUpdateMethod.LAROCHE
    )
    assert result.policy == behaviour_policy


def test_full_improvement():
    """
        Test to verify that if constrained policy optimisation is applied with an "empty" uncertainty set
        (i.e., all sa pairs are certain) than the optimal policy is returned.
    """
    mdp = get_mdp()
    uncertainty_set = UncertaintySet(pairs=set())
    discount = 95 / 100
    # get numpy repr
    transition_matrix_exact = mdp.get_probs()
    sa_rewards_exact = mdp.get_rewards()

    # get optimal policy
    optimal_policy = policy_iter(probabilities=transition_matrix_exact, sa_rewards=sa_rewards_exact,
                                 discount=discount).policy

    # get behaviour policy
    behaviour_policy = perturb_policy(mdp=mdp, optimal_policy=optimal_policy,
                                      alpha=Fraction(50, 100))

    result = constrained_policy_iter(
        probabilities=transition_matrix_exact,
        sa_rewards=sa_rewards_exact,
        discount=discount,
        behaviour_policy=behaviour_policy,
        uncertainty_set=uncertainty_set,
        update_method=EnumPolicyUpdateMethod.LAROCHE
    )
    assert result.policy == optimal_policy
