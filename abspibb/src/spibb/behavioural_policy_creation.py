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

from abspibb.src.benchmarks.MDP import MDP
from abspibb.src.spibb.Policy import Policy


def perturb_policy(mdp: MDP, optimal_policy: Policy, alpha: Fraction) -> Policy:
    """
        Perturb the optimal policy. The optimal action of a state gets probability 1-alpha. The rest
        of the probability mass is distributed evenly over the other actions.
    """
    new_policy_mapping = dict()
    for state in range(mdp.get_num_states()):
        new_policy_mapping[state] = dict()
        actions = list(range(mdp.get_num_actions()))
        for action in actions:
            is_optimal = optimal_policy.get_action_prob(state=state, action=action) == Fraction(1)

            # amount of probability that will get redistributed.
            redistr_prob = alpha

            # the amount of non-optimal actions
            num_non_opt = len(actions) - 1

            if is_optimal:
                new_prob = Fraction(1) - redistr_prob
            else:
                new_prob = redistr_prob / num_non_opt

            assert 0 <= new_prob <= 1

            new_policy_mapping[state][action] = new_prob

    return Policy(mapping=new_policy_mapping)
