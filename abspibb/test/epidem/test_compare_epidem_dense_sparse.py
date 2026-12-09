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
import pandas as pd
from scipy.sparse import csr_matrix
from stable_baselines3 import PPO

from abspibb.src.epidem_env.abs import predict_dist
from abspibb.src.epidem_env.epidem_certainty_set import EpidemCertaintySet
from abspibb.src.epidem_env.dataset.epidem_dataset import read_epidem_dataset, EpidemDataset
from abspibb.src.epidem_env.epidem_policy import get_epidem_behaviour_policy
from abspibb.src.epidem_env.epidem_policy_iter import sparse_policy_iter
from abspibb.src.epidem_env.epidem_transition_counter import EpidemTransitionCounter
from abspibb.src.spibb.Policy import Policy
from abspibb.src.spibb.constrained_policy_iteration import constrained_policy_iter, EnumPolicyUpdateMethod
from abspibb.src.spibb.mle_instantiation import sas_to_sa_rewards
from abspibb.src.spibb.transition_counter import TransitionCounter
from abspibb.test.conftest import get_test_root, get_project_root
from abspibb.src.spibb.uncertainty_set import UncertaintySet


def _get_full_certainty_set_(n_s: int, n_a: int) -> EpidemCertaintySet:
    """
        Get a fully filled uncertainty set.
    """
    data = []
    for state in range(n_s):
        for action in range(n_a):
            data.append([state, action, state, None, None, None])
    certainty_df = pd.DataFrame.from_records(
        data=data,
        columns=['state', 'action', 'succ', 'count_sas', 'count_sa', 'prob'])
    assert certainty_df.columns.tolist() == ['state', 'action', 'succ', 'count_sas', 'count_sa', 'prob']
    certainty_set = EpidemCertaintySet(certainty_df=certainty_df)
    assert certainty_set.get_improving_states() == set(range(n_s))
    assert certainty_set.get_interesting_states() == set(range(n_s))
    assert certainty_set.get_certain_pairs() == {(s,a) for s in range(n_s) for a in range(n_a)}
    assert certainty_set.get_certain_mask(state=0) == list(range(n_a))
    assert certainty_set.get_certain_mask(state=1) == list(range(n_a))
    assert certainty_set.get_certain_mask(state=2) == list(range(n_a))

    return certainty_set


def _predict_dist_(model: PPO, state) -> dict[int, Fraction]:
    """
        Wrapper for "predict_dist()" that returns Fractions instead of floats.
    """
    probs_np = predict_dist(model=model, state=state)

    probs_frac = {i: Fraction(p) for i, p
                  in enumerate(probs_np)}
    # we need to normalize for later
    denom = sum(probs_frac.values())
    probs_frac = {k: v / denom for k, v in probs_frac.items()}
    return probs_frac


def _get_behaviour_policy_object_(reached_states) -> Policy:
    """
        Get a Policy object that encodes the PPO policy.
    """
    ppo: PPO = PPO.load(get_test_root() / "test_cases" / "ppo_epi_a27.zip")
    ppo_pol = Policy({k: _predict_dist_(ppo, v)
                      for k, v in reached_states.items()})
    return ppo_pol


def _certainty_to_uncertainty_(certainty: EpidemCertaintySet, n_s: int, n_a: int):
    certain_pairs = certainty.get_certain_pairs()
    uncertain_pairs = set()
    for s in range(n_s):
        for a in range(n_a):
            if (s, a) not in certain_pairs:
                uncertain_pairs.add((s,a))
    return UncertaintySet(uncertain_pairs)


def _get_values_dense_(dataset: EpidemDataset, discount: float, certainty: EpidemCertaintySet) -> Policy:
    """
        Get the non-sparse result.
    """

    t_counter = TransitionCounter(num_states=len(dataset.reached_states), num_actions=27,
                                  do_abstraction=False)
    t_counter.update(
        transitions=dataset.transitions,
        rewards=dataset.rewards,
        abstraction=None
    )

    probs = t_counter.get_probs()
    rewards_sas = t_counter.get_rewards_sas()
    rewards_sa = sas_to_sa_rewards(probabilities=probs, rewards=rewards_sas)

    policy_iter_result = constrained_policy_iter(
        probabilities=probs,
        sa_rewards=rewards_sa,
        discount=discount,
        behaviour_policy=_get_behaviour_policy_object_(reached_states=dataset.reached_states),
        uncertainty_set=_certainty_to_uncertainty_(certainty=certainty, n_s=len(dataset.reached_states), n_a=27),
        update_method=EnumPolicyUpdateMethod.LAROCHE
    )

    return policy_iter_result.policy


def _get_values_sparse_(dataset: EpidemDataset, discount: float, min_count: int
                        ) -> tuple[csr_matrix, EpidemCertaintySet]:
    """
        Get the sparse result.
    """
    counter = EpidemTransitionCounter()
    counter.update(
        transitions=dataset.transitions,
        rewards=dataset.rewards,
    )

    mle_result = counter.get_mle_result(num_states=len(dataset.reached_states), num_actions=27)
    probs = mle_result.get_probs()
    rewards_sa = mle_result.get_sa_reward_matrix()
    certainty_set = mle_result.get_certainty_set(min_count=min_count)

    behaviour_policy = get_epidem_behaviour_policy(get_test_root() / "test_cases" / "ppo_epi_a27.zip",
                                                   reached_states=dataset.reached_states)

    improved_policy = sparse_policy_iter(
        behaviour_policy=behaviour_policy,
        discount=discount,
        n_s=len(dataset.reached_states),
        n_a=27,
        certainty_set=certainty_set,  #_get_full_certainty_set_(n_s=len(dataset.reached_states), n_a=27),
        sa_rews=rewards_sa,
        probs=probs,
        max_iter=1000,
        project_root=get_project_root()
    )

    return improved_policy, certainty_set


def test_compare_epidem_dense_sparse():
    """
        Test to verify that both implementations of the policy iteration work the same.

        TODO: fix
    """
    dataset_dir = get_test_root() / "test_cases" / "dataset_100traj_26steps"

    dataset = read_epidem_dataset(file=dataset_dir / "dataset_seed1")

    print("Get Sparse")
    sparse_result, certainty = _get_values_sparse_(dataset=dataset, discount=0.9, min_count=10)
    print("Get Dense")
    dense_result = _get_values_dense_(dataset=dataset, discount=0.9, certainty=certainty)

    print("Compare")
    # assert that all probabilities are the same
    for state in range(len(dataset.reached_states)):
        for action in range(27):
            old_act_prob = dense_result.get_action_prob(state=state, action=action)
            new_act_prob = sparse_result[state, action]
            assert np.isclose(old_act_prob, new_act_prob), f"Error: ({state}, {action}) differs"

if __name__ == "__main__":
    test_compare_epidem_dense_sparse()
