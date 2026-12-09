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

import numpy as np

from abspibb.src.benchmarks.benchmark_7state_example import get_7state_example_float
from abspibb.src.spibb.Policy import make_uniform_policy
from abspibb.src.spibb.exact_policy_iteration import policy_iter
from abspibb.src.spibb.mle_instantiation import sas_to_sa_rewards, instantiate_mle
from abspibb.src.spibb.dataset_gen import gen_trajectories


class TestMLEConcrete:
    def test_example_mdp_optimal_policy(self):
        """
            Test to verify that policy iter can find the optimal policy in the example MDP.
        """

        # example = ExampleBenchmark()
        example_mdp = get_7state_example_float(make_ergodic=False)
        probs = example_mdp.get_probs()

        sa_rewards = example_mdp.get_rewards()
        opt_policy_result = policy_iter(probabilities=probs, sa_rewards=sa_rewards, discount=0.99)

        assert opt_policy_result.policy.get_distribution_for_state(state=0).keys() == {1}  # move upwards
        assert np.isclose(opt_policy_result.policy.get_distribution_for_state(state=0)[1], 1.0)

        assert opt_policy_result.policy.get_distribution_for_state(state=1).keys() == {1}  # move upwards
        assert np.isclose(opt_policy_result.policy.get_distribution_for_state(state=1)[1], 1.0)

        assert opt_policy_result.policy.get_distribution_for_state(state=2).keys() == {1}  # move upwards
        assert np.isclose(opt_policy_result.policy.get_distribution_for_state(state=2)[1], 1.0)

        assert opt_policy_result.policy.get_distribution_for_state(state=3).keys() == {1}  # move upwards
        assert np.isclose(opt_policy_result.policy.get_distribution_for_state(state=3)[1], 1.0)

        assert opt_policy_result.policy.get_distribution_for_state(state=4).keys() == {0}  # move to final state
        assert np.isclose(opt_policy_result.policy.get_distribution_for_state(state=4)[0], 1.0)

        assert opt_policy_result.policy.get_distribution_for_state(state=5).keys() == {0}  # move to final state
        assert np.isclose(opt_policy_result.policy.get_distribution_for_state(state=5)[0], 1.0)

        assert opt_policy_result.policy.get_distribution_for_state(state=6).keys() == {0}  # self-loop
        assert np.isclose(opt_policy_result.policy.get_distribution_for_state(state=6)[0], 1.0)


    def test_example_mdp_policy_mle(self):
        """
            Test to verify that policy iter can find the optimal policy in the MLE-approximated example MDP.
        """
        example_mdp = get_7state_example_float(make_ergodic=False)

        num_trajectories = 100
        trajectory_length = 100

        uniform_policy = make_uniform_policy(example_mdp)

        generator = np.random.default_rng(seed=20)
        data = gen_trajectories(num_trajectories=num_trajectories, trajectory_length=trajectory_length, gen=generator,
                                mdp=example_mdp, policy=uniform_policy)

        approx_probs, approx_rewards_sas = instantiate_mle(num_transitions=num_trajectories*trajectory_length, data=data)

        approx_rewards_sa = sas_to_sa_rewards(probabilities=approx_probs, rewards=approx_rewards_sas)

        approx_policy_result = policy_iter(probabilities=approx_probs, sa_rewards=approx_rewards_sa, discount=0.99)

        assert approx_policy_result.policy.get_distribution_for_state(state=0).keys() == {1}  # move upwards
        assert np.isclose(approx_policy_result.policy.get_distribution_for_state(state=0)[1], 1.0)

        assert approx_policy_result.policy.get_distribution_for_state(state=1).keys() == {1}  # move upwards
        assert np.isclose(approx_policy_result.policy.get_distribution_for_state(state=1)[1], 1.0)

        assert approx_policy_result.policy.get_distribution_for_state(state=2).keys() == {1}  # move upwards
        assert np.isclose(approx_policy_result.policy.get_distribution_for_state(state=2)[1], 1.0)

        assert approx_policy_result.policy.get_distribution_for_state(state=3).keys() == {1}  # move upwards
        assert np.isclose(approx_policy_result.policy.get_distribution_for_state(state=3)[1], 1.0)

        assert approx_policy_result.policy.get_distribution_for_state(state=4).keys() == {0}  # move to final state
        assert np.isclose(approx_policy_result.policy.get_distribution_for_state(state=4)[0], 1.0)

        assert approx_policy_result.policy.get_distribution_for_state(state=5).keys() == {0}  # move to final state
        assert np.isclose(approx_policy_result.policy.get_distribution_for_state(state=5)[0], 1.0)

        assert approx_policy_result.policy.get_distribution_for_state(state=6).keys() == {0}  # highest reward self-loop
        assert np.isclose(approx_policy_result.policy.get_distribution_for_state(state=6)[0], 1.0)
