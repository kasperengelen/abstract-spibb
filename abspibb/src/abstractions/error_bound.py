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

from abspibb.src.abstractions.abstraction import AbstractStateType
from abspibb.src.benchmarks.MDP import MDP
from abspibb.src.abstractions.binary_search import binary_search
from abspibb.src.smt_utils.expression import RationalValue
from abspibb.src.smt_utils.expression.BoolExpr import AndExpr
from abspibb.src.smt_utils.expression.Variable import Variable
from abspibb.src.smt_utils.expression.SumExpr import SumExpr
from abspibb.src.smt_utils.smt.QueryResult import EnumSATResult
from abspibb.src.smt_utils.z3_wrapper.Z3Solver import Z3Solver


def get_error_bounds(mdp: MDP, tol: Fraction, abstract_states: set[AbstractStateType],
                     debug_print: bool = False) -> tuple[float, float]:
    """
        Given an MDP and an abstraction, compute error bounds on the probabilities and the rewards.

        The abstract states need not be contiguous (i.e., not all integers 0,...,n-1 have to be abstract states).

        In lemma 2.3 it is shown how these bounds imply bounds on the difference in value.
        In appendix C, the logical encoding is explained.
    """

    # we first try to reduce the eta_p bound to a minimum
    def _predicate_check_eta_p_(eta_p: Fraction) -> bool:
        eta_r = RationalValue(mdp.get_rmax())
        return bound_holds_for_mdp(mdp=mdp, abstract_states=abstract_states, eta_p=RationalValue(eta_p), eta_r=eta_r)

    print("Checking...")
    print("States:", mdp.get_num_states())
    print("Abstract states:", len(abstract_states))
    print("Actions:", mdp.get_num_actions())

    eta_p = binary_search(lower=Fraction(0), upper=Fraction(1), predicate=_predicate_check_eta_p_, tol=tol,
                          debug_print=debug_print)

    if debug_print:
        print(f"eta_p works for [{float(eta_p)}, 1]")

    # then, we find minimal eta_r, given the previously deduced eta_p
    def _predicate_check_eta_r_(eta_r: Fraction) -> bool:
        return bound_holds_for_mdp(mdp=mdp, abstract_states=abstract_states, eta_p=RationalValue(eta_p),
                                   eta_r=RationalValue(eta_r))

    eta_r = binary_search(lower=Fraction(0), upper=Fraction(mdp.get_rmax()), predicate=_predicate_check_eta_r_, tol=tol,
                          debug_print=debug_print)

    if debug_print:
        print(f"eta_r works for [{float(eta_r)}, 1]")

    return float(eta_p), float(eta_r)


def bound_holds_for_mdp(mdp: MDP, abstract_states: set[AbstractStateType],
                        eta_p: RationalValue, eta_r: RationalValue):
    """
        Check whether the bound holds for the entire MDP. The set of abstract states contains tuples (i, s_i) where
        'i' is the identifier of the abstract state and 's_i' is a set of identifiers for the states corresponding
        to the abstract state.
    """
    # foreach s, s, s in s, a
    for abstract_state in abstract_states:
        for abstract_successor in abstract_states:
            for concrete_state in abstract_state[1]:
                for action in range(mdp.get_num_actions()):
                    bound_violated_for_pair = is_bound_violated(mdp=mdp, s_abs=abstract_state,
                                                                         succ_abs=abstract_successor,
                                                                         concrete_state=concrete_state,
                                                                         action=action, eta_p=eta_p, eta_r=eta_r)

                    if bound_violated_for_pair:
                        return False

    return True



def is_bound_violated(mdp: MDP, s_abs: AbstractStateType, succ_abs: AbstractStateType, concrete_state: int,
                      action: int, eta_p: RationalValue, eta_r: RationalValue):
    """
        Check for the specified \abs{s}, \abs{s}', a \in A, s \in \abs{s}, whether the bound (eta_p, eta_r) is violated.
    """

    assert concrete_state in s_abs[1], "Error concrete state must be in s_abs"

    # construct the omega vector for each abstract state, in the encoding we construct this vector over "s_abs"
    concrete_state_to_omega = {
        x: Variable(name=f"omega_{x}_{action}") for x in s_abs[1]
    }

    # we only care about omega(s,a) that sum to one and are all non-negative.
    omega_sum = SumExpr(terms=[concrete_state_to_omega[x] for x in s_abs[1]])
    omega_sum_to_one = omega_sum == RationalValue.from_int(1)
    omega_positive = AndExpr(exprs=[
        concrete_state_to_omega[x] >= RationalValue.from_int(0) for x in s_abs[1]
    ])
    valid_omega = omega_positive & omega_sum_to_one

    # we now see if such an omega exists, such that the probability bound does not hold
    abstract_prob_sum = SumExpr(terms=[
        concrete_state_to_omega[x] * compute_p_abstract(mdp=mdp, state=x, action=action,
                                                        abstract_successor=succ_abs[1]) for x in s_abs[1]
    ])
    prob_difference = abstract_prob_sum - compute_p_abstract(mdp=mdp, state=concrete_state, action=action,
                                                             abstract_successor=succ_abs[1])
    # we compare the absolute value
    prob_violated = (prob_difference > eta_p) | (-prob_difference > eta_p)

    # we now see if such an omega exists, such that the reward bound does not hold
    abs_reward_sum = SumExpr(terms=[
        concrete_state_to_omega[x] * RationalValue(mdp.get_rewards()[x, action]) for x in s_abs[1]
    ])
    reward_difference = abs_reward_sum - RationalValue(mdp.get_rewards()[concrete_state, action])
    # we compare the absolute value
    reward_violated = (reward_difference > eta_r) | (-reward_difference > eta_r)

    bounds_violated = prob_violated | reward_violated

    bad_omega_exists = valid_omega & bounds_violated

    # call SMT solver. If satisfied, then this means that a bad omega exists.
    solver = Z3Solver()
    solver.add_constraint(bad_omega_exists)
    result = solver.check_sat()

    if result.answer == EnumSATResult.SAT:
        return True
    else:
        return False


def compute_p_abstract(mdp: MDP, state: int, action: int, abstract_successor: set[int]):
    """
        Compute the probability of transitioning to an abstract successor state from a concrete state-action pair.
    """

    total = Fraction(0)

    for succ_state in abstract_successor:
        prob = mdp.get_probs()[state, action, succ_state]
        # dirty fix
        if isinstance(prob, int):
            prob = Fraction(prob)
        assert isinstance(prob, Fraction), (f"Probability P({state}, {action}, {succ_state}) must be a Fraction, "
                                            f"instead it is {type(prob)}")
        total += prob

    return RationalValue(value=total)
