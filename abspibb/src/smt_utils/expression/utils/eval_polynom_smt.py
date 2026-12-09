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

from abspibb.src.smt_utils.expression import ArithExpr, RationalValue, EQComparison, Variable
from abspibb.src.smt_utils.expression.Valuation import Valuation
from abspibb.src.smt_utils.smt.QueryResult import EnumSATResult
from abspibb.src.smt_utils.z3_wrapper.Z3Solver import Z3Solver


def eval_polynom_smt(expression: ArithExpr, valuation: Valuation) -> RationalValue:
    """
        Use the SMT solver to evaluate a polynomial expression.
    """

    smt_solver = Z3Solver()

    # add expression to SMT solver
    solution_var = Variable("__VARIABLE_WITH_SOLUTION__")
    smt_solver.add_constraint(EQComparison(left=solution_var, right=expression))

    # add valuation to SMT solver
    for constraint in valuation.get_constraints():
        smt_solver.add_constraint(constraint)

    result = smt_solver.check_sat()

    assert result.answer == EnumSATResult.SAT

    return result.witness.get_value(solution_var)
