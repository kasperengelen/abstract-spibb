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

from abspibb.src.smt_utils.expression import Variable, SumExpr, RationalValue, OrExpr, AndExpr
from abspibb.src.smt_utils.smt.QueryResult import EnumSATResult
from abspibb.src.smt_utils.smt.SMTSolver import EnumTheory
from abspibb.src.smt_utils.z3_wrapper.Z3Solver import Z3Solver


def ival(value: int) -> RationalValue:
    return RationalValue.from_int(value)


def frac(num: int, denom: int) -> RationalValue:
    return RationalValue.from_frac(num, denom)


def test_lra_solve_lineq():
    """
        Verify that the SMT solver can solve a linear equation.

        This will first solve using Z3, then solve using numpy, and then assert that the floating points representations
        of the solutions are close.
    """

    x = Variable("x")
    y = Variable("y")
    z = Variable("z")

    vars = [x, y, z]

    matrix_rows = [
        [2, 1, -1],
        [-3, 4, 2],
        [1, -1, 5]
    ]

    values = [1, 7, -4]

    solver = Z3Solver(theory=EnumTheory.QF_LRA)
    for row, value in zip(matrix_rows, values):
        lin_eq = SumExpr([ival(elem) * var for elem, var in zip(row, vars)])
        solver.add_constraint(lin_eq == ival(value))

    result = solver.check_sat()
    assert result.answer == EnumSATResult.SAT

    A = np.array(matrix_rows)
    b = np.array(values)
    actual_solution = np.linalg.solve(A, b)

    assert actual_solution.shape[0] == len(vars)
    for i in range(len(vars)):
        var = vars[i]
        actual = actual_solution[i]
        assert np.isclose(result.witness.get_value(var).as_float(), actual)


def test_lra_solve_ineq():
    """
        Verify that the LRA solver can handle inequalities.
    """

    x = Variable("x")
    y = Variable("y")
    clause_1 = (x + ival(2) * y) <= ival(5)
    clause_2 = (x-y) >= ival(1)
    total = AndExpr(exprs=[clause_1, clause_2])
    solver = Z3Solver(theory=EnumTheory.QF_LRA)
    solver.add_constraint(total)
    result = solver.check_sat()
    assert result.answer == EnumSATResult.SAT

    x_val = result.witness.get_value(x).as_frac()
    y_val = result.witness.get_value(y).as_frac()

    # now check that the obtained values correspond to the
    assert (x_val + 2 * y_val) <= 5, "Error: first clause not satisfied"
    assert (x_val - y_val) >= 1, "Error, second clause not satisfied"
