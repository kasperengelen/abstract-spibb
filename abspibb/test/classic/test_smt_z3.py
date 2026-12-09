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

import pytest

from abspibb.src.smt_utils.expression import RationalValue, Variable, AndExpr
from abspibb.src.smt_utils.expression.ComparisonExpr import ComparisonExpr
from abspibb.src.smt_utils.smt.QueryResult import EnumSATResult
from abspibb.src.smt_utils.smt.SMTSolver import EnumTheory
from abspibb.src.smt_utils.z3_wrapper.Z3Solver import Z3Solver


def ival(value: int) -> RationalValue:
    return RationalValue.from_int(value)


def frac(num: int, denom: int) -> RationalValue:
    return RationalValue.from_frac(num, denom)


# define some variables that can be used in expressions
x = Variable("x")
y = Variable("y")
f = Variable("f")
g = Variable("g")


@pytest.mark.parametrize(
    argnames="constraints,expected",
    argvalues=[
        ([
            (x**2) > ival(1)
        ], EnumSATResult.SAT),
        ([
            (x**2) > ival(10),
            x == ival(3)
         ], EnumSATResult.UNSAT),
        ([
            f == ival(6) * (x ** 3) + ival(2) * (x**2) - ival(5) * x + ival(5),
            f > ival(3)
         ], EnumSATResult.SAT),
        ([
            f == ival(6) * (x ** 3) + ival(2) * (x**2) - ival(5) * x + ival(5),
            f > ival(3),
            x < ival(-2)
         ], EnumSATResult.UNSAT),
        ([
            # f(x) = -1.3*(x-0.5)**2 + 1.5
            f == frac(-13, 10) * ((x - frac(1, 2))**2) + frac(15, 10),
            # g(x) = 0.1 * x ** 3 + 0.2 * x ** 2 + 0.4
            g == frac(1, 10) * (x**3) + frac(2, 10) * (x**2) + frac(4, 10),
            # \exists x \in R: f(x) <= g(x)
            #   this is true for x > 1.2 and x < -0.4 (approx)
            f <= g
        ], EnumSATResult.SAT),
        ([
            # f(x) = -1.3*(x-0.5)**2 + 1.5
            f == frac(-13, 10) * ((x - frac(1, 2))**2) + frac(15, 10),
            # g(x) = 0.1 * x ** 3 + 0.2 * x ** 2 + 0.4
            g == frac(1, 10) * (x**3) + frac(2, 10) * (x**2) + frac(4, 10),
            # \exists x \in R: f(x) < g(x)
            #   this is true for x > 1.2 and x < -0.4 (approx)
            f < g
        ], EnumSATResult.SAT),
        ([
            # f(x) = -1.3*(x-0.5)**2 + 1.5
            f == frac(-13, 10) * ((x - frac(1, 2))**2) + frac(15, 10),
            # g(x) = 0.1 * x ** 3 + 0.2 * x ** 2 + 0.4
            g == frac(1, 10) * (x**3) + frac(2, 10) * (x**2) + frac(4, 10),
            # \exists x \in R: f(x) >= g(x)
            #   this is true for x <= 1.2 and x >= -0.4 (approx)
            f >= g
        ], EnumSATResult.SAT),
        ([
            # f(x) = -1.3*(x-0.5)**2 + 1.5
            f == frac(-13, 10) * ((x - frac(1, 2))**2) + frac(15, 10),
            # g(x) = 0.1 * x ** 3 + 0.2 * x ** 2 + 0.4
            g == frac(1, 10) * (x**3) + frac(2, 10) * (x**2) + frac(4, 10),
            # \exists x \in R: f(x) > g(x)
            #   this is true for x <= 1.2 and x >= -0.4 (approx)
            f > g
        ], EnumSATResult.SAT),
        ([
            # f(x) = -1.3*(x-0.5)**2 + 1.5
            f == frac(-13, 10) * ((x - frac(1, 2))**2) + frac(15, 10),
            # g(x) = 0.1 * x ** 3 + 0.2 * x ** 2 + 0.4
            g == frac(1, 10) * (x**3) + frac(2, 10) * (x**2) + frac(4, 10),
            # \exists x \in R: f(x) == g(x)
            #   this is true for x = 1.2 and x = -0.4 (approx)
            f == g
        ], EnumSATResult.SAT),
        ([
            # f(x) = -1.3*(x-0.5)**2 + 1.5
            f == frac(-13, 10) * ((x - frac(1, 2))**2) + frac(15, 10),
            # g(x) = 0.1 * x ** 3 + 0.2 * x ** 2 + 0.4
            g == frac(1, 10) * (x**3) + frac(2, 10) * (x**2) + frac(4, 10),
            # x \in (0,1): f(x) <= g(x)
            x > ival(0), x < ival(1),
            # \exists x \in (0,1): f(x) <= g(x)
            #   there exists no such point
            f <= g
        ], EnumSATResult.UNSAT),
        ([
            # f(x) = -1.3*(x-0.5)**2 + 1.5
            f == frac(-13, 10) * ((x - frac(1, 2))**2) + frac(15, 10),
            # g(x) = 0.1 * x ** 3 + 0.2 * x ** 2 + 0.4
            g == frac(1, 10) * (x**3) + frac(2, 10) * (x**2) + frac(4, 10),
            # x \in (0,1): f(x) <= g(x)
            x > ival(0), x < ival(1),
            # \exists x \in (0,1): f(x) > g(x)
            #   all points x \in (0,1)
            f > g
        ], EnumSATResult.SAT)
    ])
def test_smt_z3_polynom_comparison(constraints: list[ComparisonExpr], expected: EnumSATResult):
    """
        Test to verify that comparing polynomials works as expected. This uses Z3Solver.
    """
    solver = Z3Solver(theory=EnumTheory.QF_NRA)
    for constraint in constraints:
        solver.add_constraint(constraint)

    result = solver.check_sat()
    assert result.answer == expected


@pytest.mark.parametrize(
    argnames="constraints,expected",
    argvalues=[
        ([
            (x > y) & (x ** 2 < y ** 2)
        ], EnumSATResult.SAT),
        ([
            (AndExpr([(x > y), (x ** 2 < y ** 2), (y > ival(0))]))
        ], EnumSATResult.UNSAT),
        ([
            (x > y), (x ** 2 < y ** 2), (y > ival(0))
        ], EnumSATResult.UNSAT),
        ([
            (x > y) & (x ** 2 < y ** 2) & (y > ival(0))
        ], EnumSATResult.UNSAT),
        ([
             (f == x ** 2 - ival(4))
            & (g == x - ival(1))
            & ((f == ival(0)) | (g == ival(0)))
        ], EnumSATResult.SAT),
    ])
def test_smt_z3_bool_expr(constraints, expected):
    """
        Test to verify that boolean expressions work as expected.
    """

    solver = Z3Solver()

    for constraint in constraints:
        solver.add_constraint(constraint)

    result = solver.check_sat()
    assert result.answer == expected
