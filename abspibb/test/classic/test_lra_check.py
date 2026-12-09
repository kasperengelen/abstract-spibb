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

from abspibb.src.smt_utils.expression import Variable, RationalValue, AndExpr, OrExpr
from abspibb.src.smt_utils.expression.utils.check_lra import is_lra_expr

x = Variable("x")
y = Variable("y")
z = Variable("z")


def ival(value: int) -> RationalValue:
    return RationalValue.from_int(value)


def frac(num: int, denom: int) -> RationalValue:
    return RationalValue.from_frac(num, denom)


class TestLRAChecker:
    def test_simple(self):
        """
            Test some very simple expression.
        """

        expr = x * ival(4) + frac(1, 1000) > frac(2, 3)

        assert is_lra_expr(expr)

    def test_mult_lra(self):
        """
            Test to verify that multiplying two LRA formula's does not always produce an LRA formula.
        """

        expr_1 = x * ival(7) + x * frac(39, 32320)
        expr_2 = y * ival(-243) + y * frac(-39, 98976)

        assert is_lra_expr(expr_1)
        assert is_lra_expr(expr_2)

        expr_3 = expr_1 * expr_2

        assert not is_lra_expr(expr_3)

    def test_exponentiation(self):
        """
            Test to verify that raising a variable to a power does not produce an LRA formula.
        """
        expr_1 = (x ** 2) * frac(33, 7238) + ival(2392)

        assert not is_lra_expr(expr_1)

    def test_no_vars(self):
        """
            Any expression that only contains constants is an LRA formula.
        """
        assert is_lra_expr(ival(4))
        assert is_lra_expr(frac(4, 8223))
        assert is_lra_expr(frac(4, 8223) * ival(-7))

    def test_weighted_sum(self):
        """
            A SumExpr should be an LRA if all its terms are LRA expression.
        """
        from abspibb.src.smt_utils.expression import SumExpr
        sum = SumExpr(terms=[
            x * ival(7),
            y * ival(-243),
            z * frac(-786, 8273590),
            x * ival(2948)
        ])

        assert is_lra_expr(sum)

    def test_comparison(self):
        """
            Comparing LRA expressions is an LRA expression.
        """
        expr_1 = x * ival(7) + x * frac(39, 32320)
        expr_2 = y * ival(-243) + y * frac(-39, 98976)

        assert is_lra_expr(expr_1)
        assert is_lra_expr(expr_2)

        assert is_lra_expr(expr_1 > expr_2)
        assert is_lra_expr(expr_1 < expr_2)
        assert is_lra_expr(expr_1 >= expr_2)
        assert is_lra_expr(expr_1 <= expr_2)
        assert is_lra_expr(expr_1 != expr_2)
        assert is_lra_expr(expr_1 == expr_2)

    def test_and(self):
        """
            And clause.
        """
        expr_1 = x * ival(7) + x * frac(39, 32320)
        expr_2 = y * ival(-243) + y * frac(-39, 98976)
        expr_3 = x * ival(2948) + z * frac(8387, 938374)

        assert is_lra_expr(expr_1)
        assert is_lra_expr(expr_2)
        assert is_lra_expr(expr_3)

        assert is_lra_expr((expr_1 > expr_2) & (expr_3 < expr_2))
        assert is_lra_expr(AndExpr(exprs=[(expr_1 > expr_2), (expr_3 < expr_2)]))

    def test_or(self):
        """
            Or clause.
        """
        expr_1 = x * ival(7) + x * frac(39, 32320)
        expr_2 = y * ival(-243) + y * frac(-39, 98976)
        expr_3 = x * ival(2948) + z * frac(8387, 938374)

        assert is_lra_expr(expr_1)
        assert is_lra_expr(expr_2)
        assert is_lra_expr(expr_3)

        assert is_lra_expr((expr_1 > expr_2) | (expr_3 < expr_2))
        assert is_lra_expr(OrExpr(exprs=[(expr_1 > expr_2), (expr_3 < expr_2)]))

    def test_var(self):
        """
            Variables are LRA expressions.
        """
        assert is_lra_expr(Variable("x"))
        assert is_lra_expr(Variable("abc"))
