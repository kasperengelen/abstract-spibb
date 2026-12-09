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

from abc import ABC
from fractions import Fraction
from typing import Union

from abspibb.src.smt_utils.expression import BaseExpression


class ArithExpr(BaseExpression, ABC):
    """
        Expression that contains:
            - variables,
            - coefficients,
            - addition,
            - subtraction,
            - multiplication,
            - negation
    """
    def __add__(self, other):
        assert isinstance(other, BaseExpression)
        from abspibb.src.smt_utils.expression import AdditionExpr, RationalValue
        if isinstance(self, RationalValue) and self.value == Fraction(0):
            return other

        if isinstance(other, RationalValue) and other.value == Fraction(0):
            return self

        if isinstance(self, RationalValue) and isinstance(other, RationalValue):
            return RationalValue(self.as_frac() + other.as_frac())


        return AdditionExpr(left=self, right=other)

    def __sub__(self, other):
        assert isinstance(other, BaseExpression)
        from abspibb.src.smt_utils.expression import RationalValue, SubtractionExpr

        if isinstance(other, RationalValue) and other.value == Fraction(0):
            return self

        if isinstance(self, RationalValue) and isinstance(other, RationalValue):
            return RationalValue(self.as_frac() - other.as_frac())

        return SubtractionExpr(left=self, right=other)

    def __rsub__(self, other):
        assert isinstance(other, BaseExpression)
        other = _cast_to_arith_expr_(other)
        return other.__sub__(self)

    def __mul__(self, other):
        assert isinstance(other, BaseExpression)
        from abspibb.src.smt_utils.expression import MultiplicationExpr, RationalValue

        if isinstance(self, RationalValue) and isinstance(other, RationalValue):
            return RationalValue(self.as_frac() * other.as_frac())

        return MultiplicationExpr(left=self, right=other)

    def __neg__(self):
        from abspibb.src.smt_utils.expression.UnaryArithExpr import NegationExpr
        return NegationExpr(value=self)

    def __pow__(self, other):
        assert isinstance(other, int)
        from abspibb.src.smt_utils.expression.UnaryArithExpr import ExponentiationExpr
        return ExponentiationExpr(value=self, exp=other)

    def __lt__(self, other):
        assert isinstance(other, ArithExpr)
        from abspibb.src.smt_utils.expression import LTComparison
        return LTComparison(left=self, right=other)

    def __le__(self, other):
        assert isinstance(other, ArithExpr)
        from abspibb.src.smt_utils.expression import LTEComparison
        return LTEComparison(left=self, right=other)

    def __gt__(self, other):
        assert isinstance(other, ArithExpr)
        from abspibb.src.smt_utils.expression import GTComparison
        return GTComparison(left=self, right=other)

    def __ge__(self, other):
        assert isinstance(other, ArithExpr)
        from abspibb.src.smt_utils.expression import GTEComparison
        return GTEComparison(left=self, right=other)

    def __eq__(self, other):
        assert isinstance(other, ArithExpr)
        from abspibb.src.smt_utils.expression import EQComparison
        return EQComparison(left=self, right=other)

    def __ne__(self, other):
        assert isinstance(other, ArithExpr)
        from abspibb.src.smt_utils.expression import NEComparison
        return NEComparison(left=self, right=other)


def _cast_to_arith_expr_(val: Union[ArithExpr, int, Fraction]) -> ArithExpr:
    from abspibb.src.smt_utils.expression import RationalValue
    if isinstance(val, ArithExpr):
        return val
    elif isinstance(val, int):
        return RationalValue.from_int(val)
    elif isinstance(val, Fraction):
        return RationalValue(val)
    else:
        raise ValueError(f"Error, cannot turn type {type(val)} into an ArithExpr")
