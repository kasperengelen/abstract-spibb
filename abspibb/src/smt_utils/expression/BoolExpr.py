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
from typing import Iterable

from abspibb.src.smt_utils.expression import BaseExpression


class BoolExpr(BaseExpression, ABC):
    """
        Boolean-valued expression.
    """
    def __and__(self, other):
        """
            Overloads the "&" operator, not the "and" operator!
        """
        assert isinstance(other, BoolExpr)
        return AndExpr([self, other])

    def __or__(self, other):
        """
            Overloads the "|" operator, not the "or" operator!
        """
        assert isinstance(other, BoolExpr)
        return OrExpr([self, other])


class BoolClauseExpression(BoolExpr, ABC):
    """
        Boolean-valued expression that is a clause of boolean-valued expressions.
    """
    def __init__(self, exprs: Iterable[BoolExpr]):
        self.exprs = exprs

    def traverse_postorder(self, visitor):
        for expr in self.exprs:
            expr.traverse_postorder(visitor)

        visitor.visit(self)


class AndExpr(BoolClauseExpression):
    """
        And expression.
    """
    def __init__(self, exprs: Iterable[BoolExpr]):
        super().__init__(exprs)


class OrExpr(BoolClauseExpression):
    """
        Or expression.
    """
    def __init__(self, exprs: Iterable[BoolExpr]):
        super().__init__(exprs)
