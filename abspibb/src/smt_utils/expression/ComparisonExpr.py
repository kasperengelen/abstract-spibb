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

from abspibb.src.smt_utils.expression.BoolExpr import BoolExpr
from abspibb.src.smt_utils.expression.ArithExpr import ArithExpr


class ComparisonExpr(BoolExpr, ABC):
    """
        Comparison between two values.
    """
    def __init__(self, left: ArithExpr, right: ArithExpr):
        self.left = left
        self.right = right

    def traverse_postorder(self, visitor):
        self.left.traverse_postorder(visitor)
        self.right.traverse_postorder(visitor)
        visitor.visit(self)


class LTComparison(ComparisonExpr):
    """
        left  < right
    """
    def __init__(self, left: ArithExpr, right: ArithExpr,):
        super().__init__(left=left, right=right)


class GTComparison(ComparisonExpr):
    """
        left > right
    """
    def __init__(self, left: ArithExpr, right: ArithExpr):
        super().__init__(left=left, right=right)


class EQComparison(ComparisonExpr):
    """
        left == right
    """
    def __init__(self, left: ArithExpr, right: ArithExpr):
        super().__init__(left=left, right=right)


class NEComparison(ComparisonExpr):
    """
        left != right
    """
    def __init__(self, left: ArithExpr, right: ArithExpr):
        super().__init__(left=left, right=right)


class LTEComparison(ComparisonExpr):
    """
        left <= right
    """
    def __init__(self, left: ArithExpr, right: ArithExpr):
        super().__init__(left=left, right=right)


class GTEComparison(ComparisonExpr):
    """
        left >= right
    """
    def __init__(self, left: ArithExpr, right: ArithExpr):
        super().__init__(left=left, right=right)
