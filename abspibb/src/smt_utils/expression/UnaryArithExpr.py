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

from abspibb.src.smt_utils.expression import ArithExpr


class UnaryArithExpr(ArithExpr):
    def __init__(self, value: ArithExpr):
        super().__init__()
        self.value = value

    def traverse_postorder(self, visitor):
        self.value.traverse_postorder(visitor)
        visitor.visit(self)


class NegationExpr(UnaryArithExpr):
    """
        Negation of one expression.
    """
    def __init__(self, value: ArithExpr):
        super().__init__(value=value)


class ExponentiationExpr(UnaryArithExpr):
    """
        Exponentiation expression.
    """
    def __init__(self, value: ArithExpr, exp: int):
        assert isinstance(exp, int)
        super().__init__(value=value)
        self.exp = exp
