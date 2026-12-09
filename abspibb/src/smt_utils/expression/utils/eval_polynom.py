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

from abspibb.src.smt_utils.expression import ArithExpr, RationalValue, Variable, SubtractionExpr, BaseExpression
from abspibb.src.smt_utils.expression.Valuation import Valuation


def eval_polynom(expression: ArithExpr, valuation: Valuation) -> RationalValue:
    """
        Evaluate the polynomial using the valuation.
    """

    visitor = PolynomEvalVisitor(valuation=valuation)

    expression.traverse_postorder(visitor=visitor)

    return visitor.get_value()


class PolynomEvalVisitor:
    """
        Traverses a polynomial expression and converts it into a RationalValue
    """
    def __init__(self, valuation: Valuation):
        self.next_id = 0

        self.object_id_to_value: dict[int, Fraction] = dict()
        self.most_recent_value: Fraction = None
        self.valuation = valuation

    def _is_expr_visited_(self, expr: BaseExpression) -> bool:
        return id(expr) in self.object_id_to_value

    def _expr_to_value_(self, expr: BaseExpression) -> Fraction:
        return self.object_id_to_value[id(expr)]

    def _add_new_value(self, expr: BaseExpression, value: Fraction):
        self.object_id_to_value[id(expr)] = value

    def visit(self, expr: BaseExpression):
        if self._is_expr_visited_(expr):
            return

        match expr:
            case SubtractionExpr(left=left, right=right):
                left_value = self._expr_to_value_(expr=left)
                right_value = self._expr_to_value_(expr=right)
                self._add_new_value(expr=expr, value=left_value - right_value)
            case RationalValue(value=value):
                self._add_new_value(expr=expr, value=value)
            case Variable(name=name):
                self._add_new_value(expr=expr, value=self.valuation.get_value(variable=Variable(name)).as_frac())
            case _:
                raise ValueError(f"Unknown node type: {type(expr)}")

        # store the last node that was evaluated up until now
        self.most_recent_value = self.object_id_to_value[id(expr)]

    def get_value(self) -> RationalValue:
        """
            Retrieve evaluated expression.
        """
        # the last node that is evaluated, is the root node
        return RationalValue(self.most_recent_value)
