"""
    MIT License

    Copyright (c) 2025 Kasper Engelen, Marnix Suilen, Guillermo A. Pérez.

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

from z3 import ArithRef, Real, RealVal, And, Or

from abspibb.src.smt_utils.expression import BaseExpression, SubtractionExpr, MultiplicationExpr, AndExpr, OrExpr, \
    LTComparison, LTEComparison, GTComparison, GTEComparison, EQComparison, NEComparison, RationalValue, SumExpr, \
    AdditionExpr
from abspibb.src.smt_utils.expression.UnaryArithExpr import NegationExpr, ExponentiationExpr


def expr_to_z3_expr(expression: BaseExpression) -> ArithRef:
    """
        Translate the specified expression into a Z3 expression
    """

    visitor = Z3ExpressionVisitor()

    expression.traverse_postorder(visitor=visitor)

    return visitor.get_value()




class Z3ExpressionVisitor:
    """
        Traverses an expression and converts it into a Z3 expression.
    """
    def __init__(self):
        self.next_id = 0

        self.object_id_to_value: dict[int, ArithRef] = dict()
        self.most_recent_value = None

    def __is_expr_visited__(self, expr: BaseExpression) -> bool:
        return id(expr) in self.object_id_to_value

    def __expr_to_z3_expr__(self, expr: BaseExpression) -> ArithRef:
        return self.object_id_to_value[id(expr)]

    def __add_new_z3_expr(self, expr: BaseExpression, z3_expr: ArithRef):
        self.object_id_to_value[id(expr)] = z3_expr

    def visit(self, expr: BaseExpression):
        if self.__is_expr_visited__(expr):
            return

        from abspibb.src.smt_utils.expression import Variable
        match expr:
            case AdditionExpr(left=left, right=right):
                left_value = self.__expr_to_z3_expr__(expr=left)
                right_value = self.__expr_to_z3_expr__(expr=right)
                self.__add_new_z3_expr(expr=expr, z3_expr=left_value + right_value)
            case SumExpr(terms=terms):
                # convert each term as a Z3 expression and add them all up.
                total_expr = RealVal(0)
                for term in terms:
                    z3_val = self.__expr_to_z3_expr__(expr=term)
                    total_expr = total_expr + z3_val
                self.__add_new_z3_expr(expr=expr, z3_expr=total_expr)
            case SubtractionExpr(left=left, right=right):
                left_value = self.__expr_to_z3_expr__(expr=left)
                right_value = self.__expr_to_z3_expr__(expr=right)
                self.__add_new_z3_expr(expr=expr, z3_expr=left_value - right_value)
            case MultiplicationExpr(left=left, right=right):
                left_value = self.__expr_to_z3_expr__(expr=left)
                right_value = self.__expr_to_z3_expr__(expr=right)
                self.__add_new_z3_expr(expr=expr, z3_expr=left_value * right_value)
            case NegationExpr(value=value):
                z3_value = self.__expr_to_z3_expr__(expr=value)
                self.__add_new_z3_expr(expr=expr, z3_expr=-z3_value)
            case ExponentiationExpr(value=value, exp=exp):
                z3_value = self.__expr_to_z3_expr__(expr=value) ** exp
                self.__add_new_z3_expr(expr=expr, z3_expr=z3_value)
            case AndExpr(exprs=exprs):
                terms = [self.__expr_to_z3_expr__(expr=expr) for expr in exprs]
                self.__add_new_z3_expr(expr=expr, z3_expr=And(terms))
            case OrExpr(exprs=exprs):
                terms = [self.__expr_to_z3_expr__(expr=expr) for expr in exprs]
                self.__add_new_z3_expr(expr=expr, z3_expr=Or(terms))
            case LTComparison(left=left, right=right):
                left_value = self.__expr_to_z3_expr__(expr=left)
                right_value = self.__expr_to_z3_expr__(expr=right)
                self.__add_new_z3_expr(expr=expr, z3_expr=left_value < right_value)
            case LTEComparison(left=left, right=right):
                left_value = self.__expr_to_z3_expr__(expr=left)
                right_value = self.__expr_to_z3_expr__(expr=right)
                self.__add_new_z3_expr(expr=expr, z3_expr=left_value <= right_value)
            case GTComparison(left=left, right=right):
                left_value = self.__expr_to_z3_expr__(expr=left)
                right_value = self.__expr_to_z3_expr__(expr=right)
                self.__add_new_z3_expr(expr=expr, z3_expr=left_value > right_value)
            case GTEComparison(left=left, right=right):
                left_value = self.__expr_to_z3_expr__(expr=left)
                right_value = self.__expr_to_z3_expr__(expr=right)
                self.__add_new_z3_expr(expr=expr, z3_expr=left_value >= right_value)
            case EQComparison(left=left, right=right):
                left_value = self.__expr_to_z3_expr__(expr=left)
                right_value = self.__expr_to_z3_expr__(expr=right)
                self.__add_new_z3_expr(expr=expr, z3_expr=left_value == right_value)
            case NEComparison(left=left, right=right):
                left_value = self.__expr_to_z3_expr__(expr=left)
                right_value = self.__expr_to_z3_expr__(expr=right)
                self.__add_new_z3_expr(expr=expr, z3_expr=left_value != right_value)
            case RationalValue(value=term):
                nom = RealVal(term.numerator)
                denom = RealVal(term.denominator)
                self.__add_new_z3_expr(expr=expr, z3_expr=nom / denom)
            case Variable(name=name):
                self.__add_new_z3_expr(expr=expr, z3_expr=Real(name))
            case _:
                raise ValueError(f"Unknown node type: {type(expr)}")

        # store the last node that was evaluated up until now
        self.most_recent_value = self.object_id_to_value[id(expr)]

    def get_value(self) -> ArithRef:
        """
            Retrieve the Z3 representation of the entire expression after the entire
            tree has been traversed.
        """
        # the last node that is evaluated, is the root node
        return self.most_recent_value
