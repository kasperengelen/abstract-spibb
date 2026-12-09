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

from abspibb.src.smt_utils.expression import BaseExpression, BinaryArithExpr, SumExpr, Variable, RationalValue, \
    UnaryArithExpr, ComparisonExpr, BoolClauseExpression, MultiplicationExpr, ExponentiationExpr


def is_lra_expr(expr: BaseExpression) -> bool:
    """
        Check whether the expression is an LRA expression.

        If an expression contains an NRA expression, then it is not an LRA expression. If an expression multiplies
        two or more variables with eachother, then it is not an LRA expression. Otherwise, it is an LRA expression.
    """
    # keeps that of expressions that contain a variable
    variable_checker = HasVariables()

    # an expression is LRA
    #   -> if all children are LRA.
    #   -> if no two variables
    children = []
    match expr:
        case MultiplicationExpr(left=left, right=right):
            if variable_checker.has_variable(left) and variable_checker.has_variable(right):
                # variables must not be multiplied with variables
                return False
            children = [left, right]
        case BinaryArithExpr(left=left, right=right):
            children = [left, right]
        case ExponentiationExpr(value=value):
            if variable_checker.has_variable(value):
                # variables must not be multiplied with variables
                return False
            children = [value]
        case UnaryArithExpr(value=value):
            children = [value]
        case SumExpr(terms=terms):
            children = terms
        case ComparisonExpr(left=left, right=right):
            children = [left, right]
        case BoolClauseExpression(exprs=exprs):
            children = exprs
        case Variable():
            return True
        case RationalValue():
            return True

    for child in children:
        if not is_lra_expr(child):
            return False

    return True


class HasVariables:
    """
        Class that checks whether an expression contains variables.
    """
    def __init__(self):
        # stores for the BaseExpression with that identifier whether the expression has a variable
        self.object_id_to_value: dict[int, bool] = dict()

    def has_variable(self, expr: BaseExpression) -> bool:
        # check if this has been computed earlier
        if id(expr) in self.object_id_to_value:
            return self.object_id_to_value[id(expr)]

        #
        children = []
        match expr:
            case BinaryArithExpr(left=left, right=right):
                children = [left, right]
            case UnaryArithExpr(value=value):
                children = [value]
            case SumExpr(terms=terms):
                children = terms
            case ComparisonExpr(left=left, right=right):
                children = [left, right]
            case BoolClauseExpression(exprs=exprs):
                children = exprs
            case Variable():
                self.object_id_to_value[id(expr)] = True
                return True
            case RationalValue():
                self.object_id_to_value[id(expr)] = False
                return False

        for child in children:
            if self.has_variable(child):
                self.object_id_to_value[id(expr)] = True
                return True

        self.object_id_to_value[id(expr)] = False
        return False
