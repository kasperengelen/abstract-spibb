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
from enum import Enum

from abspibb.src.smt_utils.expression.BoolExpr import BoolExpr
from abspibb.src.smt_utils.smt.QueryResult import QueryResult


class SMTSolver(ABC):
    """
        Class that allows for solving a system of constraints using an SMT solver.

        This is a base class for other SMT solver classes.
    """
    def add_constraint(self, constraint: BoolExpr):
        """
            Add the constraint to the solver. The constraint will consist of a comparison between expressions.
        """
        raise NotImplementedError()

    def check_sat(self) -> QueryResult:
        """
            Decide whether all the constraints are satisfied.
        """
        raise NotImplementedError()

    def get_constraints(self) -> list[BoolExpr]:
        """
            Retrieve a list of all constraints.
        """
        raise NotImplementedError()


class EnumTheory(Enum):
    """
        Different theories.
    """
    QF_NRA = 0
    QF_LRA = 1
