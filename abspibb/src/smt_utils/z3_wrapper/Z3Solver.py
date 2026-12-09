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

from typing import Optional

from z3 import Z3_L_TRUE, CheckSatResult, Z3_L_FALSE, RatNumRef, ModelRef, Real, SolverFor

from abspibb.src.smt_utils.expression import Variable, RationalValue
from abspibb.src.smt_utils.expression.BoolExpr import BoolExpr
from abspibb.src.smt_utils.expression.Valuation import Valuation
from abspibb.src.smt_utils.smt.SMTSolver import SMTSolver, EnumTheory
from abspibb.src.smt_utils.smt.QueryResult import QueryResult, EnumSATResult
from abspibb.src.smt_utils.z3_wrapper.z3_traverser import expr_to_z3_expr


def __get_variable_value__(variable: Variable, model: ModelRef) -> RationalValue:
    z3_var = Real(variable.get_name())
    value = model[z3_var]
    if isinstance(value, RatNumRef):
        return RationalValue.from_frac(
            num=value.numerator_as_long(),
            denom=value.denominator_as_long()
        )
    else:
        return RationalValue.from_frac(
            num=value.approx().numerator_as_long(),
            denom=value.approx().denominator_as_long()
        )


class Z3Solver(SMTSolver):
    """
        Provides access to the Z3 solver.
    """
    def __init__(self, time_out_ms: Optional[int] = None, theory: EnumTheory = EnumTheory.QF_NRA):
        match theory:
            case EnumTheory.QF_NRA:
                self.z3_solver = SolverFor(logic="QF_NRA")
            case EnumTheory.QF_LRA:
                self.z3_solver = SolverFor(logic="QF_LRA")
            case _:
                raise ValueError(f"Unknown theory: {theory}")
        # self.z3_solver = Solver()
        if time_out_ms is not None:
            self.z3_solver.set(timeout=time_out_ms)

        self.constraints = []

    def add_constraint(self, constraint: BoolExpr):
        z3_constraint = expr_to_z3_expr(expression=constraint)
        self.z3_solver.add(z3_constraint)
        self.constraints.append(constraint)

    def get_constraints(self) -> list[BoolExpr]:
        return self.constraints

    def check_sat(self) -> QueryResult:
        # print(self.z3_solver.to_smt2())
        z3_result = self.z3_solver.check()

        if z3_result == CheckSatResult(Z3_L_TRUE):
            assert self.z3_solver.reason_unknown() != "timeout"
            model = self.z3_solver.model()
            var_names = [str(var_name) for var_name in model]

            # filter out some weird division stuff...
            full_variables = [Variable(var_name) for var_name in var_names if var_name != "/0"]

            witness = Valuation({
                var: __get_variable_value__(variable=var, model=model)
                for var in full_variables})

            return QueryResult(answer=EnumSATResult.SAT, witness=witness)
        elif z3_result == CheckSatResult(Z3_L_FALSE):
            assert self.z3_solver.reason_unknown() != "timeout"
            return QueryResult(answer=EnumSATResult.UNSAT, witness=None)
        else:
            assert self.z3_solver.reason_unknown() == "timeout"
            return QueryResult(answer=EnumSATResult.TIMEOUT, witness=None)
