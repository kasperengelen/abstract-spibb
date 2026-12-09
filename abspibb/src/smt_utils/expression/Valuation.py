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

from typing import Iterable

from abspibb.src.smt_utils.expression import Variable, RationalValue, EQComparison


class Valuation:
    """
        Assigns exact rational values to one or more variables.
    """
    def __init__(self, values: dict[Variable, RationalValue]):
        self.values = values

    def get_value(self, variable: Variable) -> RationalValue:
        return self.values[variable]

    def has_value(self, variable: Variable) -> bool:
        return variable in self.values

    def get_constraints(self) -> Iterable[EQComparison]:
        """
            Re-interpret the valuation as a set of equality constraints.
        """
        for variable, value in self.values.items():
            yield EQComparison(variable, value)

    def __eq__(self, other: "Valuation") -> bool:
        assert isinstance(other, Valuation)

        return self.values == other.values



    def __repr__(self):
        retval = f"Valuation {id(self)}:"

        for variable, value in self.values.items():
            retval += f"\n\t{variable}: {value}"

        if len(self.values) == 0:
            retval += "\n\t==EMPTY=="

        return retval

    def __str__(self):
        return repr(self)
