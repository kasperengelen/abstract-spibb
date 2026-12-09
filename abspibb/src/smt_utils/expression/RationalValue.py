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

from abspibb.src.smt_utils.expression import ArithExpr


class RationalValue(ArithExpr):
    """
        Expression that represents a rational number.

        NOTE: for now we only support rationals. If a float is needed,
        it should be over- or under-approximated by the closest rational number,
        whichever is safest.
    """
    def __init__(self, value: Fraction):
        self.value = value

    def traverse_postorder(self, visitor):
        visitor.visit(self)

    @classmethod
    def from_int(cls, int_val: int) -> "RationalValue":
        return RationalValue(Fraction(int_val))

    @classmethod
    def from_frac(cls, num: int, denom: int) -> "RationalValue":
        return RationalValue(Fraction(num, denom))

    @classmethod
    def round_up_from_float(cls, val: float, epsilon: "RationalValue") -> "RationalValue":
        val = (Fraction(val) + epsilon.as_frac())
        return RationalValue(val)

    @classmethod
    def round_down_from_float(cls, val: float, epsilon: "RationalValue") -> "RationalValue":
        val = (Fraction(val) - epsilon.as_frac())
        return RationalValue(val)


    def __repr__(self):
        return f"Rat({self.value})"

    def __eq__(self, other):
        return self.value == other.value

    def __ne__(self, other):
        return self.value != other.value

    def __hash__(self):
        return hash(self.value)

    def __truediv__(self, other):
        if isinstance(self, RationalValue) and isinstance(other, RationalValue):
            return RationalValue(self.as_frac() / other.as_frac())
        else:
            raise ValueError("Can only divide RationalValueInstances.")

    def as_float(self) -> float:
        return float(self.value)

    def as_frac(self) -> Fraction:
        return self.value


def max_rat(a: RationalValue, b: RationalValue) -> RationalValue:
    """
        Implements the maximum of two rational values.
    """
    if a.as_frac() >= b.as_frac():
        return a
    else:
        return b


def min_rat(a: RationalValue, b: RationalValue) -> RationalValue:
    """
        Implements the minimum of two rational values.
    """
    if a.as_frac() <= b.as_frac():
        return a
    else:
        return b
