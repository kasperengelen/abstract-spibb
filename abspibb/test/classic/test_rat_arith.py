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

import pytest

from abspibb.src.smt_utils.expression import RationalValue


@pytest.mark.parametrize("a,b,result", [
    (RationalValue.from_frac(1,2), RationalValue.from_frac(1, 2), RationalValue.from_frac(2, 2)),
    (RationalValue.from_frac(3691,2279), RationalValue.from_frac(-60, 2279), RationalValue.from_frac(3631, 2279)),
    (RationalValue.from_frac(3691,2279), RationalValue.from_frac(-40321, 2279), RationalValue.from_frac(-36630, 2279)),
])
def test_rational_arithmetic_addition(a: RationalValue, b: RationalValue, result: RationalValue):
    """
        Assert that constant folding for rational values works correctly.
    """
    assert a + b == result


@pytest.mark.parametrize("a,b,result", [
    (RationalValue.from_frac(1,2), RationalValue.from_frac(1, 2), RationalValue.from_frac(0, 2)),
    (RationalValue.from_frac(3691,2279), RationalValue.from_frac(-60, 2279), RationalValue.from_frac(3751, 2279)),
    (RationalValue.from_frac(3691,2279), RationalValue.from_frac(-40321, 2279), RationalValue.from_frac(44012, 2279)),
])
def test_rational_arithmetic_subtraction(a: RationalValue, b: RationalValue,
                                         result: RationalValue):

    assert a - b == result
