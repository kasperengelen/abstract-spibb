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
from typing import Callable


def binary_search(lower: Fraction, upper: Fraction,
                  predicate: Callable[[Fraction], bool], tol: Fraction, debug_print: bool = False) -> Fraction:
    """
        Finds the lowest possible value in the range (lower, upper) for which the predicate is known to be true.
        This value will be within "tol" of the actual value.
    """

    while (upper - lower) >= tol:
        # run the check on mid
        #   * if satisfied => update upper
        #   * if not satisfied => update lower
        mid = (lower + upper) / Fraction(2)
        if debug_print:
            print(f"Checking value '{mid}' in range [{lower}, {upper}]")
        result = predicate(mid)
        if result:
            # if the result is satisfied, then we have found a better upper bound (that is less than the prev one)
            if debug_print:
                print("\t => True")
            upper = mid
        else:
            # if the result is not satisfied, then we have found a better lower bound (that is higher than the prev one)
            if debug_print:
                print("\t => False")
            lower = mid

        assert lower <= upper, "Error, lower must be less than or equal to upper."

    assert (upper - lower) < tol, "Error, something went wrong."

    return upper
