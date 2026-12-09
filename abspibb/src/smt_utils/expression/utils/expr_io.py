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


import base64
import pickle

from abspibb.src.smt_utils.expression.BaseExpression import BaseExpression


def deserialise_circuit_pickle(encoded: str) -> BaseExpression:
    """
        Deserialise the specified string into a Node object. This will make use of the pickle library and
        base 64 encoding.
    """
    return pickle.loads(base64.b64decode(encoded))


def serialise_circuit_pickle(node: BaseExpression) -> str:
    """
        Serialise the specified Node object into a string. This will make use of the pickle library and
        base 64 encoding.
    """
    ps = pickle.dumps(node)
    return base64.b64encode(ps).decode('ascii')
