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

from typing import Literal

import numpy as np
from numpy.random import Generator

from abspibb.src.datatypes import PROBABILITY_DTYPE


class PolicySampler:
    """
        Sampling machine for stochastic policies.
    """
    def __init__(self, policy: np.ndarray[Literal["2"], np.dtype[PROBABILITY_DTYPE]], gen: Generator):
        """
            Construct the sampler, given a ndarray that represents the policy.
        """
        self.policy = policy
        self.generator = gen

    def sample_action(self, state: int) -> int:
        """
            Sample action using the stochastic policy probabilities.
        """
        # retrieve action probabilities
        p = self.policy[state, :].squeeze()

        # do one trial over the probabilities in the vector p
        action = self.generator.multinomial(1, p).argmax()

        return action
