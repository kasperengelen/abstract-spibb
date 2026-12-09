"""
    MIT License

    Copyright (c) 2018 Romain Laroche, Paul Trichelair, Rémi Tachet des Combes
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

import numpy as np

from abspibb.src.abstractions.abstraction import Abstraction
from abspibb.src.abstractions.error_bound import get_error_bounds
from abspibb.src.benchmarks.MDP import MDP
from abspibb.src.benchmarks.benchmark_common import get_zero_ndarray_rational
from abspibb.src.spibb.mle_instantiation import sas_to_sa_rewards


def frac_max(a: Fraction, b: Fraction) -> Fraction:
    """
        Take the max of two fractions.
    """
    if a >= b:
        return a
    else:
        return b


def frac_min(a: Fraction, b: Fraction) -> Fraction:
    """
        Take the minimum of two factions.
    """
    if a <= b:
        return a
    else:
        return b


def _get_overlap_rat_(interval_1: tuple[Fraction, Fraction], interval_2: tuple[Fraction, Fraction]) -> Fraction:
    """
        Get the overlap between two intervals.
    """
    return frac_max(
        Fraction(0, 1),
        frac_min(interval_1[1], interval_2[1]) - frac_max(interval_1[0], interval_2[0])
    )


def get_waterfall_rational(big: bool) -> MDP:
    """
        This is a modification of the Waterfall/Wet chicken benchmark from the paper "More for Less: Safe Policy
        Improvement With Stronger Performance Guarantees" by Patrick Wienhöft, Marnix Suilen, Thiago D. Simão,
        Clemens Dubslaff, Christel Baier, Nils Jansen

        The original benchmark comes from the paper 'Efficient Uncertainty Propagation for Reinforcement Learning with
        Limited Data' by Alexander Hans and Steffen Udluft

        This re-implementation uses rational values instead of floating point values, for better compatibility
        with SMT-solvers, exact arithmetic, etc.

        This returns a tuple (probs, rewards). Probs is a dict that maps (s,a,s') onto a Fraction that represents
        P(s,a,s'). Rewards is a dict that maps (s,s') onto an integer that represents R(s,s').

        Some values:
        - length = 5
        - width = 5
        - max_turbulence = Fraction(7, 2)  # 3.5
        - max_velocity = 3

        Explanation
        -----------
            Let x be the vertical coordinate, with x=0 at the top and x=4 at the bottom. We have x is
            in {0, ..., width-1}. Take y to be the horizontal coordinate with y=0 on the left and y=4 on the right.
            We have that y is in {0, ..., length-1}.

            We then get a 5x5 grid with the following state numbers:
            0  ... 4
            5  ... 9
            10 ... 14
            15 ... 19
            20 ... 24

            The waterfall is at the bottom of the field. If it is reached, we reset to state 0. The top of the
            field has a "clipping" effect, such that we cannot go beyond x=0.

            The game is stochastic, and the stochasticity is determined by the "turbulence". The turbulence and
            velocity is the same for all x values, but differs between y values. On the left (y=0) we have high
            turbulence and low velocity, on the right (y=4) we have low turbulence and high velocity.

            The moment is determined as follows: an interval is constructed over y values:
                x_values = x_current + action + velocity +- turbulence.
            The turbulence thus determines the size of the interval. We then look how much that interval overlaps
            with the area beyond x=4 or x=0. This "overshoot area" then determines the probability mass of resetting
            (going back to state 0) or clipping at the top of the playing field.

            The y-dimension movement left and right is deterministic. It is determined by the current y value and
            the chosen action, with clipping left and right.

            The actions are [name : (x,y)]:
                'Drift': (0, 0),
                'Neutral': (-1, 0),
                'Max': (-2, 0),
                'Left': (0, -1),
                'Right': (0, 1).

            If "big" is set to true, the whole thing is generalised to a 15x15 grid.
    """

    if big:
        length = 15
        width = 15
    else:
        length = 5
        width = 5

    max_turbulence = Fraction(7, 2)  # 3.5
    max_velocity = 3

    # maps actions to the moment vectors
    actions = {
        'Drift': (0, 0),
        'Neutral': (-1, 0),
        'Max': (-2, 0),
        'Left': (0, -1),
        'Right': (0, 1)
    }

    num_states = width * length
    num_actions = len(actions)

    probs = get_zero_ndarray_rational(shape=(num_states, num_actions, num_states))

    # we construct the outgoing transitions for each state
    for state in range(num_states):
        # get x and y coordinates from state integer identifier
        x = state // length  # since state is in {0, width*length-1}, we have x between 0 and width-1
        y = state % length  # y is always between 0 and length-1

        # these are the same for every x value.
        #   all the way left => low velocity, high turbulence
        #   all the way right => high velocity, low turbulence
        velocity = Fraction(max_velocity * y, width)
        turbulence = max_turbulence - velocity

        # we construct the outgoing transitions for each action
        for action_id, action in enumerate(actions.keys()):
            action_coordinates = actions[action]

            # this one differs, and depends on x, and also on y (since velo and turb are functions of y)
            # this will be an interval over possible x values (i.e. forward-backward in line with the current.)
            target_interval = (
                x + action_coordinates[0] + velocity - turbulence,
                x + action_coordinates[0] + velocity + turbulence
            )

            # We will construct various intersections on intervals. The bigger the intersection, the higher
            #   the probability. The length of the intersection is in [0, 2*turbulence]. This correction factor
            #   is used to normalise that to [0, 1]
            correction = Fraction(1, 2 * turbulence) # depends only on y (i.e., the correct differs from left to right)

            # the probability that we end up on land, given the turbulence
            #   we assume the turbulence is uniform
            prob_mass_on_land = correction * _get_overlap_rat_(
                (-max_turbulence - 2, -Fraction(1, 2)), target_interval)
            # -self.max_turbulence - 2 should be the lowest possible

            # the probability that we end up in the waterfall, given the turbulence
            #   we assume the turbulence is uniform
            prob_mass_waterfall = correction * _get_overlap_rat_(
                (length - Fraction(1, 2), length + max_turbulence + max_velocity), target_interval)
            # self.length + self.max_turbulence + self.max_velocity should be the highest possible

            # For the up-down y-direction, we move in the direction of the action (left, right, the boat is
            #   facing towards positive x), and have a self-loop on the boundaries
            y_hat = y + action_coordinates[1]
            if y_hat < 0:
                y_new = 0
            elif y_hat >= width:
                y_new = width - 1
            else:
                y_new = y_hat

            # if we get to the waterfall, we go to (0,0)
            probs[state, action_id, 0] += prob_mass_waterfall
            assert isinstance(prob_mass_waterfall, Fraction)

            # if we go beyond x=0, we go to (x=0, y_new). Note that y_new might be different from y_old
            probs[state, action_id, y_new] += prob_mass_on_land
            assert isinstance(prob_mass_on_land, Fraction)

            # we now go over the x-direction, which depends on turbulence.
            #   For each x, we wish to determine the probability of landing on (x, y_new).
            for x_hat in range(width):
                # small epsilon-interval around x, to prevent exact comparisons
                x_hat_interval = (x_hat - Fraction(1, 2), x_hat + Fraction(1, 2))

                # this is the amount of probability mass of the result (i.e., target interval) that intersects with
                #   this location (i.e., x_hat_interval)
                prob_mass = correction * _get_overlap_rat_(
                    x_hat_interval, target_interval)

                # assign prob mass to that target.
                probs[state, action_id, x_hat * length + y_new] += prob_mass
                assert isinstance(prob_mass, Fraction)

    # create rewards
    rewards = get_zero_ndarray_rational(shape=(num_states, num_actions, num_states))
    for state in range(num_states):
        for action in range(num_actions):
            for next_state in range(num_states):
                rewards[state, action, next_state] = next_state // width

    sa_rewards = sas_to_sa_rewards(probs, rewards)

    return MDP(probabilities=probs, initial_state=0, rewards=sa_rewards)


def get_waterfall_float(big: bool):
    """
        Create a float representation of the waterfall benchmark.
    """

    mdp = get_waterfall_rational(big=big)

    probs_float = np.zeros(shape=(mdp.get_num_states(), mdp.get_num_actions(), mdp.get_num_states()))
    rewards_float = np.zeros(shape=(mdp.get_num_states(), mdp.get_num_actions()))

    for state in range(mdp.get_num_states()):
        for action in range(mdp.get_num_actions()):
            rewards_float[state, action] = float(mdp.get_rewards()[state, action])
            for next_state in range(mdp.get_num_states()):
                probs_float[state, action, next_state] = float(mdp.get_probs()[state, action, next_state])

    return MDP(probabilities=probs_float, initial_state=0, rewards=rewards_float)


def get_waterfall_abstraction_column(big: bool) -> Abstraction:
    """
        Get the abstraction of the waterfall benchmark. This abstraction divides x values into three buckets,
        and merges states when their y values are identical and their x values belong to the same bucket.
        The buckets are {x = 0, 0 < x < width-1, x=width-1}.

        Given that we are merging different y values, the abstract grid will be 3xLENGTH, with 3 distinct x values,
        and 'LENGTH' distinct y values. The width is thus 3, and the length is 'LENGTH'. Therefore, the abstract state
        identifiers are "state = abstract x * width + y".
    """

    if big:
        length = 15
        width = 15
    else:
        width = 5
        length = 5

    # we group states based on the y value.
    num_states = width * length

    # abstract IDs for states on the left of the playing field (low y vals)
    #   abstract x = 0 => offset = width * 0
    y_to_states_x_min: dict[int, set[int]] = {
        y: set() for y in range(length)
    }

    # abstract IDs for states in the middle of the playing field (medium y vals)
    #   abstract x = 1 => offset = width * 1
    y_to_states_x_inner: dict[int, set[int]] = {
        width + y: set() for y in range(length)
    }

    # abstract IDs for states on the right of the playing field (high y vals)
    #   abstract x = 2 => offset = width * 2
    y_to_states_x_max: dict[int, set[int]] = {
        width*2 + y: set() for y in range(length)
    }

    for state in range(num_states):
        x = state // length
        y = state % length

        # add to the right bucket
        if x == 0:
            # abstract x = 0 => abs state = y
            y_to_states_x_min[y].add(state)
        elif x == width-1:
            # abstract x = 2 => abs state = y + 2*width
            y_to_states_x_max[y + width*2].add(state)
        else:
            # abstract x = 1 => abs state = y + 1*width
            y_to_states_x_inner[y + width].add(state)

    return Abstraction(num_concrete_states=num_states, abs_to_concrete=y_to_states_x_min | y_to_states_x_inner | y_to_states_x_max)


def _split_into_three_equal_parts_(numbers: list[int]):
    """
        Split the specified list into three equal parts.
    """

    # evenly divide using integer division
    total = len(numbers)
    base_size = total // 3
    sizes = [base_size] * 3

    # we now have evenly distributed the items, except the values in
    #   the remainder. We adjust the sizes of the buckets accordingly.
    remainder = total % 3
    # Distribute remainder
    for i in range(remainder):
        sizes[i] += 1

    chunks = []
    index = 0
    for size in sizes:
        chunk = numbers[index:index + size]
        chunks.append(chunk)
        index += size

    return chunks


def get_waterfall_abstraction_rows(big: bool) -> Abstraction:
    """
        Get the abstraction of the waterfall benchmark. This abstraction divides y values into three buckets,
        and merges states when their x values are identical and their y values belong to the same bucket.

        Given that we are merging different y values, the abstract grid will be WIDTHx3, with 'WIDTH' distinct x values,
        and 3 distinct y values. The width is thus 'WIDTH', and the length is 3. Therefore, the abstract state
        identifiers are "state = abstract y * length + x".
    """

    if big:
        length = 15
        width = 15
    else:
        width = 5
        length = 5

    # we group states based on the y value.
    num_states = width * length

    # abstract IDs for states on the left of the playing field (low y vals)
    #   abstract y = 0 => offset = length * 0
    abs_to_states_left: dict[int, set[int]] = {
        x: set() for x in range(width)
    }

    # abstract IDs for states in the middle of the playing field (medium y vals)
    #   abstract y = 1 => offset = length * 1
    abs_to_states_middle: dict[int, set[int]] = {

        length + x: set() for x in range(width)
    }

    # abstract IDs for states on the right of the playing field (high y vals)
    #   abstract y = 2 => offset = length * 2
    abs_to_states_right: dict[int, set[int]] = {
        length*2 + x: set() for x in range(width)
    }

    y_vals_left, y_vals_middle, y_vals_right = _split_into_three_equal_parts_(list(range(length)))

    y_vals_left = set(y_vals_left)
    y_vals_middle = set(y_vals_middle)
    y_vals_right = set(y_vals_right)

    covered_y_vals = (y_vals_left.union(y_vals_middle).union(y_vals_right))

    assert covered_y_vals == set(range(length)), "Error: bug in abstraction"

    for state in range(num_states):
        x = state // length
        y = state % length

        # add to the correct bucket
        if y in y_vals_left:
            # abstract y = 0 => abs state = x
            abs_to_states_left[x].add(state)
        elif y in y_vals_middle:
            # abstract y = 1 => abs state = x + 1*length
            abs_to_states_middle[x + length].add(state)
        elif y in y_vals_right:
            # abstract y = 2 => abs state = x + 2*length
            abs_to_states_right[x + length*2].add(state)
        else:
            raise ValueError("Error, invalid state.")

    return Abstraction(num_concrete_states=num_states,
                       abs_to_concrete=abs_to_states_left | abs_to_states_middle | abs_to_states_right)
