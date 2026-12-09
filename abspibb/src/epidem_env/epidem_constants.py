from dataclasses import dataclass


@dataclass
class EpidemConstants:
    num_weeks = 27
    num_actions_small = 8
    num_actions_large = 27


EPIDEM_CONSTANTS = EpidemConstants()

