from dataclasses import dataclass

import numpy as np


@dataclass
class SummaryStatistics:
    average: float
    maximum: float
    minimum: float
    stddev: float


@dataclass
class WeekInfo:
    """
        This gives the summary statistics for the last day of the week.
    """
    deaths: SummaryStatistics
    hosp_icu: SummaryStatistics
    hosp_other: SummaryStatistics

    def __init__(self, **kwargs):
        if isinstance(kwargs["deaths"], dict):
            kwargs["deaths"] = SummaryStatistics(**kwargs["deaths"])

        if isinstance(kwargs["hosp_icu"], dict):
            kwargs["hosp_icu"] = SummaryStatistics(**kwargs["hosp_icu"])

        if isinstance(kwargs["hosp_other"], dict):
            kwargs["hosp_other"] = SummaryStatistics(**kwargs["hosp_other"])

        self.deaths = kwargs["deaths"]
        self.hosp_icu = kwargs["hosp_icu"]
        self.hosp_other = kwargs["hosp_other"]



def get_summary_stats(values: np.ndarray) -> SummaryStatistics:
    """
        Compute summary statistics for the array.
    """
    return SummaryStatistics(
        average=int(np.mean(values)),
        maximum=int(np.max(values)),
        minimum=int(np.min(values)),
        stddev=int(np.std(values))
    )


def get_epi_data_from_single_day_state(single_day_state: np.ndarray) -> tuple[float, float, float]:
    """
        Retrieve a tuple (i_hosp, i_icu, deaths) from the state of a single day.

        NOTE: the full state is 7 days!
    """

    assert single_day_state.shape == (13, 10), f"Error: expected shape (13, 10) got {single_day_state.shape}"

    i_hosp = single_day_state[-3].sum()
    i_icu = single_day_state[-2].sum()
    deaths = single_day_state[-1].sum()

    return i_hosp, i_icu, deaths

