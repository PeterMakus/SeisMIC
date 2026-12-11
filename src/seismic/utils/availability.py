'''
Helpers shared by the data availability overview functions
(:meth:`~seismic.trace_data.waveform.Store_Client.get_data_availability`,
:meth:`~seismic.trace_data.waveform.Store_Client.get_response_availability`,
:func:`~seismic.db.corr_hdf5.get_correlation_availability` and
:mod:`~seismic.plot.plot_availability`).

An availability table is a list of dictionaries (one per row) or, if
requested, a :class:`pandas.DataFrame` with the same columns. Times are
:class:`~obspy.core.utcdatetime.UTCDateTime` objects.

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Friday, 11th December 2026 10:00:00 am
'''
from typing import Iterable, List, Tuple


def rows_to_table(rows: List[dict], as_dataframe: bool = False):
    """
    Return availability rows either as they are (list of dicts) or as a
    :class:`pandas.DataFrame`.

    :param rows: One dictionary per row.
    :type rows: List[dict]
    :param as_dataframe: Return a :class:`pandas.DataFrame`. Requires
        pandas to be installed. Defaults to False.
    :type as_dataframe: bool, optional
    :return: The table
    :rtype: List[dict] or pandas.DataFrame
    """
    if not as_dataframe:
        return rows
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError(
            'as_dataframe=True requires pandas. Install it with '
            '`pip install pandas` or use as_dataframe=False.') from e
    return pd.DataFrame(rows)


def table_to_rows(table) -> List[dict]:
    """
    Inverse of :func:`rows_to_table`: accepts a list of dicts or a
    :class:`pandas.DataFrame` and returns a list of dicts.
    """
    if table is None:
        return []
    if hasattr(table, 'to_dict'):
        # pandas DataFrame
        return table.to_dict('records')
    return list(table)


def merge_intervals(
        intervals: Iterable[Tuple[float, float]],
        tol: float = 0.) -> List[Tuple[float, float]]:
    """
    Merge overlapping or touching (within ``tol``) intervals.

    :param intervals: (start, end) tuples
    :type intervals: Iterable[Tuple[float, float]]
    :param tol: Gaps up to this length are closed, defaults to 0.
    :type tol: float, optional
    :return: Sorted, merged intervals
    :rtype: List[Tuple[float, float]]
    """
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + tol:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged
