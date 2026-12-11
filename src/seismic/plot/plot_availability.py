'''
Plot overviews of the available raw data, instrument responses, and
correlations.

The input tables are produced by
:meth:`~seismic.trace_data.waveform.Store_Client.get_data_availability`,
:meth:`~seismic.trace_data.waveform.Store_Client.get_response_availability`
and :func:`~seismic.db.corr_hdf5.get_correlation_availability`.

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Friday, 11th December 2026 10:00:00 am
'''
from collections import defaultdict
from typing import List, Tuple

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from obspy import UTCDateTime

from seismic.utils.availability import merge_intervals, table_to_rows


# Okabe-Ito palette, distinguishable for colour-blind readers
DEFAULT_COLORS = {
    'complete': '#0072B2',     # blue
    'partial': '#E69F00',      # orange
    'response': '#009E73',     # bluish green
    'no_response': '#D55E00',  # vermillion
    'correlation': '#0072B2',  # blue
}


def plot_data_availability(
    raw=None, response=None, group_by: str = 'station',
    min_channels: int = 3, min_coverage: float = .99,
    starttime: UTCDateTime | None = None, endtime: UTCDateTime | None = None,
    ax: plt.Axes | None = None, colors: dict | None = None,
        legend: bool = True) -> plt.Axes:
    """
    Plot the available raw data and instrument responses on a time line,
    one row per station (or per channel).

    Raw data is drawn as a thick bar: ``'complete'`` colour where all data
    is there and ``'partial'`` colour where only some channels
    (``group_by='station'``) or only parts of the day
    (``group_by='channel'``) are available. Instrument responses are drawn
    as a thin bar underneath: ``'response'`` colour where the inventory
    holds a response (for any channel, if ``group_by='station'``) and
    ``'no_response'`` colour where the inventory holds the channel(s) but
    no response.

    :param raw: Output of
        :meth:`~seismic.trace_data.waveform.Store_Client.get_data_availability`,
        defaults to None
    :type raw: list of dicts or pandas.DataFrame, optional
    :param response: Output of
        :meth:`~seismic.trace_data.waveform.Store_Client.get_response_availability`,
        defaults to None
    :type response: list of dicts or pandas.DataFrame, optional
    :param group_by: ``'station'`` (one row per ``NET.STA``) or
        ``'channel'`` (one row per ``NET.STA.LOC.CHA``),
        defaults to 'station'
    :type group_by: str, optional
    :param min_channels: For ``group_by='station'``: number of channels a
        station needs on a given day to count as complete, defaults to 3
    :type min_channels: int, optional
    :param min_coverage: Fraction of a day a channel has to cover to count
        as complete (only meaningful if the table was computed with
        ``check_coverage=True``), defaults to .99
    :type min_coverage: float, optional
    :param starttime: Left limit of the time axis, defaults to None
    :type starttime: UTCDateTime | None, optional
    :param endtime: Right limit of the time axis, defaults to None
    :type endtime: UTCDateTime | None, optional
    :param ax: Axes to plot into, defaults to None (new figure)
    :type ax: plt.Axes | None, optional
    :param colors: Overwrite entries of :data:`DEFAULT_COLORS`, e.g.,
        ``{'complete': 'green', 'partial': 'gold'}``, defaults to None
    :type colors: dict | None, optional
    :param legend: Draw a legend, defaults to True
    :type legend: bool, optional
    :return: The axes
    :rtype: plt.Axes
    """
    if group_by not in ('station', 'channel'):
        raise ValueError("group_by has to be 'station' or 'channel'.")
    c = dict(DEFAULT_COLORS)
    c.update(colors or {})
    raw = table_to_rows(raw)
    response = table_to_rows(response)
    if not raw and not response:
        raise ValueError('Nothing to plot. Provide raw and/or response.')

    def key(row):
        k = '%s.%s' % (row['network'], row['station'])
        if group_by == 'channel':
            k += '.%s.%s' % (row['location'], row['channel'])
        return k

    # Raw data: status per row key and day
    # day -> set of channels with sufficient coverage / with any data
    good = defaultdict(lambda: defaultdict(set))
    anyd = defaultdict(lambda: defaultdict(set))
    for row in raw:
        if row.get('coverage', 1.) <= 0:
            continue
        day = UTCDateTime(row['starttime']).timestamp
        cha = (row['location'], row['channel'])
        anyd[key(row)][day].add(cha)
        if row.get('coverage', 1.) >= min_coverage:
            good[key(row)][day].add(cha)
    need = min_channels if group_by == 'station' else 1
    raw_iv = {}
    for k, days in anyd.items():
        complete, partial = [], []
        for day in days:
            iv = (day, day + 86400)
            if len(good[k][day]) >= need:
                complete.append(iv)
            else:
                partial.append(iv)
        raw_iv[k] = (merge_intervals(complete), merge_intervals(partial))

    # Responses
    tmax = endtime or (
        max(UTCDateTime(r['endtime']) for r in raw) if raw
        else UTCDateTime())
    resp_iv = defaultdict(lambda: ([], []))
    for row in response:
        st = UTCDateTime(row['starttime']) if row['starttime'] is not None \
            else UTCDateTime(0)
        et = UTCDateTime(row['endtime']) if row['endtime'] is not None \
            else tmax
        resp_iv[key(row)][0 if row['has_response'] else 1].append(
            (st.timestamp, et.timestamp))
    resp_iv = {k: (merge_intervals(v[0]), merge_intervals(v[1]))
               for k, v in resp_iv.items()}

    keys = sorted(set(raw_iv) | set(resp_iv))
    ax = _new_ax(ax, len(keys))
    for ii, k in enumerate(keys):
        y0 = ii - .4 if response else ii - .3
        h = .5 if response else .6
        complete, partial = raw_iv.get(k, ([], []))
        _bars(ax, complete, y0, h, c['complete'])
        _bars(ax, partial, y0, h, c['partial'])
        if response:
            has, hasnt = resp_iv.get(k, ([], []))
            # draw "with response" on top: for group_by='station',
            # a station counts as having a response if any channel has one
            _bars(ax, hasnt, ii + .17, .2, c['no_response'])
            _bars(ax, has, ii + .17, .2, c['response'])

    handles = []
    if raw:
        handles.append(Patch(color=c['complete'], label='raw data'))
        handles.append(Patch(color=c['partial'], label=(
            'raw data (< %d channels)' % min_channels
            if group_by == 'station' else 'raw data (incomplete)')))
    if response:
        handles.append(Patch(color=c['response'], label='response'))
        handles.append(Patch(
            color=c['no_response'], label='channel without response'))
    _finish(ax, keys, starttime, endtime, handles if legend else None)
    return ax


def plot_correlation_availability(
    corr, group_by: str = 'channel', starttime: UTCDateTime | None = None,
    endtime: UTCDateTime | None = None, ax: plt.Axes | None = None,
    color: str = DEFAULT_COLORS['correlation'],
        legend: bool = False) -> plt.Axes:
    """
    Plot the times for which correlations are available, one row per
    station combination (or per channel combination).

    :param corr: Output of
        :func:`~seismic.db.corr_hdf5.get_correlation_availability`
    :type corr: list of dicts or pandas.DataFrame
    :param group_by: ``'channel'`` (one row per ``NET.STA.LOC.CHA``
        combination) or ``'station'`` (one row per ``NET.STA`` combination,
        union of all channels), defaults to 'channel'. If the table holds
        several tags, the tag is prepended to the label.
    :type group_by: str, optional
    :param starttime: Left limit of the time axis, defaults to None
    :type starttime: UTCDateTime | None, optional
    :param endtime: Right limit of the time axis, defaults to None
    :type endtime: UTCDateTime | None, optional
    :param ax: Axes to plot into, defaults to None (new figure)
    :type ax: plt.Axes | None, optional
    :param color: Bar colour, defaults to DEFAULT_COLORS['correlation']
    :type color: str, optional
    :param legend: Draw a legend, defaults to False
    :type legend: bool, optional
    :return: The axes
    :rtype: plt.Axes
    """
    if group_by not in ('station', 'channel'):
        raise ValueError("group_by has to be 'station' or 'channel'.")
    corr = table_to_rows(corr)
    if not corr:
        raise ValueError('No correlations to plot.')
    several_tags = len({r['tag'] for r in corr}) > 1
    ivs = defaultdict(list)
    for row in corr:
        k = '%s.%s' % (row['network'], row['station'])
        if group_by == 'channel':
            k += '.%s.%s' % (row['location'], row['channel'])
        if several_tags:
            k = '%s: %s' % (row['tag'], k)
        ivs[k].append((UTCDateTime(row['starttime']).timestamp,
                       UTCDateTime(row['endtime']).timestamp))
    keys = sorted(ivs)
    ax = _new_ax(ax, len(keys))
    for ii, k in enumerate(keys):
        _bars(ax, merge_intervals(ivs[k]), ii - .3, .6, color)
    handles = [Patch(color=color, label='correlations')] if legend else None
    _finish(ax, keys, starttime, endtime, handles)
    return ax


def _new_ax(ax: plt.Axes | None, nrows: int) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(10, max(2., .35 * nrows + 1.2)))
    return ax


def _bars(
    ax: plt.Axes, intervals: List[Tuple[float, float]], y0: float,
        height: float, color: str):
    """Draw (start, end) intervals given as POSIX timestamps."""
    if not intervals:
        return
    xr = [(mdates.date2num(UTCDateTime(s).datetime),
           (e - s) / 86400.) for s, e in intervals]
    ax.broken_barh(xr, (y0, height), facecolors=color, edgecolor='none')


def _finish(ax, keys, starttime, endtime, handles):
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(keys)
    ax.set_ylim(len(keys) - .5, -.5)
    ax.tick_params(axis='y', which='minor', left=False, right=False)
    ax.xaxis_date()
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    if starttime is not None or endtime is not None:
        left, right = ax.get_xlim()
        if starttime is not None:
            left = mdates.date2num(UTCDateTime(starttime).datetime)
        if endtime is not None:
            right = mdates.date2num(UTCDateTime(endtime).datetime)
        ax.set_xlim(left, right)
    ax.grid(axis='x', alpha=.3)
    if handles:
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1, 1),
                  frameon=False)
    ax.figure.tight_layout()
