'''
Fair comparison of coda stretching and ambient noise spectroscopy on the
tutorial data set (X9.IR1, HHE, Zhupanov earthquake 2016-01-30 03:25 UTC).

Both methods are run with matched

* time windows (1 h or 6 h, moved by 1 h, no extra smoothing),
* frequency band (2 - 4 Hz),
* lapse time / quefrency range (3.5 - ~25 s): the coda is measured between
  3.5 and 25 s lapse time (both sides). For the spectroscopy, the Gaussian
  split removes quefrencies below 3.5 Hz^-1 (= s) and the length of the
  short-time windows (51.2 s) limits the quefrencies to below 25.6 s,
* averaging within a time window (mean or median).

For the coda, the median stack is not available in SeisMIC (CorrBulk.resample
always uses the mean). Here, it is implemented by temporarily replacing
:func:`seismic.monitor.post_corr_process.corr_mat_resample` with a median
version (see :func:`median_corr_mat_resample`); the library is unchanged.

**Shared preprocessing (the "true" comparison).** In the variants above,
the coda is computed from the tutorial's correlations (one-bit normalised,
2 - 4 Hz), whereas the spectroscopy reads the raw data (only detrended and
resampled). In the ``*_shared_*`` variants, both methods are computed from
the *same* preprocessed data in a single pass: :class:`SharedCorrelator` is
a :class:`~seismic.correlate.correlate.Correlator` that, for every hourly
window, applies the Correlator's own time-domain preprocessing (taper 2 %,
linear detrend, 2 - 4 Hz bandpass and - for ``onebit`` - the sign
normalisation) to a copy of the data and computes the short-time amplitude
spectra from it, before correlating the original window as usual. Reading,
stream filter (0.01 - 12.49 Hz), resampling to 25 Hz, gap handling and the
hourly segmentation are therefore identical for both methods. The
correlations are written to ``data/fair/corr_shared_<onebit|noonebit>``,
the spectrograms to ``data/fair/spectrograms_shared_<onebit|noonebit>``.
This pass has to run in a single process (no mpirun).

Remaining, method-inherent differences: the coda side additionally applies
the frequency-domain cosine filter (1.33-2-4-6 Hz), normalises each
correlation, normalises each hourly correlation to its maximum before
stacking (Monitor) and measures on the autocorrelation, i.e. the power
spectrum of the full hour. The spectroscopy uses Hann-tapered 51.2 s windows
(50 % overlap) of each hour, the amplitude spectrum, and the normalisation
of eq. 12.

Results are written to ``data/fair/<variant>`` (one DV file per variant).
Run this script from the ``examples`` folder (after ``correlate.py`` and the
spectroscopy tutorial) to compute all variants and print a summary table::

    python fair_comparison.py

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
'''
from glob import glob
import os
from unittest import mock
import warnings

import numpy as np
from obspy import UTCDateTime
import yaml

from seismic.correlate.correlate import Correlator, st_to_np_array
from seismic.monitor import post_corr_process as pcp
from seismic.monitor.dv import read_dv, DV
from seismic.monitor.monitor import Monitor
from seismic.spectroscopy.db import SpectrogramDataBase, spec_FMTSTR
from seismic.spectroscopy.spectra import amplitude_spectrogram
from seismic.spectroscopy.spectroscope import Spectroscope
from seismic.trace_data.waveform import Store_Client
from seismic.utils.fetch_func_from_str import func_from_str

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, 'data')
FAIR = os.path.join(ROOT, 'fair')
EQ_TIME = UTCDateTime(2016, 1, 30, 3, 25)
START, END = '2016-01-25 00:00:00.0', '2016-02-05 00:00:00.0'

# lapse time range of the coda in s (both sides)
TW_START, TW_END = 3.5, 25.
# short-time window of the spectroscopy that limits the quefrency to
# win_len / 2 = 25.6 s (1024 samples at 20 Hz)
SPEC_WIN_LEN = 51.2

#: The variants of the comparison: name -> (method, settings)
VARIANTS = {}
for _w in (1, 6):
    for _avg in ('mean', 'median'):
        VARIANTS[f'coda_{_w}h_{_avg}'] = dict(
            method='coda', win_h=_w, averaging=_avg, freq=(2, 4),
            tw=(TW_START, TW_END - TW_START), smooth_wsize=None)
        VARIANTS[f'spec_{_w}h_{_avg}'] = dict(
            method='spec', win_h=_w, averaging=_avg, freq=(2, 4),
            smooth=TW_START, spec_win_len=SPEC_WIN_LEN)
# spectroscopy with the full quefrency range of the 102.4 s windows
# (3.5 - 51.2 s): shows the effect of the longer "lapse time" range
for _w in (1, 6):
    VARIANTS[f'spec_{_w}h_median_q51'] = dict(
        method='spec', win_h=_w, averaging='median', freq=(2, 4),
        smooth=TW_START, spec_win_len=102.4)
# true comparison: both methods computed from the same preprocessed data,
# with (headline) and without one-bit normalisation
for _pre in ('onebit', 'noonebit'):
    for _w in (1, 6):
        for _avg in ('mean', 'median'):
            VARIANTS[f'coda_{_w}h_{_avg}_shared_{_pre}'] = dict(
                method='coda', win_h=_w, averaging=_avg, freq=(2, 4),
                tw=(TW_START, TW_END - TW_START), smooth_wsize=None,
                shared=_pre)
            VARIANTS[f'spec_{_w}h_{_avg}_shared_{_pre}'] = dict(
                method='spec', win_h=_w, averaging=_avg, freq=(2, 4),
                smooth=TW_START, spec_win_len=SPEC_WIN_LEN, shared=_pre)
# baselines: the settings of the two tutorials
VARIANTS['coda_baseline'] = dict(
    method='coda', win_h=1, averaging='mean', freq=(2, 4), tw=(3.5, 8.5),
    smooth_wsize=4)
VARIANTS['spec_baseline'] = dict(
    method='spec', win_h=6, averaging='median', freq=(1.5, 5.),
    smooth=1.0, spec_win_len=102.4)


def median_corr_mat_resample(data, stats, start_times, end_times=[]):
    """
    Same as :func:`seismic.monitor.post_corr_process.corr_mat_resample`,
    but stacks the correlation functions in each bin with the median
    instead of the mean.
    """
    otime = np.array([ii.timestamp for ii in stats['corr_start']])
    stime = np.array([UTCDateTime(t).timestamp for t in start_times])
    etime = np.array([UTCDateTime(t).timestamp for t in end_times])
    nmat = np.full((len(stime), data.shape[1]), np.nan)
    for ii in range(len(stime)):
        ind = np.nonzero((otime >= stime[ii]) & (otime < etime[ii]))[0]
        if len(ind):
            nmat[ii, :] = np.nanmedian(data[ind, :], axis=0)
    stats['corr_start'] = [UTCDateTime(st) for st in stime]
    stats['corr_end'] = [UTCDateTime(et) for et in etime]
    stats['npts'] = data.shape[1]
    return nmat, stats


def _load_params() -> dict:
    with open(os.path.join(HERE, 'params.yaml')) as f:
        options = yaml.load(f, Loader=yaml.FullLoader)
    options['proj_dir'] = ROOT
    options['log_level'] = 'WARNING'
    return options


class SharedCorrelator(Correlator):
    """
    A :class:`~seismic.correlate.correlate.Correlator` that also computes
    the short-time amplitude spectra of the data that it correlates, after
    applying its own time-domain preprocessing (``TDpreProcessing``) to
    them. Correlation and spectroscopy thus see identically preprocessed
    data. Single process only.
    """
    def __init__(self, options: dict, store_client: Store_Client,
                 spec_win_len: float):
        super().__init__(options, store_client=store_client)
        self.spec_win = int(round(spec_win_len * self.sampling_rate))
        self.spec_chunks = {}

    def _td_preprocess(self, A: np.ndarray) -> np.ndarray:
        # same steps as in Correlator._pxcorr_matrix
        corr_args = self.options['corr_args']
        params = {k: v for k, v in corr_args.items()
                  if 'Processing' not in k}
        params['sampling_rate'] = self.sampling_rate
        np.nan_to_num(A, copy=False)
        for proc in corr_args['TDpreProcessing']:
            A = func_from_str(proc['function'])(A, proc['args'], params)
        return A

    def _pxcorr_inner(self, st, inv):
        stc = st.copy()
        npts = max(tr.stats.npts for tr in stc)
        starts = [tr.stats.starttime for tr in stc]
        A, stc = st_to_np_array(stc, npts)
        A = self._td_preprocess(A)
        for row, tr, t0 in zip(A, stc, starts):
            S, freqs, t_rel = amplitude_spectrogram(
                row, self.sampling_rate, self.spec_win, 0.5, 1)
            if not S.shape[1]:
                continue
            key = (tr.stats.network, tr.stats.station,
                   tr.stats.location or '-', tr.stats.channel)
            self.spec_chunks.setdefault(key, []).append(
                (S, freqs, t_rel + t0.timestamp))
        return super()._pxcorr_inner(st, inv)


def shared_preprocessing(pre: str, force: bool = False):
    """
    Computes correlations and spectrograms from the same preprocessed data
    (see :class:`SharedCorrelator`). ``pre`` is ``'onebit'`` (the
    tutorial's preprocessing) or ``'noonebit'`` (same without the sign
    normalisation).
    """
    corr_sub = f'fair/corr_shared_{pre}'
    spec_sub = f'fair/spectrograms_shared_{pre}'
    if glob(os.path.join(ROOT, spec_sub, '*.h5')) and glob(
            os.path.join(ROOT, corr_sub, '*.h5')) and not force:
        return
    options = _load_params()
    options['co']['subdir'] = corr_sub
    if pre == 'noonebit':
        options['co']['corr_args']['TDpreProcessing'] = [
            p for p in options['co']['corr_args']['TDpreProcessing']
            if 'signBitNormalization' not in p['function']]
    sc = Store_Client(mock.MagicMock(), ROOT, read_only=True)
    c = SharedCorrelator(options, sc, SPEC_WIN_LEN)
    c.pxcorr()
    specdir = os.path.join(ROOT, spec_sub)
    os.makedirs(specdir, exist_ok=True)
    db_opts = {
        'sampling_rate': c.sampling_rate, 'win_len': SPEC_WIN_LEN,
        'overlap': 0.5, 'n_avg': 1, 'combinations': 'single',
        'remove_response': options['co']['remove_response'],
        'preprocessing': f'shared_{pre}'}
    for (net, sta, loc, cha), chunks in c.spec_chunks.items():
        outf = spec_FMTSTR.format(
            dir=specdir, network=net, station=sta, location=loc,
            channel=cha)
        with SpectrogramDataBase(outf, options=db_opts, mode='a') as sdb:
            for S, freqs, times in chunks:
                sdb.add_spectrogram(S, freqs, times, net, sta, loc, cha)


def _coda(name: str, v: dict) -> DV:
    options = _load_params()
    if v.get('shared'):
        shared_preprocessing(v['shared'])
        options['co']['subdir'] = f"fair/corr_shared_{v['shared']}"
    dv = options['dv']
    dv['subdir'] = os.path.join(FAIR, name)
    dv['plot_vel_change'] = False
    dv['start_date'], dv['end_date'] = START, END
    dv['win_len'] = v['win_h'] * 3600
    dv['date_inc'] = 3600
    dv['freq_min'], dv['freq_max'] = v['freq']
    dv['tw_start'], dv['tw_len'] = v['tw']
    dv['sides'] = 'both'
    dv['return_sim_mat'] = False
    dv['preprocessing'] = [] if v['smooth_wsize'] is None else [
        {'function': 'smooth', 'args': {
            'wsize': v['smooth_wsize'], 'wtype': 'hanning', 'axis': 1}}]
    dv['postprocessing'] = []
    m = Monitor(options)
    corr_file = os.path.join(
        ROOT, options['co']['subdir'], 'X9-X9.IR1-IR1.-.HHE-HHE.h5')
    if v['averaging'] == 'median':
        with mock.patch.object(
                pcp, 'corr_mat_resample', median_corr_mat_resample):
            m.compute_velocity_change(
                corr_file, 'subdivision', 'X9-X9', 'IR1-IR1', '-',
                'HHE-HHE')
    else:
        m.compute_velocity_change(
            corr_file, 'subdivision', 'X9-X9', 'IR1-IR1', '-', 'HHE-HHE')
    return read_dv(glob(os.path.join(dv['subdir'], 'DV-*.npz'))[0])


def _spec(name: str, v: dict) -> DV:
    if v.get('shared'):
        shared_preprocessing(v['shared'])
        subdir = f"fair/spectrograms_shared_{v['shared']}"
    else:
        subdir = f"spectrograms_{v['spec_win_len']:g}s"
    options = {
        'proj_dir': ROOT, 'log_subdir': 'log', 'log_level': 'WARNING',
        'fig_subdir': 'figures',
        'net': {'network': 'X9', 'station': 'IR1', 'component': 'E'},
        'spec': {
            'subdir': subdir,
            'dv_subdir': os.path.join(FAIR, name),
            'plot_vel_change': False,
            'sampling_rate': 25 if v.get('shared') else 20,
            'win_len': v['spec_win_len'], 'overlap': 0.5, 'n_avg': 1,
            'averaging': v['averaging'], 'combinations': 'single',
            'remove_response': False,
            'split': {'method': 'gaussian', 'args': {'smooth': v['smooth']}},
            'freq_min': v['freq'][0], 'freq_max': v['freq'][1],
            'stretch_range': 0.03, 'stretch_steps': 1001,
            'dt_ref': {'win_inc': 0, 'method': 'mean', 'percentile': 50},
            'read_start': '2016-01-25', 'read_end': '2016-02-05'},
        'dv': {'start_date': START, 'end_date': END,
               'win_len': v['win_h'] * 3600, 'date_inc': 3600}}
    sc = Store_Client(mock.MagicMock(), ROOT, read_only=True)
    s = Spectroscope(options, store_client=sc)
    if not glob(os.path.join(ROOT, subdir, '*.h5')):
        s.compute_spectra()
    return s.compute_velocity_change('X9', 'IR1', '-', 'HHE')


def compute(name: str, force: bool = False) -> DV:
    """
    Computes (or loads, if it exists and ``force`` is False) the dv/v of
    the variant ``name`` (a key of :data:`VARIANTS`).
    """
    files = glob(os.path.join(FAIR, name, 'DV-*.npz'))
    if files and not force:
        return read_dv(files[0])
    v = VARIANTS[name]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if v['method'] == 'coda':
            return _coda(name, v)
        return _spec(name, v)


def summarise(dv: DV) -> dict:
    """
    Summary statistics of a dv/v time series around the earthquake. dv/v
    in %.

    * ``corr``: median correlation coefficient
    * ``pre_std``: standard deviation of dv/v in windows ending within the
      3 days before the earthquake
    * ``step``: mean dv/v of the windows starting within 24 h after the
      earthquake minus the mean of the 3 days before
    * ``eq``: dv/v in the windows that contain the earthquake
    """
    t = np.array([x.timestamp for x in dv.stats.corr_start])
    te = np.array([x.timestamp for x in dv.stats.corr_end])
    v = -dv.value * 100
    eq = EQ_TIME.timestamp
    pre = (te <= eq) & (t >= eq - 3 * 86400)
    post = (t >= eq) & (t < eq + 86400)
    eqw = (t <= eq) & (te > eq)
    return dict(
        corr=np.nanmedian(dv.corr), pre_std=np.nanstd(v[pre]),
        step=np.nanmean(v[post]) - np.nanmean(v[pre]),
        eq=v[eqw])


def table(names=None) -> str:
    """Markdown table of :func:`summarise` for the given variants."""
    names = names or list(VARIANTS)
    lines = [
        '| variant | median corr | pre-quake std [%] | step [%] | '
        'step / std | windows with the earthquake [%] |',
        '|---|---|---|---|---|---|']
    for name in names:
        s = summarise(compute(name))
        eq = ', '.join(f'{x:+.2f}' for x in s['eq'])
        lines.append(
            f"| {name} | {s['corr']:.2f} | {s['pre_std']:.3f} | "
            f"{s['step']:+.3f} | {abs(s['step']) / s['pre_std']:.1f} | "
            f"{eq} |")
    return '\n'.join(lines)


if __name__ == '__main__':
    for name in VARIANTS:
        compute(name)
    print(table())
