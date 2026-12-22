'''
:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Monday, 22nd December 2026
'''

import os
import sys
import tempfile
import unittest
import warnings
from copy import deepcopy

import numpy as np
import yaml

from seismic.correlate.stats import CorrStats
from seismic.correlate.stream import CorrTrace, CorrStream
from seismic.db.corr_hdf5 import (
    CorrelationDataBase, h5_FMTSTR, _LAG_INDEX_EPS)
from seismic.monitor import post_corr_process as pcp
from seismic.monitor.dv import read_dv
from seismic.monitor.monitor import (
    Monitor, _required_lag_halfwindow, FILTER_EDGE_PERIODS,
    STRETCH_TAPER_FRAC)

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from test_monitor_golden import (  # noqa: E402
    _co, _reference, CHA, FS, LAG, LOC, NET, NDAYS, START, STA, TAG,
    write_corr_db)

paramfile = os.path.join(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
    'params_example.yaml')

FS_TEST = 25.


def _opt(proj_dir: str, **dvup) -> dict:
    with open(paramfile) as f:
        opt = yaml.load(f, Loader=yaml.FullLoader)
    opt['proj_dir'] = proj_dir
    opt['net'] = {'network': 'XX', 'station': 'STA1', 'component': '?'}
    opt['co']['corr_args']['lengthToSave'] = 100
    opt['dv'].update(
        start_date=str(START), end_date=str(START + NDAYS*86400),
        freq_min=0.5, freq_max=10, tw_start=5, tw_len=30,
        plot_vel_change=False, compute_tt=False, stretch_range=0.02,
        stretch_steps=101, preprocessing=[], postprocessing=[],
        return_sim_mat=True,
        dt_ref={'win_inc': 5, 'method': 'mean', 'percentile': 50})
    opt['dv'].update(dvup)
    return opt


def _run_ab(opt: dict, corr_file: str):
    """
    Run :meth:`Monitor.compute_velocity_change` twice - once with the
    internal full-lag read (``_read_full_lags=True``, i.e., the behaviour of
    SeisMIC < 1.1) and once with the default lag-windowed read - and return
    the two DV objects.
    """
    outf = os.path.join(
        opt['proj_dir'], opt['dv']['subdir'],
        'DV-%s.%s.%s.%s.npz' % (NET, STA, LOC, CHA))
    m = Monitor(opt)
    m.compute_velocity_change(
        corr_file, TAG, NET, STA, LOC, CHA, _read_full_lags=True)
    dv_old = read_dv(outf)
    os.remove(outf)
    m = Monitor(opt)
    m.compute_velocity_change(corr_file, TAG, NET, STA, LOC, CHA)
    return dv_old, read_dv(outf)


def _assert_close_dv(testcase, dv_old, dv_new, corr_tol=1e-6, sim_tol=1e-5):
    """
    Assert that the windowed dv is close to the full-lag dv: dv.value
    identical or at most one stretch step off, dv.corr and sim_mat within
    the given tolerances.

    The tolerances are generous compared to the actually measured
    deviations (value: bitwise identical, corr: ~3e-8, sim_mat: ~5e-8 on
    macOS arm64 - see the test docstrings), because the exact rounding
    depends on the BLAS.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        step = np.nanmax(np.abs(np.diff(dv_old.second_axis)))
        steps_off = np.round(np.abs(dv_old.value - dv_new.value)/step)
        # dv.value identical or at most one stretch step off
        testcase.assertTrue(np.nanmax(steps_off) <= 1,
                            'dv.value diverged by more than one stretch step')
        testcase.assertLessEqual(
            np.nanmax(np.abs(dv_old.corr - dv_new.corr)), corr_tol)
        testcase.assertLessEqual(
            np.nanmax(np.abs(dv_old.sim_mat - dv_new.sim_mat)), sim_tol)


def _write_custom_db(corrdir: str, traces: list) -> str:
    """
    Write a correlation data base from a list of (data, header-dict) tuples.
    """
    st = CorrStream()
    for data, hdr in traces:
        st.append(CorrTrace(data, _header=hdr))
    os.makedirs(corrdir, exist_ok=True)
    f = h5_FMTSTR.format(
        dir=corrdir, network=NET, station=STA, location=LOC, channel=CHA)
    with CorrelationDataBase(f, corr_options=_co()) as cdb:
        cdb.add_correlation(st)
    return f


class TestLagHalfwindow(unittest.TestCase):
    def test_stretch_bound(self):
        # the bound from the stretching of the reference traces
        tw_start, tw_len, sr = 5., 30., 0.02
        L = _required_lag_halfwindow(tw_start, tw_len, sr, 1e9, FS_TEST)
        bound = (tw_start + tw_len) * np.exp(sr)
        self.assertGreaterEqual(L, bound)
        # with an absurdly high freq_min, the taper bound dominates
        self.assertAlmostEqual(
            L, bound/(1. - STRETCH_TAPER_FRAC/2.), places=6)

    def test_filter_margin(self):
        tw_start, tw_len, sr, fmin = 5., 30., 0.02, 0.5
        L = _required_lag_halfwindow(tw_start, tw_len, sr, fmin, FS_TEST)
        bound = (tw_start + tw_len) * np.exp(sr)
        # the filter margin dominates for the parameters used here
        self.assertAlmostEqual(L - bound, FILTER_EDGE_PERIODS/fmin, places=9)

    def test_smooth_margin(self):
        L0 = _required_lag_halfwindow(5., 30., 0.02, 1e9, FS_TEST)
        L1 = _required_lag_halfwindow(
            5., 30., 0.02, 1e9, FS_TEST,
            [{'function': 'smooth', 'args': {'wsize': 10, 'axis': 0}}])
        # wsize/2 samples on each edge
        self.assertAlmostEqual(L1 - L0, 10/(2*FS_TEST), places=9)

    def test_taper_margin(self):
        L0 = _required_lag_halfwindow(5., 30., 0.02, 1e9, FS_TEST)
        L1 = _required_lag_halfwindow(
            5., 30., 0.02, 1e9, FS_TEST,
            [{'function': 'taper', 'args': {'width': 3.}}])
        self.assertAlmostEqual(L1 - L0, 3., places=9)

    def test_filter_preprocessing_margin(self):
        L0 = _required_lag_halfwindow(5., 30., 0.02, 0.5, FS_TEST)
        L1 = _required_lag_halfwindow(
            5., 30., 0.02, 0.5, FS_TEST,
            [{'function': 'filter', 'args': {'freqs': [2., 8.]}}])
        self.assertAlmostEqual(L1 - L0, FILTER_EDGE_PERIODS/2., places=9)

    def test_safe_preprocessing(self):
        L0 = _required_lag_halfwindow(5., 30., 0.02, 0.5, FS_TEST)
        for func in [
                {'function': 'smooth', 'args': {'wsize': 10, 'axis': 1}},
                {'function': 'taper_center', 'args': {'width': 1.}},
                {'function': 'clip', 'args': {'thres': 3., 'axis': 0}},
                {'function': 'resample', 'args': {}},
                {'function': 'copy', 'args': {}}]:
            self.assertEqual(
                _required_lag_halfwindow(
                    5., 30., 0.02, 0.5, FS_TEST, [func]),
                L0, msg='unexpected margin for %s' % func['function'])

    def test_fallback(self):
        # functions acting along the lag axis in an uncompensatable way
        # (or unknown functions) must trigger the full-lag fallback
        for func in [
                {'function': 'envelope', 'args': {}},
                {'function': 'correct_decay', 'args': {}},
                {'function': 'normalize', 'args': {'normtype': 'absmax'}},
                {'function': 'mirror', 'args': {}},
                {'function': 'clip', 'args': {'thres': 3.}},
                {'function': 'clip', 'args': {'thres': 3., 'axis': 1}},
                {'function': 'clip', 'args': {'thres': 3., 'axis': None}},
                {'function': 'resample_time_axis', 'args': {'freq': 10.}},
                {'function': 'trim', 'args': {'starttime': 0, 'endtime': 1}},
                {'function': 'my_own_function', 'args': {}}]:
            self.assertIsNone(
                _required_lag_halfwindow(
                    5., 30., 0.02, 0.5, FS_TEST, [func]),
                msg='expected fallback for %s' % func['function'])
        # malformed preprocessing entries also fall back
        self.assertIsNone(_required_lag_halfwindow(
            5., 30., 0.02, 0.5, FS_TEST, ['envelope']))


class TestFilterEdgeTransient(unittest.TestCase):
    def test_transient_decay(self):
        """
        Justifies ``FILTER_EDGE_PERIODS``: the deviation between the filter
        response of a truncated and a full-length trace inside the used lag
        range decays rapidly with the guard margin. Measured on synthetic
        noise (fs=25 Hz, band 0.5-10 Hz, used lag range +-80 s):

        =======  ============  ===========
        guard/p  max dev       rel. dev
        =======  ============  ===========
        0.5      1.690e-04     1.758e-04
        1.0      8.548e-05     8.892e-05
        2.0      2.425e-06     2.522e-06
        4.0      6.589e-09     6.854e-09
        6.0      3.946e-12     4.105e-12
        8.0      6.745e-15     7.016e-15
        16.0     2.854e-16     2.968e-16
        =======  ============  ===========

        With the default of 8 periods of ``freq_min``, the truncation error
        is at the machine precision level of float64, i.e., far below the
        float32 precision of the stored correlations.
        """
        fmin, fmax, used = 0.5, 10., 80.
        lag = np.arange(-7500, 7501)/FS_TEST   # +-300 s
        from obspy.signal.filter import bandpass
        rng = np.random.default_rng(7)
        sig = bandpass(
            rng.standard_normal(lag.size), fmin, fmax, FS_TEST,
            zerophase=True) * np.exp(-np.abs(lag)/60.)
        sig = sig/np.max(np.abs(sig))
        sig[0] = 0.  # avoid absurd edge values
        stats = CorrStats(dict(
            sampling_rate=FS_TEST, start_lag=lag[0], npts=lag.size))
        full = pcp.corr_mat_filter(
            sig[np.newaxis, :].copy(), stats, (fmin, fmax))[0]
        c0 = int(round(used*FS_TEST))
        interior = slice(c0, -c0)
        dev = {}
        for p in [2., FILTER_EDGE_PERIODS, 2*FILTER_EDGE_PERIODS]:
            g = int(round(p/fmin*FS_TEST))
            sub = sig[c0-g:-(c0-g)]
            st2 = CorrStats(dict(
                sampling_rate=FS_TEST, start_lag=lag[c0-g], npts=sub.size))
            filt = pcp.corr_mat_filter(
                sub[np.newaxis, :].copy(), st2, (fmin, fmax))[0, g:-g]
            dev[p] = np.max(np.abs(filt - full[interior]))
        # the transient decays with the margin ...
        self.assertGreater(dev[2.], 100*dev[FILTER_EDGE_PERIODS])
        # ... and is negligible at the default margin (float32 eps is
        # 1.2e-7)
        self.assertLess(dev[FILTER_EDGE_PERIODS], 1e-12)


class TestLagWindowRead(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _read_full_and_windowed(self, traces, half_len):
        corrdir = os.path.join(self.tmp.name, 'corr')
        f = _write_custom_db(corrdir, traces)
        with CorrelationDataBase(f, mode='r') as cdb:
            st_full = cdb.get_data(NET, STA, LOC, CHA, TAG)
            st_win = cdb._get_data_lag_window(
                NET, STA, LOC, CHA, TAG, half_len=half_len)
            hdr0 = cdb._get_first_header(NET, STA, LOC, CHA, TAG)
        return st_full, st_win, hdr0

    def test_odd_npts(self):
        # symmetric traces with an odd number of samples (zero lag on a
        # sample)
        fs, sl, n = 20., -10., 401   # lags -10 s .. +10 s
        rng = np.random.default_rng(1)
        data = rng.standard_normal((3, n)).astype(np.float32)
        traces = []
        for k in range(3):
            hdr = dict(
                network=NET, station=STA, location=LOC, channel=CHA,
                sampling_rate=fs, start_lag=sl,
                corr_start=START + k*3600, corr_end=START + k*3600 + 3600)
            traces.append((data[k], hdr))
        st_full, st_win, hdr0 = self._read_full_and_windowed(traces, 3.)
        self.assertEqual(hdr0.start_lag, sl)
        z = int(round(-sl*fs))
        m = int(np.ceil(3.*fs))
        i0, i1 = z-m, z+m+1
        self.assertEqual(st_win[0].stats.npts, i1-i0)
        # bitwise identical to the normalised full traces
        cb_full = st_full.create_corr_bulk(inplace=False)
        cb_full.normalize(normtype='absmax')
        cb_win = st_win.create_corr_bulk(inplace=False)
        np.testing.assert_array_equal(
            cb_full.data[:, i0:i1], cb_win.data)
        # start_lag points at the first read sample (plus the tiny safety
        # margin that must shift it downwards)
        sl_true = sl + i0/fs
        self.assertLessEqual(cb_win.stats.start_lag, sl_true)
        self.assertAlmostEqual(
            cb_win.stats.start_lag, sl_true,
            delta=_LAG_INDEX_EPS*(1+abs(sl_true))*2)
        # end_lag is recomputed from start_lag, npts and the sampling rate
        self.assertAlmostEqual(
            cb_win.stats.end_lag,
            cb_win.stats.start_lag + (cb_win.stats.npts-1)/fs, places=9)

    def test_even_npts(self):
        # even number of samples: the zero lag sits between two samples and
        # z = round() selects the closer one
        fs, sl, n = 20., -10., 400   # lags -10 s .. +9.95 s
        rng = np.random.default_rng(2)
        data = rng.standard_normal((2, n)).astype(np.float32)
        traces = []
        for k in range(2):
            hdr = dict(
                network=NET, station=STA, location=LOC, channel=CHA,
                sampling_rate=fs, start_lag=sl,
                corr_start=START + k*3600, corr_end=START + k*3600 + 3600)
            traces.append((data[k], hdr))
        st_full, st_win, _ = self._read_full_and_windowed(traces, 2.)
        z = int(round(-sl*fs))   # 200: sample at lag 0.0
        m = int(np.ceil(2.*fs))
        cb_full = st_full.create_corr_bulk(inplace=False)
        cb_full.normalize(normtype='absmax')
        cb_win = st_win.create_corr_bulk(inplace=False)
        np.testing.assert_array_equal(
            cb_full.data[:, z-m:z+m+1], cb_win.data)

    def test_asymmetric_start_lag(self):
        # zero lag not in the middle of the stored traces
        fs, sl, n = 20., -5., 301   # lags -5 s .. +10 s
        rng = np.random.default_rng(3)
        data = rng.standard_normal((2, n)).astype(np.float32)
        traces = []
        for k in range(2):
            hdr = dict(
                network=NET, station=STA, location=LOC, channel=CHA,
                sampling_rate=fs, start_lag=sl,
                corr_start=START + k*3600, corr_end=START + k*3600 + 3600)
            traces.append((data[k], hdr))
        st_full, st_win, _ = self._read_full_and_windowed(traces, 4.)
        z = int(round(-sl*fs))
        m = int(np.ceil(4.*fs))
        cb_full = st_full.create_corr_bulk(inplace=False)
        cb_full.normalize(normtype='absmax')
        cb_win = st_win.create_corr_bulk(inplace=False)
        np.testing.assert_array_equal(
            cb_full.data[:, z-m:z+m+1], cb_win.data)

    def test_clamping(self):
        # a half_len wider than the stored traces returns the full traces
        fs, sl, n = 20., -10., 401
        rng = np.random.default_rng(4)
        data = rng.standard_normal((2, n)).astype(np.float32)
        traces = []
        for k in range(2):
            hdr = dict(
                network=NET, station=STA, location=LOC, channel=CHA,
                sampling_rate=fs, start_lag=sl,
                corr_start=START + k*3600, corr_end=START + k*3600 + 3600)
            traces.append((data[k], hdr))
        st_full, st_win, _ = self._read_full_and_windowed(traces, 50.)
        cb_full = st_full.create_corr_bulk(inplace=False)
        cb_full.normalize(normtype='absmax')
        cb_win = st_win.create_corr_bulk(inplace=False)
        np.testing.assert_array_equal(cb_full.data, cb_win.data)

    def test_norm_bitwise_against_corr_mat_normalize(self):
        # the windowed normalisation is bitwise identical to
        # pcp.corr_mat_normalize on the full matrix
        fs, sl, n = 20., -10., 401
        rng = np.random.default_rng(5)
        data = rng.standard_normal((4, n)).astype(np.float32)
        data[3] = np.nan    # all-NaN trace
        traces = []
        for k in range(4):
            hdr = dict(
                network=NET, station=STA, location=LOC, channel=CHA,
                sampling_rate=fs, start_lag=sl,
                corr_start=START + k*3600, corr_end=START + k*3600 + 3600)
            traces.append((data[k], hdr))
        st_full, st_win, _ = self._read_full_and_windowed(traces, 4.)
        z = int(round(-sl*fs))
        m = int(np.ceil(4.*fs))
        full = np.stack([tr.data for tr in st_full])
        win = np.stack([tr.data for tr in st_win])
        stats = CorrStats(dict(
            sampling_rate=fs, start_lag=sl, npts=n))
        norm_full = pcp.corr_mat_normalize(full.copy(), stats, None, None,
                                           'absmax')
        np.testing.assert_array_equal(norm_full[:, z-m:z+m+1], win)
        # the all-NaN trace stays NaN
        self.assertTrue(np.all(np.isnan(win[3])))

    def test_first_header_missing(self):
        f = _write_custom_db(
            os.path.join(self.tmp.name, 'corr'),
            [(np.ones(401, dtype=np.float32),
              dict(network=NET, station=STA, location=LOC, channel=CHA,
                   sampling_rate=20., start_lag=-10.,
                   corr_start=START, corr_end=START + 86400))])
        with CorrelationDataBase(f, mode='r') as cdb:
            self.assertIsNone(
                cdb._get_first_header(NET, STA, LOC, 'XX-XX', TAG))
            self.assertEqual(
                cdb._get_data_lag_window(
                    NET, STA, LOC, 'XX-XX', TAG, half_len=1.).count(),
                0)

    def test_unsupported_normtype(self):
        f = _write_custom_db(
            os.path.join(self.tmp.name, 'corr'),
            [(np.ones(401, dtype=np.float32),
              dict(network=NET, station=STA, location=LOC, channel=CHA,
                   sampling_rate=20., start_lag=-10.,
                   corr_start=START, corr_end=START + 86400))])
        with CorrelationDataBase(f, mode='r') as cdb:
            with self.assertRaises(ValueError):
                cdb._get_data_lag_window(
                    NET, STA, LOC, CHA, TAG, half_len=1.,
                    normtype='energy')

    def test_zero_trace(self):
        # corr_mat_normalize sets a zero norm to 1
        traces = [(np.zeros(401, dtype=np.float32),
                   dict(network=NET, station=STA, location=LOC,
                        channel=CHA, sampling_rate=20., start_lag=-10.,
                        corr_start=START, corr_end=START + 86400))]
        st_full, st_win, _ = self._read_full_and_windowed(traces, 2.)
        self.assertEqual(st_win[0].stats.npts, 81)
        np.testing.assert_array_equal(st_win[0].data, np.zeros(81))


class TestPipelineComparison(unittest.TestCase):
    """
    Compares the dv/v of the default lag-windowed read against the
    full-lag read (``_read_full_lags=True``) for a matrix of parameter
    combinations.

    Measured max abs deviations on macOS arm64 / numpy 2.4.2 / scipy 1.17.1
    (golden-style data base, fs=25 Hz, band 0.5-10 Hz, tw 5-35 s, L=51.7 s
    of stored +-60 s):

    =====================  ==========  ==========  ==========
    configuration          dv.value    dv.corr     sim_mat
    =====================  ==========  ==========  ==========
    base                   identical   3.2e-09     6.9e-09
    sides left             identical   3.0e-08     5.0e-08
    sides right            identical   2.4e-08     3.9e-08
    compute_tt             identical   4.7e-09     1.5e-08
    single reference       identical   1.8e-09     9.8e-09
    hourly resampling      identical   4.0e-09     7.3e-09
    smooth axis=0          identical   3.2e-09     6.9e-09
    one-sided, single      identical   5.4e-09     4.0e-08
    =====================  ==========  ==========  ==========

    dv.value was bitwise identical in all configurations (the stretch
    estimate is robust against the float64 rounding differences); the
    correlation coefficients deviate at the 1e-8 level, which is far below
    the float32 precision of the stored correlations. Configurations that
    fall back to the full-lag read (sides='single' with two-sided data,
    L >= lengthToSave, lag-axis preprocessing) are bitwise identical.
    """
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        corrdir = os.path.join(cls.tmp.name, 'corr')
        cls.f = write_corr_db(corrdir, _co(), gaps=True)
        # a clean data base without gaps
        corrdir2 = os.path.join(cls.tmp.name, 'corr_clean')
        cls.f_clean = write_corr_db(corrdir2, _co(), gaps=False)
        # a genuinely one-sided data base (start_lag == 0) for sides='single'
        ref = _reference()
        rng = np.random.default_rng(124)
        st = CorrStream()
        lag1 = np.arange(0, LAG.size//2 + 1)/FS
        dvv = np.linspace(0, 0.004, NDAYS)
        for k in range(NDAYS):
            data = np.interp(lag1*(1+dvv[k]), lag1, ref[LAG.size//2:])
            data = data + 0.02*rng.standard_normal(lag1.size)
            hdr = dict(
                network=NET, station=STA, location=LOC, channel=CHA,
                sampling_rate=FS, start_lag=0.,
                corr_start=START + k*86400,
                corr_end=START + k*86400 + 86400,
                dist=0., stel=0., evel=0.)
            st.append(CorrTrace(data.astype(np.float32), _header=hdr))
        cls.f_onesided = _write_custom_db(
            os.path.join(cls.tmp.name, 'corr_1s'),
            [(tr.data, deepcopy(dict(tr.stats))) for tr in st])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _ab(self, label, corr_file=None, corr_tol=1e-6, sim_tol=1e-5,
            bitwise=False, **dvup):
        proj = os.path.join(self.tmp.name, 'p_' + label)
        opt = _opt(proj, **dvup)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dv_old, dv_new = _run_ab(
                opt, corr_file or self.f)
        if bitwise:
            np.testing.assert_array_equal(
                dv_old.value, dv_new.value)
            np.testing.assert_array_equal(dv_old.corr, dv_new.corr)
            np.testing.assert_array_equal(
                dv_old.sim_mat, dv_new.sim_mat)
        else:
            _assert_close_dv(self, dv_old, dv_new, corr_tol, sim_tol)

    def test_base(self):
        self._ab('base')

    def test_sides_left(self):
        self._ab('left', sides='left')

    def test_sides_right(self):
        self._ab('right', sides='right')

    def test_compute_tt(self):
        self._ab('tt', compute_tt=True, rayleigh_wave_velocity=1.,
                 tw_len=20)

    def test_single_reference(self):
        self._ab(
            'ref0', dt_ref={'win_inc': 0, 'method': 'mean',
                            'percentile': 50})

    def test_reference_similarity_percentile(self):
        # similarity_percentile and norm_mean normalise and correlate over
        # the whole (here: windowed) lag range of the reference matrix
        self._ab(
            'simpct', dt_ref={'win_inc': 5,
                              'method': 'similarity_percentile',
                              'percentile': 50})

    def test_reference_norm_mean(self):
        self._ab(
            'normmean', dt_ref={'win_inc': 0, 'method': 'norm_mean',
                                'percentile': 50})

    def test_hourly(self):
        self._ab('hourly', win_len=3600, date_inc=3600)

    def test_smooth_lag_axis(self):
        # smooth along the lag axis: needs a margin, must not fall back
        self._ab(
            'smooth0', preprocessing=[
                {'function': 'smooth', 'args': {
                    'wsize': 2, 'wtype': 'hanning', 'axis': 0}}])

    def test_nan_database(self):
        # write_corr_db(gaps=True) already contains all-NaN days,
        # half-NaN traces and a trace with a different sampling rate
        self._ab('nan', corr_tol=1e-5, sim_tol=1e-4)

    def test_single_two_sided_falls_back(self):
        # sides='single' with two-sided stored correlations anchors the
        # stretch at lag -lengthToSave: must fall back to the full read
        # and hence be bitwise identical
        self._ab('single2s', sides='single', bitwise=True)

    def test_single_one_sided(self):
        # genuinely one-sided stored correlations work with the windowed
        # read (the stretch is anchored at the zero lag in both paths)
        self._ab('single1s', corr_file=self.f_onesided, sides='single',
                 corr_tol=1e-6, sim_tol=1e-5)

    def test_larger_than_lengthtosave(self):
        # L >= lengthToSave: the full-lag path is taken and must be bitwise
        # identical (freq_min=0.1 s -> filter margin 80 s)
        self._ab('ge_lts', freq_min=0.1, bitwise=True)

    def test_preprocessing_fallback(self):
        # envelope acts on the whole lag axis: fallback to the full read,
        # bitwise identical
        self._ab('envelope', preprocessing=[
            {'function': 'envelope', 'args': {}}], bitwise=True)

    def test_tw_len_none(self):
        # tw_len=None uses the whole correlation function: full-lag read
        # (bitwise identical to _read_full_lags=True), and the final
        # stretch is measured on the uncorrected data, so the synthetic
        # velocity change (0 -> 0.4 %) is recovered.
        proj = os.path.join(self.tmp.name, 'p_twnone')
        opt = _opt(proj, tw_len=None, tw_start=2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dv_old, dv_new = _run_ab(opt, self.f_clean)
        np.testing.assert_array_equal(dv_old.value, dv_new.value)
        np.testing.assert_array_equal(dv_old.corr, dv_new.corr)
        self.assertGreater(
            np.nanmax(dv_new.value) - np.nanmin(dv_new.value), 0.002)

    def test_select_time_preprocessing(self):
        # CorrStream preprocessing also works on the windowed read
        self._ab('seltime', preprocessing=[
            {'function': 'select_time', 'args': {
                'start': (0, 0, 0), 'end': (12, 0, 0), 'exclude': False}}])

    def test_window_beyond_lengthtosave_raises(self):
        opt = _opt(os.path.join(self.tmp.name, 'p_raise'), tw_start=80,
                   tw_len=30)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with self.assertRaises(ValueError):
                Monitor(opt).compute_velocity_change(
                    self.f, TAG, NET, STA, LOC, CHA)

    def test_clean_database(self):
        self._ab('clean', corr_file=self.f_clean)


if __name__ == '__main__':
    unittest.main()
