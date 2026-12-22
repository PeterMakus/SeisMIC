'''
:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Thursday, 18th December 2026
'''

import hashlib
import os
import platform
import tempfile
import unittest

import numpy as np
from obspy import UTCDateTime
from obspy.signal.filter import bandpass
from copy import deepcopy

from seismic.correlate.stream import CorrTrace, CorrStream
from seismic.db.corr_hdf5 import CorrelationDataBase, h5_FMTSTR
from seismic.monitor.monitor import make_time_list


"""
Bit-identity ("golden") test for the dv/v pipeline.

This test replicates the exact processing steps of
:meth:`seismic.monitor.monitor.Monitor.compute_velocity_change` on a small
deterministic synthetic data set and compares every intermediate matrix and
all dv/v outputs against reference values stored in
``tests/golden/monitor_dv_golden.npz``. The comparison uses
:func:`numpy.testing.assert_array_equal`, i.e., **exact bitwise equality**
(NaN == NaN, but -0. != 0. and no rounding tolerance). Large intermediate
matrices are compared through their sha256 digests (which is exactly
equivalent, but keeps the golden file small).

Because floating point reductions depend on the platform, the BLAS
implementation and the numpy/scipy versions, there is one golden file per
platform fingerprint (see :func:`platform_fingerprint`). The test is skipped
on platforms without a golden file. Generate one with **unmodified** code
(e.g. on the base branch) with::

    PYTHONPATH=src python tests/generate_monitor_golden.py

run from the repository root and commit the new file. If a change
deliberately alters the numerical output, regenerate (or delete) the golden
files of all platforms.

Since the lag-windowed read of ``compute_velocity_change`` (which reads
only the lags that dv/v needs), the full-length pipeline replicated here is
reachable through the internal ``_read_full_lags=True`` argument, and this
test runs exactly that full-range path. The default (lag-windowed) path has
its own golden file per platform (``monitor_dv_golden_win_<fingerprint>``,
``test_golden_windowed``); its values differ from the full-range pipeline
after the IIR filter at the float64 rounding level.
"""

FS = 25.
LAG = np.arange(-1500, 1501) / FS   # +-60 s -> 3001 samples
START = UTCDateTime(2020, 1, 1)
NDAYS = 20
PER_DAY = 24                        # hourly correlations
NET = 'XX-XX'
STA = 'STA1-STA1'
LOC = '00-00'
CHA = 'HHZ-HHZ'
TAG = 'subdivision'

# days that consist entirely of gaps (all-NaN traces)
NAN_DAYS = (3, 9)
# hours with only the first half of the trace being NaN
HALFNAN_HOURS = (200, 201)
# hour with a different sampling rate (must be skipped by create_corr_bulk)
ODD_SR_HOUR = 11

SEED = 1234


def _openblas_core() -> str:
    """
    Name of the CPU kernel set that numpy's bundled OpenBLAS selected at
    runtime (e.g. ``'Haswell'``, ``'SkylakeX'``, ``'Zen'``), or an empty
    string if numpy does not ship OpenBLAS (e.g. Accelerate on macOS).

    OpenBLAS picks its kernels by CPU, and different kernels round
    differently, so the same wheel gives different bits on different CPUs
    (e.g. on different GitHub runners).
    """
    import ctypes
    import glob
    npdir = os.path.dirname(np.__file__)
    libs = glob.glob(os.path.join(npdir + '.libs', '*openblas*')) \
        + glob.glob(os.path.join(npdir, '.dylibs', '*openblas*'))
    for lib in libs:
        try:
            handle = ctypes.CDLL(lib)
        except OSError:
            continue
        for name in ('scipy_openblas_get_corename64_',
                     'scipy_openblas_get_corename',
                     'openblas_get_corename64_', 'openblas_get_corename'):
            func = getattr(handle, name, None)
            if func is None:
                continue
            func.restype = ctypes.c_char_p
            core = func()
            if core:
                return core.decode().strip()
    return ''


def platform_fingerprint() -> str:
    """
    Identifies the numerical platform the goldens are valid for. Floating
    point results depend on the OS/architecture, on the BLAS/LAPACK
    shipped with numpy and scipy, and on the CPU kernels OpenBLAS selects
    at runtime, so the goldens are stored per fingerprint.
    """
    import scipy
    fp = '%s-%s-numpy%s-scipy%s' % (
        platform.system(), platform.machine(), np.__version__,
        scipy.__version__)
    core = _openblas_core()
    return fp + ('-' + core if core else '')


GOLDEN_FILE = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), 'golden',
    'monitor_dv_golden_%s.npz' % platform_fingerprint())

# Golden file of the default (lag-windowed) path of
# compute_velocity_change. Its values differ from the full-range pipeline
# after the IIR filter at the float64 rounding level, so it has its own
# file per platform.
GOLDEN_WIN_FILE = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), 'golden',
    'monitor_dv_golden_win_%s.npz' % platform_fingerprint())


def _reference() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    return bandpass(
        rng.standard_normal(LAG.size), 0.5, 10, FS, zerophase=True) \
        * np.exp(-abs(LAG) / 20)


def write_corr_db(
        corrdir: str, co: dict, gaps: bool = False,
        channel: str = CHA) -> str:
    """
    Write a synthetic hourly correlation database.

    :param gaps: If True, the database contains all-NaN days, partially
        NaN traces and one trace with a different sampling rate (which
        :func:`~seismic.correlate.stream.CorrStream.create_corr_bulk` has to
        skip). If False, the data base is clean, i.e., the skip mask in
        ``create_corr_bulk`` is empty and the matrices contain no NaNs.
    """
    ref = _reference()
    rng = np.random.default_rng(SEED + 1)
    st = CorrStream()
    inc = 86400 / PER_DAY
    dvv = np.linspace(0, 0.004, NDAYS * PER_DAY)
    for k in range(NDAYS):
        for h in range(PER_DAY):
            idx = k * PER_DAY + h
            data = np.interp(LAG * (1 + dvv[idx]), LAG, ref)
            data = data + 0.02 * rng.standard_normal(LAG.size)
            hdr = dict(
                network=NET, station=STA, location=LOC, channel=channel,
                sampling_rate=FS, start_lag=LAG[0],
                corr_start=START + k * 86400 + h * inc,
                corr_end=START + k * 86400 + h * inc + inc,
                dist=0., stel=0., evel=0.)
            if gaps:
                if k in NAN_DAYS:
                    data.fill(np.nan)
                elif idx in HALFNAN_HOURS:
                    data[:LAG.size // 2] = np.nan
                elif idx == ODD_SR_HOUR:
                    hdr['sampling_rate'] = 2 * FS
            st.append(CorrTrace(data.astype(np.float32), _header=hdr))
    os.makedirs(corrdir, exist_ok=True)
    f = h5_FMTSTR.format(
        dir=corrdir, network=NET, station=STA, location=LOC, channel=channel)
    with CorrelationDataBase(f, corr_options=co) as cdb:
        cdb.add_correlation(st)
    return f


def _digest(a: np.ndarray) -> np.ndarray:
    """sha256 of the array's raw memory (bitwise, NaN payloads included)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(a).tobytes())
    return np.frombuffer(h.digest(), dtype=np.uint8).copy()


def run_pipeline(
    corrdir: str, co: dict, start: str, end: str, win_len: int,
        date_inc: int, dt_ref: dict, stretch_steps: int = 101,
        stretch_range: float = 0.02, return_sim_mat: bool = True) -> dict:
    """
    Runs the exact steps of
    :meth:`seismic.monitor.monitor.Monitor.compute_velocity_change`
    (see there) and returns digests of all intermediate correlation
    matrices plus the dv outputs.
    """
    from seismic.monitor import post_corr_process as pcp

    out = {}

    with CorrelationDataBase(
            h5_FMTSTR.format(
                dir=corrdir, network=NET, station=STA, location=LOC,
                channel=CHA), mode='r') as cdb:
        cst = cdb.get_data(NET, STA, LOC, CHA, TAG)
        lts = cdb.get_corr_options()['corr_args']['lengthToSave']

    tw_start = 5
    tw_len = 30
    freqs = (0.5, 10)
    # compute_tt is False
    assert lts >= tw_start + tw_len

    cb = cst.create_corr_bulk(
        network=NET, station=STA, channel=CHA, location=LOC, inplace=True)
    del cst
    out['corr_bulk'] = _digest(cb.data)

    cb.normalize(normtype='absmax')
    out['normalized'] = _digest(cb.data)

    starttimes, endtimes = make_time_list(start, end, date_inc, win_len)
    cb.resample(starttimes, endtimes)
    out['resampled'] = _digest(cb.data)

    cb.filter(freqs)
    out['filtered'] = _digest(cb.data)

    # preprocessing on the bulk (as in the example params)
    cb = cb.smooth(wsize=2, wtype='hanning', axis=1)
    out['smoothed'] = _digest(cb.data)

    # Retain a copy of the stats
    stats_copy = deepcopy(cb.stats)
    trim0 = -(tw_start + tw_len)
    trim1 = tw_start + tw_len
    cbt = cb.copy().trim(trim0, trim1)
    out['trimmed'] = _digest(cbt.data)

    assert cbt.data.shape[1] > 20

    tr = cb.extract_multi_trace(**dt_ref)
    out['reftr'] = tr

    # Compute time window
    tw = [np.arange(
        tw_start * cbt.stats['sampling_rate'],
        trim1 * cbt.stats['sampling_rate'], 1)]

    dv = cbt.stretch(
        ref_trc=tr, return_sim_mat=False,
        stretch_steps=stretch_steps,
        stretch_range=stretch_range,
        tw=tw, sides='both',
        ref_tr_trim=(trim0, trim1), ref_tr_stats=stats_copy)
    out['value'] = dv.value
    out['corr'] = dv.corr

    ccb = cb.correct_stretch(dv)
    out['corrected'] = _digest(ccb.data)

    # extract the final reference trace
    tr = ccb.extract_multi_trace(**dt_ref)
    out['reftr2'] = tr

    ccb.trim(trim0, trim1)
    out['ccb_trimmed'] = _digest(ccb.data)

    # obtain an improved time shift measurement
    dv = cbt.stretch(
        ref_trc=tr, return_sim_mat=return_sim_mat,
        stretch_steps=stretch_steps,
        stretch_range=stretch_range,
        tw=tw, sides='both',
        ref_tr_trim=(trim0, trim1), ref_tr_stats=stats_copy)
    out['value2'] = dv.value
    out['corr2'] = dv.corr
    out['sim_mat'] = dv.sim_mat

    # make sure the corr_mat_stretch entry point is bit-identical too
    dvs = pcp.corr_mat_stretch(
        cb.data, cb.stats, tr, tw, stretch_range, stretch_steps, 'both',
        return_sim_mat, (trim0, trim1), stats_copy)
    out['value3'] = dvs['value']
    out['corr3'] = dvs['corr']

    return out


def build_golden(tmp: str, gaps: bool, prefix: str) -> dict:
    """
    Run all four pipeline variants (daily/hourly resampling x single/multiple
    reference traces) and return the arrays to be stored in the golden file.
    All keys are prefixed with ``prefix`` (the data base kind).
    """
    from seismic.monitor.monitor import Monitor
    corrdir = os.path.join(tmp, 'corr')
    f = write_corr_db(corrdir, _co(), gaps=gaps)
    out = {}
    for label, win_len, date_inc, dt_ref in [
            ('daily_single', 86400, 86400, {'win_inc': 0}),
            ('daily_multi', 86400, 86400,
             {'win_inc': 5, 'method': 'mean', 'percentile': 50}),
            ('hourly_single', 3600, 3600, {'win_inc': 0}),
            ('hourly_multi', 3600, 3600,
             {'win_inc': 5, 'method': 'mean', 'percentile': 50})]:
        start = str(START)
        end = str(START + NDAYS * 86400)
        res = run_pipeline(
            corrdir, _co(), start, end, win_len, date_inc, dt_ref)
        for key, val in res.items():
            if key.startswith('reftr'):
                out['%s_%s_%s' % (prefix, label, key)] = np.asarray(val)
            elif key.startswith(('value', 'corr', 'sim_mat')):
                out['%s_%s_%s' % (prefix, label, key)] = _digest(
                    np.asarray(val))
                if key in ('value', 'value2', 'corr', 'corr2'):
                    out['%s_%s_%s_full' % (prefix, label, key)] = \
                        np.asarray(val)
            else:
                out['%s_%s_%s' % (prefix, label, key)] = _digest(val)

    # once through the real Monitor.compute_velocity_change (writes DV files)
    # _read_full_lags=True: this test replicates and checks the FULL-RANGE
    # pipeline; the default (lag-windowed) path has its own golden file
    # (test_golden_windowed)
    end = str(START + NDAYS * 86400)
    opt = _opt(tmp, start=str(START), end=end)
    opt['dv'].update(
        start_date=str(START), end_date=end, win_len=86400, date_inc=86400)
    m = Monitor(opt)
    m.compute_velocity_change(
        f, TAG, NET, STA, LOC, CHA, _read_full_lags=True)
    from seismic.monitor.dv import read_dv
    outf = os.path.join(
        opt['proj_dir'], opt['dv']['subdir'],
        'DV-%s.%s.%s.%s.npz' % (NET, STA, LOC, CHA))
    dv = read_dv(outf)
    out['%s_monitor_value' % prefix] = dv.value
    out['%s_monitor_corr' % prefix] = dv.corr
    out['%s_monitor_sim_mat' % prefix] = _digest(dv.sim_mat)
    return out


def build_golden_windowed(tmp: str, gaps: bool, prefix: str) -> dict:
    """
    Run the default (lag-windowed) path of
    :meth:`seismic.monitor.monitor.Monitor.compute_velocity_change` and
    return the dv/v outputs for the golden file of the windowed path.
    """
    corrdir = os.path.join(tmp, 'corr')
    f = write_corr_db(corrdir, _co(), gaps=gaps)
    end = str(START + NDAYS * 86400)
    opt = _opt(tmp, start=str(START), end=end)
    opt['dv'].update(
        start_date=str(START), end_date=end, win_len=86400, date_inc=86400)
    from seismic.monitor.monitor import Monitor
    m = Monitor(opt)
    m.compute_velocity_change(f, TAG, NET, STA, LOC, CHA)
    from seismic.monitor.dv import read_dv
    outf = os.path.join(
        opt['proj_dir'], opt['dv']['subdir'],
        'DV-%s.%s.%s.%s.npz' % (NET, STA, LOC, CHA))
    dv = read_dv(outf)
    return {
        '%s_value' % prefix: dv.value,
        '%s_corr' % prefix: dv.corr,
        '%s_sim_mat' % prefix: _digest(dv.sim_mat),
    }


def _co() -> dict:
    import yaml
    paramfile = os.path.join(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
        'params_example.yaml')
    with open(paramfile, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    co = config['co']
    co['corr_args']['lengthToSave'] = 100
    return co


def _opt(proj_dir: str, start: str, end: str) -> dict:
    import yaml
    paramfile = os.path.join(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
        'params_example.yaml')
    with open(paramfile, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    opt = config
    opt['proj_dir'] = proj_dir
    opt['net'] = {'network': 'XX', 'station': 'STA1', 'component': '?'}
    opt['co']['corr_args']['lengthToSave'] = 100
    opt['dv'].update(
        start_date=start, end_date=end, freq_min=0.5, freq_max=10,
        tw_start=5, tw_len=30, plot_vel_change=False, compute_tt=False,
        stretch_range=0.02, stretch_steps=101, preprocessing=[],
        postprocessing=[], return_sim_mat=True,
        dt_ref={'win_inc': 5, 'method': 'mean', 'percentile': 50})
    return opt


class TestMonitorGolden(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(GOLDEN_FILE):
            raise unittest.SkipTest(
                'No golden file for this platform (%s). Generate one from '
                'unmodified code with tests/generate_monitor_golden.py.'
                % platform_fingerprint())
        cls.tmp = tempfile.TemporaryDirectory()
        cls.golden = dict(np.load(GOLDEN_FILE))
        cls.results = {}
        cls.subdirs = {}
        for gaps, label in [(False, 'clean'), (True, 'nan')]:
            subdir = os.path.join(cls.tmp.name, label)
            cls.subdirs[label] = subdir
            cls.results.update(build_golden(subdir, gaps=gaps, prefix=label))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_golden(self):
        self.assertEqual(
            sorted(self.golden.keys()), sorted(self.results.keys()))
        for key in sorted(self.golden.keys()):
            np.testing.assert_array_equal(
                self.golden[key], self.results[key],
                err_msg='Golden mismatch for key "%s". Regenerate the golden'
                        ' file only if the change was intentional (see module'
                        ' docstring).' % key)

    def test_golden_chunked_normalization(self):
        """
        The in-place normalization of the similarity matrix is evaluated
        in row chunks of :const:`seismic.monitor.stretch_mod.
        _NORM_CHUNK_ELEMS` elements (see
        :func:`seismic.monitor.stretch_mod.velocity_change_estimate`).
        The matrices in this test are too small to exceed one chunk, so
        this test forces tiny chunks and checks that the result is still
        bitwise identical to the golden values.
        """
        from seismic.monitor import stretch_mod
        old = stretch_mod._NORM_CHUNK_ELEMS
        stretch_mod._NORM_CHUNK_ELEMS = 512
        try:
            res = run_pipeline(
                os.path.join(self.subdirs['clean'], 'corr'), _co(),
                str(START), str(START + NDAYS * 86400), 86400, 86400,
                {'win_inc': 0})
        finally:
            stretch_mod._NORM_CHUNK_ELEMS = old
        for key, val in res.items():
            gkey = 'clean_daily_single_%s' % key
            if key.startswith('reftr'):
                np.testing.assert_array_equal(
                    self.golden[gkey], np.asarray(val),
                    err_msg='Chunked normalization differs for %s' % key)
            else:
                np.testing.assert_array_equal(
                    self.golden[gkey], _digest(np.asarray(val)),
                    err_msg='Chunked normalization differs for %s' % key)


class TestMonitorGoldenWindowed(unittest.TestCase):
    """
    Golden test of the default (lag-windowed) path of
    :meth:`seismic.monitor.monitor.Monitor.compute_velocity_change`.

    The lag-windowed read reproduces the normalised data before the filter
    bitwise (see tests/test_monitor_lag_window.py), but the IIR filter and
    the length-dependent taper of the stretch correction make every sample
    depend on the trace length, so the dv/v differs from the full-range
    pipeline at the float64 rounding level. The golden values of this test
    are therefore stored in a separate file per platform
    (``monitor_dv_golden_win_<fingerprint>.npz``) and must be generated from
    this branch.
    """
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(GOLDEN_WIN_FILE):
            raise unittest.SkipTest(
                'No windowed golden file for this platform (%s). Generate '
                'one with tests/generate_monitor_golden.py.'
                % platform_fingerprint())
        cls.tmp = tempfile.TemporaryDirectory()
        cls.golden = dict(np.load(GOLDEN_WIN_FILE))
        cls.results = {}
        for gaps, label in [(False, 'clean'), (True, 'nan')]:
            cls.results.update(build_golden_windowed(
                os.path.join(cls.tmp.name, label), gaps=gaps, prefix=label))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_golden_windowed(self):
        self.assertEqual(
            sorted(self.golden.keys()), sorted(self.results.keys()))
        for key in sorted(self.golden.keys()):
            np.testing.assert_array_equal(
                self.golden[key], self.results[key],
                err_msg='Windowed golden mismatch for key "%s".' % key)


if __name__ == "__main__":
    unittest.main()
