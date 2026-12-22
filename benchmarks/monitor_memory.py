'''
:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Thursday, 18th December 2026

Reports the peak RSS per processing stage of the dv/v pipeline
(the exact steps of
:meth:`seismic.monitor.monitor.Monitor.compute_velocity_change`) for a
synthetic data set: 1 year of hourly correlations, 5001 samples per
correlation, 1001 stretch steps, once with daily and once with hourly
dv/v sampling. A second scenario compares the full-lag read against the
default lag-windowed read for a data set whose ``lengthToSave`` (300 s) is
much larger than the lag window that dv/v needs (tw_start 20 s,
tw_len 60 s).

Run from the repository root::

    PYTHONPATH=src python benchmarks/monitor_memory.py

Peak RSS is measured by a background thread sampling
:mod:`psutil` (macOS note: the values are resident set sizes in bytes).
'''

import argparse
import os
import subprocess
import sys
import tempfile
import threading
import time
from copy import deepcopy

import numpy as np
import yaml

sys.path.insert(
    0, os.path.join(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
        'tests'))

try:
    import psutil
except ImportError:
    psutil = None

from test_monitor_golden import (  # noqa: E402
    CHA, NET, LOC, PER_DAY, STA, START, TAG, write_corr_db)
from seismic.monitor.monitor import _required_lag_halfwindow  # noqa: E402

FS_BENCH = 25.
LAG_BENCH = np.arange(-2500, 2501) / FS_BENCH   # +-100 s -> 5001 samples
# +-300 s -> 15001 samples; used for the lag-window scenario below
LAG_BENCH_BIG = np.arange(-7500, 7501) / FS_BENCH
NDAYS = 366
STRETCH_STEPS = 1001
STRETCH_RANGE = 0.02
TW_START = 20.
TW_LEN = 60.


class PeakRSS:
    """Samples the RSS of the current process in a background thread."""

    def __init__(self):
        if psutil is None:
            self._max = None
            return
        self._proc = psutil.Process()
        self._max = self._proc.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self):
        while not self._stop.is_set():
            self._max = max(self._max, self._proc.memory_info().rss)
            time.sleep(0.01)

    def stage(self, label: str):
        """Context manager recording the peak RSS of a pipeline stage."""
        return _Stage(self, label)

    @property
    def peak(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        return self._max


class _Stage:
    def __init__(self, sampler: PeakRSS, label: str):
        self.sampler = sampler
        self.label = label
        self.t0 = None
        self.rss0 = None
        self.peak0 = None

    def __enter__(self):
        self.t0 = time.time()
        self.rss0 = psutil.Process().memory_info().rss if psutil else 0
        if self.sampler._max is not None:
            self.peak0 = self.sampler._max
        return self

    def __exit__(self, *args):
        dt = time.time() - self.t0
        if psutil is None:
            print('  %-16s  %8.2f s' % (self.label, dt))
            return
        peak = self.sampler._max
        inc = peak - (self.peak0 or 0)
        print(
            '  %-16s  %8.2f s   peak: %8.1f MB   (+%7.1f MB)' % (
                self.label, dt, peak / 1024**2, inc / 1024**2))


def co() -> dict:
    paramfile = os.path.join(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
        'params_example.yaml')
    with open(paramfile, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    co = config['co']
    co['corr_args']['lengthToSave'] = 200
    return co


def run_lag_window_scenario(corrdir: str, ndays: int, windowed: bool):
    """
    Peak RSS per stage for a data base whose ``lengthToSave`` (300 s) is
    much larger than the lag window that the dv/v estimate needs
    (``tw_start`` 20 s, ``tw_len`` 60 s), for one read mode.

    :param windowed: If True, use the default lag-windowed read; if False,
        the internal full-lag read (``_read_full_lags=True`` behaviour).
    """
    from seismic.db.corr_hdf5 import CorrelationDataBase, h5_FMTSTR
    from seismic.monitor.monitor import make_time_list

    L = _required_lag_halfwindow(
        TW_START, TW_LEN, STRETCH_RANGE, 0.5, FS_BENCH)
    trim0, trim1 = -(TW_START + TW_LEN), TW_START + TW_LEN
    starttimes, endtimes = make_time_list(
        str(START), str(START + ndays * 86400), 86400, 86400)

    label = 'lag-windowed read' if windowed else 'full-lag read'
    print('%s (window half width L = %.1f s of stored +-300 s):'
          % (label, L))
    sampler = PeakRSS()
    with sampler.stage('get_data'):
        with CorrelationDataBase(
                h5_FMTSTR.format(
                    dir=corrdir, network=NET, station=STA,
                    location=LOC, channel=CHA), mode='r') as cdb:
            if windowed:
                cst = cdb._get_data_lag_window(
                    NET, STA, LOC, CHA, TAG, half_len=L)
            else:
                cst = cdb.get_data(NET, STA, LOC, CHA, TAG)
    with sampler.stage('create_corr_bulk'):
        cb = cst.create_corr_bulk(
            network=NET, station=STA, channel=CHA, location=LOC,
            inplace=True)
        del cst
    with sampler.stage('normalize'):
        if windowed:
            # normalisation happens while reading the lag window
            cb.stats.processing_bulk += ['normalize; normtype: absmax']
        else:
            cb.normalize(normtype='absmax')
    with sampler.stage('resample'):
        cb.resample(starttimes, endtimes)
    with sampler.stage('filter'):
        cb.filter((0.5, 10))
    with sampler.stage('copy+trim'):
        from copy import deepcopy as _dc
        stats_copy = _dc(cb.stats)
        cbt = cb.copy().trim(trim0, trim1)
    with sampler.stage('extract_multi_trace'):
        tr = cb.extract_multi_trace(
            win_inc=0, method='mean', percentile=50)
    tw = [np.arange(
        TW_START * cbt.stats['sampling_rate'],
        trim1 * cbt.stats['sampling_rate'], 1)]
    with sampler.stage('stretch 1 (no sim)'):
        dv = cbt.stretch(
            ref_trc=tr, return_sim_mat=False,
            stretch_steps=STRETCH_STEPS,
            stretch_range=STRETCH_RANGE, tw=tw, sides='both',
            ref_tr_trim=(trim0, trim1), ref_tr_stats=stats_copy)
    with sampler.stage('correct_stretch'):
        ccb = cb.correct_stretch(dv)
    with sampler.stage('extract_multi_trace2'):
        tr = ccb.extract_multi_trace(
            win_inc=0, method='mean', percentile=50)
    ccb.trim(trim0, trim1)
    with sampler.stage('stretch 2 (sim_mat)'):
        dv = cbt.stretch(
            ref_trc=tr, return_sim_mat=True,
            stretch_steps=STRETCH_STEPS,
            stretch_range=STRETCH_RANGE, tw=tw, sides='both',
            ref_tr_trim=(trim0, trim1), ref_tr_stats=stats_copy)
    peak = sampler.peak
    print('  ==> overall peak RSS: %.1f MB (%.2f GB)\n' % (
        peak / 1024**2, peak / 1024**3))


def write_lag_window_db(corrdir: str, ndays: int) -> str:
    """Write the data base of the lag-window scenario (lengthToSave 300 s)."""
    import test_monitor_golden as tmg
    c = co()
    c['corr_args']['lengthToSave'] = 300
    tmg.LAG = LAG_BENCH_BIG
    tmg.FS = FS_BENCH
    tmg.NDAYS = ndays
    tmg.PER_DAY = PER_DAY
    tmg.START = START
    write_corr_db(corrdir, c, gaps=False)
    return corrdir


def main():
    parser = argparse.ArgumentParser(
        description='Memory benchmark of the dv/v pipeline.')
    parser.add_argument(
        '--ndays', type=int, default=NDAYS,
        help='Number of days of hourly correlations (default: %i)' % NDAYS)
    parser.add_argument(
        '--scenario', choices=['main', 'lagwindow'], default='main',
        help="'main': daily/hourly dv sampling scenario; 'lagwindow': the "
             'lengthToSave >> lag window scenario (one read mode per '
             'process, see --read)')
    parser.add_argument(
        '--read', choices=['both', 'full', 'windowed'], default='both',
        help='Which read mode to benchmark in the lagwindow scenario')
    parser.add_argument(
        '--corrdir', default=None,
        help='Reuse an existing lagwindow data base instead of writing one')
    parser.add_argument(
        '--run', action='store_true',
        help=argparse.SUPPRESS)   # internal: run one mode in this process
    args = parser.parse_args()

    if args.scenario == 'lagwindow':
        if args.run:
            # single mode, single process (spawned below)
            run_lag_window_scenario(args.corrdir, args.ndays, args.read ==
                                    'windowed')
            return
        # Run in a fresh process per read mode so that the absolute peak
        # RSS values are comparable (the allocator does not return freed
        # memory to the OS).
        if args.corrdir is not None:
            corrdir = args.corrdir
        else:
            tmp = tempfile.TemporaryDirectory()
            corrdir = write_lag_window_db(
                os.path.join(tmp.name, 'corr'), args.ndays)
            print('Lag-window scenario: lengthToSave 300 s, tw_start %g s, '
                  'tw_len %g s (%i days of hourly correlations). '
                  'Data base written.\n' % (TW_START, TW_LEN, args.ndays))
        modes = (
            ['full', 'windowed'] if args.read == 'both'
            else [args.read])
        for mode in modes:
            subprocess.run(
                [sys.executable, os.path.realpath(__file__),
                 '--scenario', 'lagwindow', '--read', mode,
                 '--corrdir', corrdir, '--ndays', str(args.ndays),
                 '--run'],
                check=True)
        if args.corrdir is None:
            tmp.cleanup()
        return

    ndays = args.ndays
    print('Synthetic data: %i days of hourly correlations, %i samples, '
          'float32' % (ndays, LAG_BENCH.size))
    raw_mb = ndays * PER_DAY * LAG_BENCH.size * 4 / 1024**2
    print('Raw data size: %.1f MB\n' % raw_mb)

    tmp = tempfile.TemporaryDirectory()
    try:
        c = co()
        # patch LAG/FS for the data generator
        import test_monitor_golden as tmg
        tmg.LAG = LAG_BENCH
        tmg.FS = FS_BENCH
        tmg.NDAYS = ndays
        tmg.PER_DAY = PER_DAY
        tmg.START = START
        corrdir = os.path.join(tmp.name, 'corr')
        write_corr_db(corrdir, c, gaps=False)
        print('Data base written.\n')

        from seismic.db.corr_hdf5 import CorrelationDataBase, h5_FMTSTR
        from seismic.monitor.monitor import make_time_list

        for label, win_len, date_inc in [
                ('daily dv', 86400, 86400), ('hourly dv', 3600, 3600)]:
            print('%s (win_len=%i s):' % (label, win_len))
            sampler = PeakRSS()
            with sampler.stage('get_data'):
                with CorrelationDataBase(
                        h5_FMTSTR.format(
                            dir=corrdir, network=NET, station=STA,
                            location=LOC, channel=CHA), mode='r') as cdb:
                    cst = cdb.get_data(NET, STA, LOC, CHA, TAG)
            with sampler.stage('create_corr_bulk'):
                cb = cst.create_corr_bulk(
                    network=NET, station=STA, channel=CHA, location=LOC,
                    inplace=True)
                del cst
            with sampler.stage('normalize'):
                cb.normalize(normtype='absmax')
            starttimes, endtimes = make_time_list(
                str(START), str(START + ndays * 86400), date_inc, win_len)
            with sampler.stage('resample'):
                cb.resample(starttimes, endtimes)
            with sampler.stage('filter'):
                cb.filter((0.5, 10))
            with sampler.stage('copy+trim'):
                stats_copy = deepcopy(cb.stats)
                trim0 = -80.
                trim1 = 80.
                cbt = cb.copy().trim(trim0, trim1)
            with sampler.stage('extract_multi_trace'):
                tr = cb.extract_multi_trace(
                    win_inc=0, method='mean', percentile=50)
            tw = [np.arange(
                20 * cbt.stats['sampling_rate'],
                trim1 * cbt.stats['sampling_rate'], 1)]
            with sampler.stage('stretch 1 (no sim)'):
                dv = cbt.stretch(
                    ref_trc=tr, return_sim_mat=False,
                    stretch_steps=STRETCH_STEPS,
                    stretch_range=STRETCH_RANGE, tw=tw, sides='both',
                    ref_tr_trim=(trim0, trim1), ref_tr_stats=stats_copy)
            with sampler.stage('correct_stretch'):
                ccb = cb.correct_stretch(dv)
            with sampler.stage('extract_multi_trace2'):
                tr = ccb.extract_multi_trace(
                    win_inc=0, method='mean', percentile=50)
            ccb.trim(trim0, trim1)
            with sampler.stage('stretch 2 (sim_mat)'):
                dv = cbt.stretch(
                    ref_trc=tr, return_sim_mat=True,
                    stretch_steps=STRETCH_STEPS,
                    stretch_range=STRETCH_RANGE, tw=tw, sides='both',
                    ref_tr_trim=(trim0, trim1), ref_tr_stats=stats_copy)
            peak = sampler.peak
            print('  ==> overall peak RSS: %.1f MB (%.2f GB)\n' % (
                peak / 1024**2, peak / 1024**3))

        # Lag-window scenario (lengthToSave >> needed lag window):
        # one fresh process per read mode so that the absolute peak RSS
        # values are comparable
        print('Lag-window scenario: lengthToSave 300 s, tw_start %g s, '
              'tw_len %g s (%i days of hourly correlations)'
              % (TW_START, TW_LEN, ndays))
        corrdir_big = os.path.join(tmp.name, 'corr_big')
        write_lag_window_db(corrdir_big, ndays)
        print('Data base written.\n')
        for mode in ['full', 'windowed']:
            subprocess.run(
                [sys.executable, os.path.realpath(__file__),
                 '--scenario', 'lagwindow', '--read', mode,
                 '--corrdir', corrdir_big, '--ndays', str(ndays),
                 '--run'],
                check=True)
    finally:
        tmp.cleanup()


if __name__ == '__main__':
    main()
