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
dv/v sampling.

Run from the repository root::

    PYTHONPATH=src python benchmarks/monitor_memory.py

Peak RSS is measured by a background thread sampling
:mod:`psutil` (macOS note: the values are resident set sizes in bytes).
'''

import argparse
import os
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

FS_BENCH = 25.
LAG_BENCH = np.arange(-2500, 2501) / FS_BENCH   # +-100 s -> 5001 samples
NDAYS = 366
STRETCH_STEPS = 1001
STRETCH_RANGE = 0.02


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


def main():
    parser = argparse.ArgumentParser(
        description='Memory benchmark of the dv/v pipeline.')
    parser.add_argument(
        '--ndays', type=int, default=NDAYS,
        help='Number of days of hourly correlations (default: %i)' % NDAYS)
    args = parser.parse_args()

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
    finally:
        tmp.cleanup()


if __name__ == '__main__':
    main()
