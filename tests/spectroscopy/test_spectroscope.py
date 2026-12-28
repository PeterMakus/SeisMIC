'''
Small integration test for the Spectroscope on synthetic data.

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Friday, 5th December 2026 10:00:00 am
'''
import logging
import os
from unittest import mock
import shutil
import tempfile
import unittest
import warnings

import numpy as np
from obspy import UTCDateTime, Trace

from seismic.monitor.dv import read_dv
from seismic.spectroscopy.db import SpecDBHandler, SpectrogramDataBase
from seismic.spectroscopy.spectroscope import Spectroscope
from seismic.spectroscopy.spectra import cross_spectrogram


def spike_train(npts: int, seed: int = 1234) -> np.ndarray:
    """
    A random spike train with exponentially decaying amplitudes.
    """
    rng = np.random.default_rng(seed)
    g = np.zeros(npts)
    idx = rng.integers(0, npts - 1, npts // 40)
    g[idx] = np.exp(-rng.integers(0, npts - 1, npts // 40) / (npts / 3))
    return g


def write_sds(tr: Trace, sds_root: str):
    """
    Writes a max 1-day-long trace into an SDS structure.
    """
    fmtstr = '{year}/{network}/{station}/{channel}.D/' \
             '{network}.{station}.{location}.{channel}.D.{year}.{doy:03d}'
    fname = os.path.join(
        sds_root, fmtstr.format(
            year=tr.stats.starttime.year,
            doy=tr.stats.starttime.julday, network=tr.stats.network,
            station=tr.stats.station, location=tr.stats.location,
            channel=tr.stats.channel))
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    tr.write(fname, format='MSEED')


class TestWarningLogging(unittest.TestCase):
    """Repeated spectroscopy jobs should not write to earlier log files."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmpdir = tmp.name
        # Keep the process-wide loggers and warning settings untouched.
        manager = logging.Manager(logging.RootLogger(logging.WARNING))
        self.parent = manager.getLogger('seismic')
        self.warnlog = manager.getLogger('py.warnings')
        for patcher in (mock.patch('logging.getLogger', manager.getLogger),
                        mock.patch('logging.captureWarnings')):
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        for logger in (self.parent, self.warnlog):
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()

    def make_job(self, name):
        options = {
            'proj_dir': os.path.join(self.tmpdir, name),
            'log_subdir': 'log', 'log_level': 'WARNING',
            'spec': {'subdir': 'spectra', 'start_date': '2020-01-01',
                     'end_date': '2020-01-02'}}
        return Spectroscope(options, store_client=mock.Mock())

    def test_warning_goes_only_to_current_job(self):
        first = self.make_job('first')
        self.warnlog.warning('first warning')
        second = self.make_job('second')
        self.warnlog.warning('second warning')
        with open(first.logfilename) as f:
            text = f.read()
        self.assertIn('first warning', text)
        self.assertNotIn('second warning', text)
        with open(second.logfilename) as f:
            self.assertEqual(f.read().count('second warning'), 1)
        self.assertEqual(len(self.warnlog.handlers), 1)

    def test_user_handlers_are_preserved(self):
        custom = logging.FileHandler(os.path.join(self.tmpdir, 'user.log'))
        self.parent.addHandler(custom)
        other = logging.NullHandler()
        self.warnlog.addHandler(other)
        job = self.make_job('spec')
        self.warnlog.warning('current warning')
        self.assertIn(other, self.warnlog.handlers)
        self.assertIn(custom, self.parent.handlers)
        self.assertNotIn(custom, self.warnlog.handlers)
        with open(job.logfilename) as f:
            self.assertEqual(f.read().count('current warning'), 1)


class TestSpectroscope(unittest.TestCase):
    eps = -0.02  # velocity change applied on the last day

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        proj = os.path.join(cls.tmpdir, 'proj')
        sds_root = os.path.join(proj, 'mseed')
        fs = 20.
        dur = 3600  # one hour of data per day
        npts = int(dur * fs)
        # Green's function: 40 s long coda-like spike train
        ng = int(40 * fs)
        t = np.arange(ng) / fs
        g = spike_train(ng, seed=7)
        g_eps = np.interp(t * (1 + cls.eps), t, g)
        rng = np.random.default_rng(5)
        # 3 days of data: white noise convolved with g
        # (last day with the velocity-changed g_eps)
        for k in range(3):
            noise = rng.standard_normal(npts + ng)
            data = np.convolve(noise, g_eps if k == 2 else g)[ng:ng + npts]
            tr = Trace(data)
            tr.stats.network = 'SY'
            tr.stats.station = 'SYN'
            tr.stats.location = ''
            tr.stats.channel = 'HHE'
            tr.stats.sampling_rate = fs
            tr.stats.starttime = UTCDateTime(2016, 1, 1) + k * 86400
            tr.data = tr.data.astype('float32')
            write_sds(tr, sds_root)

        cls.options = {
            'proj_dir': proj,
            'log_subdir': 'log',
            'log_level': 'WARNING',
            'fig_subdir': 'figures',
            'net': {'network': 'SY', 'station': 'SYN', 'component': 'E'},
            'spec': {
                'subdir': 'spectrograms',
                'dv_subdir': 'vel_change_spec',
                'plot_vel_change': False,
                'sampling_rate': 20,
                'win_len': 51.2,
                'overlap': 0.5,
                'n_avg': 4,
                'combinations': 'single',
                'remove_response': False,
                'split': {
                    'method': 'butterworth',
                    'args': {'smooth': 1.0, 'order': 4}},
                'freq_min': 1.5,
                'freq_max': 5.0,
                'stretch_range': 0.05,
                'stretch_steps': 501,
                'dt_ref': {'win_inc': 0, 'method': 'mean',
                           'percentile': 50},
                'read_start': '2016-01-01',
                'read_end': '2016-01-04'},
            'dv': {'start_date': '2016-01-01', 'end_date': '2016-01-04',
                   'win_len': 86400, 'date_inc': 86400}}

        from seismic.trace_data.waveform import Store_Client
        sc = Store_Client(
            mock.MagicMock(), proj,
            logparams={'loglevel': 'WARNING',
                       'logdir': os.path.join(proj, 'log')})
        spec = Spectroscope(cls.options, store_client=sc)
        spec.compute_spectra()

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir)

    def _spectroscope(self, options):
        from seismic.trace_data.waveform import Store_Client
        proj = options['proj_dir']
        sc = Store_Client(
            mock.MagicMock(), proj,
            logparams={'loglevel': 'WARNING',
                       'logdir': os.path.join(proj, 'log')})
        return Spectroscope(options, store_client=sc)

    def test_spectrogram_file(self):
        outf = os.path.join(
            self.options['proj_dir'], 'spectrograms', 'SY.SYN.-.HHE.h5')
        self.assertTrue(os.path.isfile(outf))

    def test_dv(self):
        spec = self._spectroscope(self.options)
        dv = spec.compute_velocity_change('SY', 'SYN', '-', 'HHE')
        self.assertEqual(dv.method, 'spectral')
        self.assertEqual(dv.value_type, 'stretch')
        self.assertEqual(len(dv.value), 3)
        self.assertFalse(np.all(np.isnan(dv.value)))
        self.assertTrue(np.all(
            np.isnan(dv.value) | (np.abs(dv.value) <= 0.05)))
        # the velocity drop on the last day is recovered with the correct
        # sign (stored value = -dv/v, relative to the first day)
        self.assertAlmostEqual(
            dv.value[2] - dv.value[0], -self.eps, delta=0.004)
        # saved DVs can be read again
        outf = os.path.join(
            self.options['proj_dir'], 'vel_change_spec',
            'DV-SY.SYN.-.HHE.npz')
        self.assertTrue(os.path.isfile(outf))
        dv_read = read_dv(outf)
        self.assertEqual(dv_read.method, 'spectral')
        self.assertEqual(dv_read.value_type, 'stretch')
        np.testing.assert_array_equal(dv_read.value, dv.value)

    def test_dv_independent_of_column_order(self):
        # the time binning sorts unsorted spectrogram columns first
        spec = self._spectroscope(self.options)
        dv = spec.compute_velocity_change('SY', 'SYN', '-', 'HHE')
        orig = SpecDBHandler.get_spectrogram

        def shuffled(self_db, *args, **kwargs):
            A, freqs, times = orig(self_db, *args, **kwargs)
            order = np.random.default_rng(0).permutation(len(times))
            return A[:, order], freqs, times[order]

        with mock.patch.object(
                SpecDBHandler, 'get_spectrogram', shuffled):
            dv2 = spec.compute_velocity_change('SY', 'SYN', '-', 'HHE')
        np.testing.assert_array_equal(dv2.value, dv.value)

    def test_multi_reference_dv(self):
        options = dict(self.options)
        options['spec'] = dict(self.options['spec'])
        options['spec']['dt_ref'] = {
            'win_inc': 1, 'method': 'mean', 'percentile': 50}
        spec = self._spectroscope(options)
        dv = spec.compute_velocity_change('SY', 'SYN', '-', 'HHE')
        self.assertEqual(dv.method, 'spectral')
        self.assertEqual(len(dv.value), 3)
        self.assertFalse(np.all(np.isnan(dv.value)))

    def test_mean_averaging_dv(self):
        # the dv/v time windows can also be averaged with the mean
        options = dict(self.options)
        options['spec'] = dict(self.options['spec'])
        options['spec']['averaging'] = 'mean'
        spec = self._spectroscope(options)
        dv = spec.compute_velocity_change('SY', 'SYN', '-', 'HHE')
        self.assertAlmostEqual(
            dv.value[2] - dv.value[0], -self.eps, delta=0.004)

    def test_bulk(self):
        spec = self._spectroscope(self.options)
        spec.compute_velocity_change_bulk()

    def test_quefrency_sampling_warning(self):
        win = self.options['spec']['win_len']  # 51.2 s
        split = {'method': 'gaussian', 'args': {'smooth': 1.0}}
        # no zero padding: df = 1 / win_len -> undersampled
        spec = self._spectroscope(self.options)
        with self.assertWarns(UserWarning):
            spec._check_quefrency_sampling(
                np.arange(0, 10, 1 / win), split)
        # zero padded by 4: no warning
        spec = self._spectroscope(self.options)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            spec._check_quefrency_sampling(
                np.arange(0, 10, 1 / (4 * win)), split)
            # a quefrency band-pass well below the Nyquist quefrency
            spec._check_quefrency_sampling(
                np.arange(0, 10, 1 / win),
                {'method': 'bandpass', 'args': {'band': [4, 10]}})

    def _emulate_two_ranks(self, name, write_buffer_mb=None):
        # Emulate rank 0 of two ranks. The second rank returns no results.
        options = dict(self.options)
        options['spec'] = dict(self.options['spec'])
        if write_buffer_mb is not None:
            options['spec']['write_buffer_mb'] = write_buffer_mb
        options['proj_dir'] = os.path.join(self.tmpdir, name)
        shutil.copytree(
            os.path.join(self.options['proj_dir'], 'mseed'),
            os.path.join(options['proj_dir'], 'mseed'))
        spec = self._spectroscope(options)
        spec.psize = 2
        spec.rank = 0
        spec.comm = mock.MagicMock()
        spec.comm.bcast.side_effect = lambda obj, root=0: obj
        spec.comm.recv.return_value = {}
        writes = []
        orig = spec._write_spectrogram_chunks

        def spy(results, tag):
            writes.append(len(results))
            return orig(results, tag)
        spec._write_spectrogram_chunks = spy
        spec.compute_spectra()
        outf = os.path.join(
            options['proj_dir'], 'spectrograms', 'SY.SYN.-.HHE.h5')
        with SpectrogramDataBase(outf, mode='r') as sdb:
            _, _, times = sdb.get_spectrogram('SY', 'SYN', '-', 'HHE')
        days = np.unique([
            UTCDateTime(t).julday for t in np.atleast_1d(times)])
        return spec, writes, days

    def test_point_to_point_no_gather(self):
        # The results must never be collected with one big gather: that
        # can exceed the 2 GiB MPI message limit (MPI_ERR_ARG). Rank 0
        # receives each other rank's result separately, once per round.
        spec, writes, days = self._emulate_two_ranks('proj_p2p')
        spec.comm.gather.assert_not_called()
        # 3 days on 2 ranks -> 2 rounds -> one recv from rank 1 per round
        self.assertEqual(spec.comm.recv.call_count, 2)
        for ii, call in enumerate(spec.comm.recv.call_args_list):
            self.assertEqual(call.kwargs, {'source': 1, 'tag': ii})
        # with the default 1 GB buffer everything is written once
        # (rank 0's two days; rank 1 sent empty results)
        self.assertEqual(writes, [2])
        # rank 0 computed days 1 and 3
        np.testing.assert_array_equal(days, [1, 3])

    def test_write_buffer_cap(self):
        # A tiny cap flushes the buffer after each received result
        _, writes, days = self._emulate_two_ranks(
            'proj_cap', write_buffer_mb=1e-6)
        self.assertEqual(writes, [1, 1])
        np.testing.assert_array_equal(days, [1, 3])

    def _two_station_project(self, name):
        # raw data only, with a second station SYN2 (a copy of SYN with
        # different noise)
        options = dict(self.options)
        options['spec'] = dict(self.options['spec'])
        options['net'] = dict(self.options['net'], station='SYN*')
        options['proj_dir'] = os.path.join(self.tmpdir, name)
        sds_root = os.path.join(options['proj_dir'], 'mseed')
        shutil.copytree(
            os.path.join(self.options['proj_dir'], 'mseed'), sds_root)
        rng = np.random.default_rng(3)
        for k in range(3):
            tr = Trace(rng.standard_normal(72000).astype('float32'))
            tr.stats.network = 'SY'
            tr.stats.station = 'SYN2'
            tr.stats.channel = 'HHE'
            tr.stats.sampling_rate = 20.
            tr.stats.starttime = UTCDateTime(2016, 1, 1) + k * 86400
            write_sds(tr, sds_root)
        return options

    def _read_all(self, options):
        out = {}
        for sta in ('SYN', 'SYN2'):
            f = os.path.join(
                options['proj_dir'], 'spectrograms', f'SY.{sta}.-.HHE.h5')
            if not os.path.isfile(f):
                continue
            with SpectrogramDataBase(f, mode='r') as sdb:
                out[sta] = sdb.get_spectrogram('SY', sta, '-', 'HHE')
        return out

    def test_by_station(self):
        # With at least as many stations as ranks, every rank computes and
        # writes whole stations: nothing is sent between the ranks, each
        # file is written by one rank only, and the result equals that of
        # a single process.
        ref = self._two_station_project('proj_sta_ref')
        self._spectroscope(ref).compute_spectra()
        expected = self._read_all(ref)
        self.assertEqual(sorted(expected), ['SYN', 'SYN2'])

        options = self._two_station_project('proj_sta')
        plist = self._spectroscope(options)._make_task_list()
        self.assertEqual(len(plist), 6)
        written = {}
        for rank in (0, 1):
            spec = self._spectroscope(options)
            spec.psize = 2
            spec.rank = rank
            spec.comm = mock.MagicMock()
            spec.comm.bcast.side_effect = lambda obj, root=0: plist
            spec.compute_spectra()
            spec.comm.send.assert_not_called()
            spec.comm.recv.assert_not_called()
            spec.comm.gather.assert_not_called()
            written[rank] = sorted(self._read_all(options))
        # rank 0 wrote one station, rank 1 the other one
        self.assertEqual(written, {0: ['SYN'], 1: ['SYN', 'SYN2']})
        result = self._read_all(options)
        for sta in ('SYN', 'SYN2'):
            for a, b in zip(expected[sta], result[sta]):
                np.testing.assert_array_equal(a, b)

    def test_by_day_with_fewer_stations_than_ranks(self):
        # two stations on three ranks: rank 0 collects the station-days
        options = self._two_station_project('proj_day3')
        spec = self._spectroscope(options)
        spec.psize = 3
        spec.rank = 0
        spec.comm = mock.MagicMock()
        spec.comm.bcast.side_effect = lambda obj, root=0: obj
        spec.comm.recv.return_value = {}
        spec.compute_spectra()
        # 6 station-days on 3 ranks -> 2 rounds, 2 receives per round
        self.assertEqual(spec.comm.recv.call_count, 4)

    def _copy_project(self, name, **spec_kw):
        # copy of the project including the computed spectrograms
        options = dict(self.options)
        options['spec'] = dict(self.options['spec'], **spec_kw)
        options['proj_dir'] = os.path.join(self.tmpdir, name)
        shutil.copytree(self.options['proj_dir'], options['proj_dir'])
        return options

    def test_skip_existing(self):
        # running again on a complete database computes nothing
        options = self._copy_project('proj_skip')
        spec = self._spectroscope(options)
        self.assertEqual(spec._make_task_list(), [])
        with mock.patch.object(
                spec, '_spectrogram_for_window') as sfw:
            spec.compute_spectra()
        sfw.assert_not_called()

    def test_skip_existing_fills_gap(self):
        # only the missing day is computed; the result equals the full
        # computation
        options = self._copy_project('proj_gap')
        outf = os.path.join(
            options['proj_dir'], 'spectrograms', 'SY.SYN.-.HHE.h5')
        with SpectrogramDataBase(outf, mode='r') as sdb:
            A0, f0, t0 = sdb.get_spectrogram('SY', 'SYN', '-', 'HHE')
            starts = sdb.get_available_starttimes('SY', 'SYN', '-', 'HHE')
        self.assertEqual(len(starts), 3)
        with SpectrogramDataBase(
                outf, mode='r+', _force=True) as sdb:
            del sdb[f'/spectrogram/SY/SYN/-/HHE/{starts[1]:.0f}']
        spec = self._spectroscope(options)
        day2 = UTCDateTime(2016, 1, 2).timestamp
        self.assertEqual(
            spec._make_task_list(), [('SY', 'SYN', day2, day2 + 86400, [])])
        spec.compute_spectra()
        with SpectrogramDataBase(outf, mode='r') as sdb:
            A1, f1, t1 = sdb.get_spectrogram('SY', 'SYN', '-', 'HHE')
        np.testing.assert_array_equal(t0, t1)
        np.testing.assert_array_equal(f0, f1)
        np.testing.assert_allclose(A0, A1)

    def test_skip_existing_different_params(self):
        # existing files with other options fail before any computation
        options = self._copy_project('proj_diff', n_avg=2)
        spec = self._spectroscope(options)
        with mock.patch.object(
                spec, '_spectrogram_for_window') as sfw:
            with self.assertRaises(PermissionError):
                spec.compute_spectra()
        sfw.assert_not_called()
        # allowed explicitly: existing days are still skipped
        options['spec']['allow_different_params'] = True
        spec = self._spectroscope(options)
        self.assertEqual(spec._make_task_list(), [])

    def test_skip_existing_other_component(self):
        # files of components that are not requested are ignored
        options = self._copy_project('proj_comp')
        options['net'] = dict(options['net'], component='Z')
        spec = self._spectroscope(options)
        self.assertEqual(spec.find_existing_times(), {})
        self.assertEqual(len(spec._make_task_list()), 3)

    def test_skip_existing_new_component(self):
        # a component added later is computed for the existing days, the
        # existing component is not computed again
        options = self._copy_project('proj_newcomp')
        options['net'] = dict(options['net'], component='*')
        sds_root = os.path.join(options['proj_dir'], 'mseed')
        rng = np.random.default_rng(11)
        for k in range(3):
            tr = Trace(rng.standard_normal(72000).astype('float32'))
            tr.stats.network = 'SY'
            tr.stats.station = 'SYN'
            tr.stats.channel = 'HHZ'
            tr.stats.sampling_rate = 20.
            tr.stats.starttime = UTCDateTime(2016, 1, 1) + k * 86400
            write_sds(tr, sds_root)
        spec = self._spectroscope(options)
        tasks = spec._make_task_list()
        self.assertEqual(len(tasks), 3)
        for task in tasks:
            self.assertEqual(task[4], ['-.HHE'])
        specdir = os.path.join(options['proj_dir'], 'spectrograms')
        outf = os.path.join(specdir, 'SY.SYN.-.HHE.h5')
        mtime = os.path.getmtime(outf)
        with warnings.catch_warnings():
            # re-adding existing chunks would warn
            warnings.filterwarnings('error', message='.*already in file.*')
            spec.compute_spectra()
        self.assertEqual(os.path.getmtime(outf), mtime)
        with SpectrogramDataBase(
                os.path.join(specdir, 'SY.SYN.-.HHZ.h5'), mode='r') as sdb:
            starts = sdb.get_available_starttimes('SY', 'SYN', '-', 'HHZ')
        self.assertEqual(len(starts), 3)
        # now everything is there
        self.assertEqual(self._spectroscope(options)._make_task_list(), [])

    def test_skip_existing_same_station_pairs(self):
        # with cross-spectra, only the missing pairs are computed
        options = self._copy_project('proj_pairs')
        options['net'] = dict(options['net'], component='*')
        spec = self._spectroscope(options)
        spec.spec_options['combinations'] = 'same_station'
        sds_root = os.path.join(options['proj_dir'], 'mseed')
        for f in ['N', 'Z']:
            tr = Trace(np.zeros(10, dtype='float32'))
            tr.stats.network = 'SY'
            tr.stats.station = 'SYN'
            tr.stats.channel = f'HH{f}'
            tr.stats.sampling_rate = 20.
            tr.stats.starttime = UTCDateTime(2016, 1, 1)
            write_sds(tr, sds_root)
        t0 = UTCDateTime(2016, 1, 1).timestamp
        self.assertEqual(
            spec._expected_keys('SY', 'SYN', t0, t0 + 86400),
            {'-.HHE-HHN', '-.HHE-HHZ', '-.HHN-HHZ'})


class TestSpectroscopeOptions(unittest.TestCase):
    """
    Tests the optional processing variants: same-station cross-spectra,
    the quefrency band-pass split, the energy normalisation, zero padding,
    and the frequency crop.
    """
    eps = -0.02  # velocity change applied on the last day

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        proj = os.path.join(cls.tmpdir, 'proj')
        sds_root = os.path.join(proj, 'mseed')
        fs = 20.
        dur = 3600  # one hour of data per day
        npts = int(dur * fs)
        # Green's function: 40 s long coda-like spike train
        ng = int(40 * fs)
        t = np.arange(ng) / fs
        g = spike_train(ng, seed=7)
        g_eps = np.interp(t * (1 + cls.eps), t, g)
        rng = np.random.default_rng(5)
        # 3 days of data, two channels with independent noise convolved
        # with the same Green's function (last day with the velocity
        # changed g_eps)
        for k in range(3):
            for cha in ('HHE', 'HHN'):
                noise = rng.standard_normal(npts + ng)
                data = np.convolve(
                    noise, g_eps if k == 2 else g)[ng:ng + npts]
                tr = Trace(data.astype('float32'))
                tr.stats.network = 'SY'
                tr.stats.station = 'SYN'
                tr.stats.location = ''
                tr.stats.channel = cha
                tr.stats.sampling_rate = fs
                tr.stats.starttime = UTCDateTime(2016, 1, 1) + k * 86400
                write_sds(tr, sds_root)

        cls.options = {
            'proj_dir': proj,
            'log_subdir': 'log',
            'log_level': 'WARNING',
            'fig_subdir': 'figures',
            'net': {'network': 'SY', 'station': 'SYN', 'component': '*'},
            'spec': {
                'subdir': 'spectrograms',
                'dv_subdir': 'vel_change_spec',
                'plot_vel_change': False,
                'sampling_rate': 20,
                # 102.4 s = 2048 samples: the quefrency Nyquist
                # (1 / (2 df)) is 51.2 s, so that the band (4, 49) s
                # is resolvable (as in Christoph's code, nfft 2048)
                'win_len': 102.4,
                'overlap': 0.5,
                'n_avg': 4,
                'combinations': 'same_station',
                'remove_response': False,
                'split': {
                    'method': 'bandpass',
                    'args': {'band': [4, 49], 'order': 3}},
                'normalisation': 'energy',
                'normalisation_band': [2, 5],
                'freq_min': 2.0,
                'freq_max': 5.0,
                'stretch_range': 0.05,
                'stretch_steps': 501,
                'dt_ref': {'win_inc': 0, 'method': 'mean',
                           'percentile': 50},
                'read_start': '2016-01-01',
                'read_end': '2016-01-04'},
            'dv': {'start_date': '2016-01-01', 'end_date': '2016-01-04',
                   'win_len': 86400, 'date_inc': 86400}}

        from seismic.trace_data.waveform import Store_Client
        sc = Store_Client(
            mock.MagicMock(), proj,
            logparams={'loglevel': 'WARNING',
                       'logdir': os.path.join(proj, 'log')})
        spec = Spectroscope(cls.options, store_client=sc)
        spec.compute_spectra()

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir)

    def _spectroscope(self, options):
        from seismic.trace_data.waveform import Store_Client
        proj = options['proj_dir']
        sc = Store_Client(
            mock.MagicMock(), proj,
            logparams={'loglevel': 'WARNING',
                       'logdir': os.path.join(proj, 'log')})
        return Spectroscope(options, store_client=sc)

    def test_cross_spectrogram_file(self):
        outf = os.path.join(
            self.options['proj_dir'], 'spectrograms',
            'SY.SYN.-.HHE-HHN.h5')
        self.assertTrue(os.path.isfile(outf))
        with SpectrogramDataBase(outf, mode='r') as sdb:
            A, freqs, times = sdb.get_spectrogram('SY', 'SYN', '-', 'HHE-HHN')
        self.assertEqual(A.shape[1], len(times))
        self.assertGreater(A.shape[1], 0)

    def test_dv_bandpass_energy(self):
        spec = self._spectroscope(self.options)
        dv = spec.compute_velocity_change('SY', 'SYN', '-', 'HHE-HHN')
        self.assertEqual(dv.method, 'spectral')
        self.assertEqual(len(dv.value), 3)
        self.assertFalse(np.all(np.isnan(dv.value)))
        self.assertTrue(np.all(
            np.isnan(dv.value) | (np.abs(dv.value) <= 0.05)))
        self.assertAlmostEqual(
            dv.value[2] - dv.value[0], -self.eps, delta=0.01)
        # the processing is recorded in the dv object
        self.assertEqual(dv.dv_processing.get('normalisation'), 'energy')
        self.assertEqual(
            dv.dv_processing.get('split', {}).get('method'), 'bandpass')

    def test_fmax_and_mult(self):
        options = dict(self.options)
        options['spec'] = dict(self.options['spec'])
        options['spec']['subdir'] = 'spectrograms_fmax'
        options['spec']['dv_subdir'] = 'vel_change_spec_fmax'
        options['spec']['fmax'] = 5.
        options['spec']['mult'] = 2
        options['spec']['combinations'] = 'single'
        spec = self._spectroscope(options)
        spec.compute_spectra()
        outf = os.path.join(
            options['proj_dir'], 'spectrograms_fmax', 'SY.SYN.-.HHE.h5')
        with SpectrogramDataBase(outf, mode='r') as sdb:
            A, freqs, times = sdb.get_spectrogram('SY', 'SYN', '-', 'HHE')
        # zero padding: df is halved (win_len = 2048 samples, mult = 2)
        self.assertAlmostEqual(freqs[1] - freqs[0], 20. / (2048 * 2))
        # ... and the spectrogram is cropped to fmax = 5 Hz
        self.assertLessEqual(freqs[-1], 5.)
        # the dv can still be computed from the padded, cropped data
        dv = spec.compute_velocity_change('SY', 'SYN', '-', 'HHE')
        self.assertAlmostEqual(
            dv.value[2] - dv.value[0], -self.eps, delta=0.01)

    def test_amplitude_average(self):
        options = dict(self.options)
        options['spec'] = dict(self.options['spec'])
        options['spec']['subdir'] = 'spectrograms_amp'
        options['spec']['dv_subdir'] = 'vel_change_spec_amp'
        options['spec']['combinations'] = 'single'
        options['spec']['amplitude_average'] = 'amplitude'
        options['spec']['split'] = {
            'method': 'butterworth', 'args': {'smooth': 1.0}}
        spec = self._spectroscope(options)
        spec.compute_spectra()
        dv = spec.compute_velocity_change('SY', 'SYN', '-', 'HHE')
        self.assertAlmostEqual(
            dv.value[2] - dv.value[0], -self.eps, delta=0.01)
        # the option is recorded in the spectrogram file
        outf = os.path.join(
            options['proj_dir'], 'spectrograms_amp', 'SY.SYN.-.HHE.h5')
        with SpectrogramDataBase(outf, mode='r') as sdb:
            opts = sdb.get_options()
        self.assertEqual(opts.get('amplitude_average'), 'amplitude')


class TestSpectroscopeBetweenStations(unittest.TestCase):
    """
    Inter-station cross-spectra (``combinations: 'between_stations'``).
    Two stations record the same noise source, each through its own
    Green's function; both Green's functions are stretched on the last
    day. The second station starts 0.5 s later to test the alignment of
    the window grid.
    """
    eps = -0.02  # velocity change applied on the last day
    offset = 0.5  # s, start time offset of the second station

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        proj = os.path.join(cls.tmpdir, 'proj')
        sds_root = os.path.join(proj, 'mseed')
        fs = 20.
        npts = int(3600 * fs)
        ng = int(40 * fs)
        t = np.arange(ng) / fs
        gs = {'STA': spike_train(ng, seed=7), 'STB': spike_train(ng, seed=8)}
        rng = np.random.default_rng(5)
        cls.data = {}
        for k in range(3):
            noise = rng.standard_normal(npts + 2 * ng)
            for sta, g in gs.items():
                if k == 2:
                    g = np.interp(t * (1 + cls.eps), t, g)
                shift = int(cls.offset * fs) if sta == 'STB' else 0
                data = np.convolve(noise, g)[ng + shift:ng + shift + npts]
                # a little incoherent noise
                data = data + 0.05 * np.std(data) * rng.standard_normal(
                    npts)
                tr = Trace(data.astype('float32'))
                tr.stats.network = 'SY'
                tr.stats.station = sta
                tr.stats.channel = 'HHZ'
                tr.stats.sampling_rate = fs
                tr.stats.starttime = UTCDateTime(2016, 1, 1) + k * 86400 \
                    + (cls.offset if sta == 'STB' else 0)
                write_sds(tr, sds_root)
                cls.data[(sta, k)] = tr

        cls.options = {
            'proj_dir': proj,
            'log_subdir': 'log',
            'log_level': 'WARNING',
            'fig_subdir': 'figures',
            'net': {'network': 'SY', 'station': '*', 'component': 'Z'},
            'spec': {
                'subdir': 'spectrograms',
                'dv_subdir': 'vel_change_spec',
                'plot_vel_change': False,
                'sampling_rate': 20,
                'win_len': 102.4,
                'overlap': 0.5,
                'n_avg': 4,
                'combinations': 'between_stations',
                'remove_response': False,
                'freq_min': 1.5,
                'freq_max': 5.0,
                'stretch_range': 0.05,
                'stretch_steps': 501,
                'dt_ref': {'win_inc': 0, 'method': 'mean',
                           'percentile': 50},
                'read_start': '2016-01-01',
                'read_end': '2016-01-04'},
            'dv': {'start_date': '2016-01-01', 'end_date': '2016-01-04',
                   'win_len': 86400, 'date_inc': 86400}}
        cls._spectroscope(cls.options).compute_spectra()

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir)

    @staticmethod
    def _spectroscope(options):
        from seismic.trace_data.waveform import Store_Client
        proj = options['proj_dir']
        sc = Store_Client(
            mock.MagicMock(), proj,
            logparams={'loglevel': 'WARNING',
                       'logdir': os.path.join(proj, 'log')})
        return Spectroscope(options, store_client=sc)

    def _read(self, options=None):
        options = options or self.options
        outf = os.path.join(
            options['proj_dir'], options['spec']['subdir'],
            'SY-SY.STA-STB.-.HHZ-HHZ.h5')
        with SpectrogramDataBase(outf, mode='r') as sdb:
            return sdb.get_spectrogram('SY-SY', 'STA-STB', '-', 'HHZ-HHZ')

    def test_only_pair_files(self):
        files = sorted(os.listdir(os.path.join(
            self.options['proj_dir'], 'spectrograms')))
        self.assertEqual(files, ['SY-SY.STA-STB.-.HHZ-HHZ.h5'])

    def test_matches_direct_cross_spectrogram(self):
        A, freqs, times = self._read()
        t0 = UTCDateTime(2016, 1, 1)
        day = (times >= t0.timestamp) & (times < t0.timestamp + 86400)
        A = A[:, day]
        times = times[day]
        # windows start on the grid of STA (step 1024 samples); STB starts
        # 10 samples later, so its first grid window is k = 1 and the
        # first complete group of n_avg = 4 windows starts at k = 4
        step, n_avg = 1024, 4
        self.assertAlmostEqual(times[0] - t0.timestamp, n_avg * step / 20.)
        # the Spectroscope detrends the whole trace before the FFT
        da = self.data[('STA', 0)].copy().detrend('linear').data[
            n_avg * step:]
        db = self.data[('STB', 0)].copy().detrend('linear').data[
            n_avg * step - 10:]
        n = min(len(da), len(db))
        A_ref, f_ref, _ = cross_spectrogram(
            da[:n], db[:n], 20., 2048, 0.5, n_avg=n_avg, averaging='median',
            dtype=np.float32)
        np.testing.assert_allclose(freqs, f_ref)
        nt = min(A.shape[1], A_ref.shape[1])
        self.assertGreater(nt, 5)
        np.testing.assert_allclose(
            A[:, :nt], A_ref[:, :nt], rtol=1e-4,
            atol=1e-4 * np.abs(A_ref).max())

    def test_dv(self):
        spec = self._spectroscope(self.options)
        dv = spec.compute_velocity_change('SY-SY', 'STA-STB', '-', 'HHZ-HHZ')
        self.assertEqual(len(dv.value), 3)
        self.assertAlmostEqual(
            dv.value[2] - dv.value[0], -self.eps, delta=0.005)

    def test_xcombinations(self):
        spec = self._spectroscope(self.options)
        self.assertTrue(
            spec._pair_requested('SY.STA..HHZ', 'SY.STB..HHZ'))
        self.assertFalse(
            spec._pair_requested('SY.STA..HHZ', 'SY.STA..HHN'))
        spec.spec_options['xcombinations'] = ['SY-SY.STA-STC']
        self.assertFalse(
            spec._pair_requested('SY.STA..HHZ', 'SY.STB..HHZ'))
        spec.spec_options['xcombinations'] = ['SY-SY.STB-STA']
        self.assertTrue(
            spec._pair_requested('SY.STA..HHZ', 'SY.STB..HHZ'))

    def test_skip_existing(self):
        spec = self._spectroscope(self.options)
        t0 = UTCDateTime(2016, 1, 1).timestamp
        self.assertEqual(
            spec._expected_pair_keys(
                [('SY', 'STA'), ('SY', 'STB')], t0, t0 + 86400),
            {'SY-SY.STA-STB.-.HHZ-HHZ'})
        # everything is already computed
        self.assertEqual(spec._make_cross_station_task_list(), [])

    def test_n_avg_1_warns(self):
        options = dict(self.options)
        options['spec'] = dict(
            self.options['spec'], n_avg=1, subdir='spectrograms_navg1')
        spec = self._spectroscope(options)
        with self.assertWarns(UserWarning):
            spec.compute_spectra()
        A, _, _ = self._read(options)
        self.assertGreater(A.shape[1], 0)


class TestCommonSpan(unittest.TestCase):
    def test_returns_traces_of_equal_length(self):
        # partially overlapping traces (e.g., channels that start at
        # different samples) are cut to their common span
        from seismic.spectroscopy.spectroscope import _common_span
        tr0 = Trace(np.arange(100, dtype=float))
        tr1 = Trace(np.arange(100, dtype=float))
        tr0.stats.sampling_rate = tr1.stats.sampling_rate = 10.
        tr1.stats.starttime = tr0.stats.starttime + 1.03
        pairs = _common_span(tr0, tr1)
        self.assertEqual(len(pairs), 1)
        ta, tb = pairs[0]
        self.assertIsInstance(ta, Trace)
        self.assertIsInstance(tb, Trace)
        self.assertEqual(len(ta.data), len(tb.data))
        self.assertGreater(len(ta.data), 80)


if __name__ == '__main__':
    unittest.main()
