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
import os
from unittest import mock
import shutil
import tempfile
import unittest

import numpy as np
from obspy import UTCDateTime, Trace

from seismic.monitor.dv import read_dv
from seismic.spectroscopy.spectroscope import Spectroscope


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


if __name__ == '__main__':
    unittest.main()
