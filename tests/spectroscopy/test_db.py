'''
Tests for the hdf5 store of the ambient noise spectroscopy.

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
import shutil
import tempfile
import unittest
import warnings

import numpy as np

from seismic.spectroscopy.db import SpectrogramDataBase, spec_FMTSTR


class TestSpectrogramDataBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.opts = {'sampling_rate': 20, 'win_len': 102.4, 'overlap': 0.5,
                     'n_avg': 1, 'combinations': 'single',
                     'remove_response': False,
                     'split': {'method': 'butterworth',
                               'args': {'smooth': 1.0, 'order': 4}},
                     'freq_min': 1.5, 'freq_max': 5.0}
        rng = np.random.default_rng(11)
        self.freqs = np.fft.rfftfreq(2048, 1 / 20)
        self.A0 = rng.standard_normal((len(self.freqs), 100))
        self.A1 = rng.standard_normal((len(self.freqs), 80))
        self.t0 = np.arange(100) * 51.2 + 1e6
        self.t1 = np.arange(80) * 51.2 + 1e6 + 86400
        self.net, self.sta, self.loc, self.cha = 'X9', 'IR1', '-', 'HHE'

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir)

    def _path(self):
        return spec_FMTSTR.format(
            dir=self.tmpdir, network=self.net, station=self.sta,
            location=self.loc, channel=self.cha)

    def test_round_trip(self):
        path = self._path()
        with SpectrogramDataBase(path, options=self.opts, mode='a') as sdb:
            sdb.add_spectrogram(
                self.A0, self.freqs, self.t0, self.net, self.sta, self.loc,
                self.cha)
            sdb.add_spectrogram(
                self.A1, self.freqs, self.t1, self.net, self.sta, self.loc,
                self.cha)
        with SpectrogramDataBase(path, mode='r') as sdb:
            A, freqs, times = sdb.get_spectrogram(
                self.net, self.sta, self.loc, self.cha)
        self.assertEqual(A.shape[1], 180)
        np.testing.assert_allclose(A[:, :100], self.A0, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(A[:, 100:], self.A1, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(freqs, self.freqs)
        np.testing.assert_allclose(
            times, np.hstack([self.t0, self.t1]), rtol=1e-6)

    def test_time_selection(self):
        path = self._path()
        with SpectrogramDataBase(path, options=self.opts, mode='a') as sdb:
            sdb.add_spectrogram(
                self.A0, self.freqs, self.t0, self.net, self.sta, self.loc,
                self.cha)
            sdb.add_spectrogram(
                self.A1, self.freqs, self.t1, self.net, self.sta, self.loc,
                self.cha)
        with SpectrogramDataBase(path, mode='r') as sdb:
            A, freqs, times = sdb.get_spectrogram(
                self.net, self.sta, self.loc, self.cha,
                starttime=1e6 + 80000)
        self.assertEqual(A.shape[1], len(self.t1))
        np.testing.assert_allclose(times, self.t1, rtol=1e-6)

    def test_get_options(self):
        path = self._path()
        with SpectrogramDataBase(path, options=self.opts, mode='a') as sdb:
            pass
        with SpectrogramDataBase(path, mode='r') as sdb:
            self.assertEqual(sdb.get_options(), self.opts)
            with self.assertRaises(KeyError):
                sdb.get_spectrogram(self.net, self.sta, self.loc, 'HHN')

    def test_wrong_options_forbidden(self):
        path = self._path()
        with SpectrogramDataBase(path, options=self.opts, mode='a') as sdb:
            pass
        opts = dict(self.opts)
        opts['freq_min'] = 2.
        with self.assertRaises(PermissionError):
            with SpectrogramDataBase(path, options=opts, mode='a'):
                pass
        # but allowed with force
        with SpectrogramDataBase(
                path, options=opts, mode='a', _force=True) as sdb:
            pass

    def test_double_write_warns(self):
        path = self._path()
        with SpectrogramDataBase(path, options=self.opts, mode='a') as sdb:
            sdb.add_spectrogram(
                self.A0, self.freqs, self.t0, self.net, self.sta, self.loc,
                self.cha)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                sdb.add_spectrogram(
                    self.A0, self.freqs, self.t0, self.net, self.sta,
                    self.loc, self.cha)
                self.assertEqual(len(w), 1)

    def test_shape_mismatch(self):
        path = self._path()
        with SpectrogramDataBase(path, options=self.opts, mode='a') as sdb:
            with self.assertRaises(ValueError):
                sdb.add_spectrogram(
                    self.A0, self.freqs, self.t0[:10], self.net, self.sta,
                    self.loc, self.cha)

    def test_available_channels(self):
        path = self._path()
        with SpectrogramDataBase(path, options=self.opts, mode='a') as sdb:
            sdb.add_spectrogram(
                self.A0, self.freqs, self.t0, self.net, self.sta, self.loc,
                self.cha)
            sdb.add_spectrogram(
                self.A0, self.freqs, self.t0, self.net, self.sta, self.loc,
                'HHN')
            self.assertEqual(
                sdb.get_available_channels(
                    'spectrogram', self.net, self.sta, self.loc),
                ['HHE', 'HHN'])


if __name__ == '__main__':
    unittest.main()
