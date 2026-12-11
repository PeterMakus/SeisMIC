'''
Tests for the core functions of the ambient noise spectroscopy.

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Friday, 5th December 2026 10:00:00 am
'''
import unittest

import numpy as np
from scipy.signal import get_window

from seismic.spectroscopy.spectra import (
    amplitude_spectrogram, cross_spectrogram, cross_spectrogram_from_spectra,
    split_spectrum, normalise_fluctuations, normalise_energy,
    spectral_stretch, _window_spectra, _amplitude_spectrogram_ref,
    _cross_spectrogram_ref, _average)


def ricker_wavelet(npts: int, fs: float, fc: float) -> np.ndarray:
    """
    Ricker wavelet with peak frequency fc in Hz (the source signal).
    """
    t = (np.arange(npts) - npts / 2) / fs
    tau2 = (np.pi * fc * t) ** 2
    return (1 - 2 * tau2) * np.exp(-tau2)


def spike_train(npts: int, seed: int = 1234) -> np.ndarray:
    """
    A random spike train with exponentially decaying amplitudes (model of
    a coda wavefield, see sec. 2.1 of Sens-Schoenfelder 2026, GJI).
    """
    rng = np.random.default_rng(seed)
    g = np.zeros(npts)
    idx = rng.integers(0, npts - 1, npts // 40)
    g[idx] = np.exp(-rng.integers(0, npts - 1, npts // 40) / (npts / 3))
    return g


def make_spectrum(
        data: np.ndarray, fs: float, method: str = 'butterworth',
        **kwargs) -> tuple:
    """Spectrum -> (A_f_norm (nf, 1), freqs, A_f, A_s)."""
    A, freqs, _ = amplitude_spectrogram(data, fs, len(data), 0, 1)
    A_s, A_f = split_spectrum(A, freqs, method=method, **kwargs)
    A_f_norm = normalise_fluctuations(A_f, A_s)
    return A_f_norm, freqs, A_f, A_s


class TestAmplitudeSpectrogram(unittest.TestCase):
    def setUp(self) -> None:
        self.fs = 20.
        self.win_len = 2048
        self.n = self.win_len * 10
        rng = np.random.default_rng(42)
        self.data = rng.standard_normal(self.n)

    def test_shapes(self):
        A, freqs, t = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1)
        self.assertEqual(A.shape[0], self.win_len // 2 + 1)
        # 10 non-overlapping window lengths -> 19 windows at 50% overlap
        self.assertEqual(A.shape[1], 19)
        self.assertEqual(len(freqs), self.win_len // 2 + 1)
        self.assertEqual(len(t), 19)
        np.testing.assert_allclose(freqs, np.fft.rfftfreq(self.win_len, 1/20))
        np.testing.assert_allclose(np.diff(freqs), self.fs/self.win_len)
        # first column starts at time zero
        self.assertEqual(t[0], 0)

    def test_matches_direct_fft(self):
        A, freqs, t = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1)
        expected = np.abs(np.fft.rfft(
            self.data[:self.win_len] * get_window('hann', self.win_len)))
        np.testing.assert_allclose(A[:, 0], expected, rtol=1e-10)

    def test_times(self):
        A, freqs, t = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1)
        np.testing.assert_allclose(
            np.diff(t), self.win_len / self.fs / 2)

    def test_navg(self):
        A1, freqs, t1 = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0, 1)
        A2, freqs2, t2 = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0, 2)
        expected = np.sqrt(
            (A1[:, 0] ** 2 + A1[:, 1] ** 2) / 2)
        np.testing.assert_allclose(A2[:, 0], expected, rtol=1e-10)
        self.assertEqual(len(t2), len(t1) // 2)
        np.testing.assert_array_equal(freqs, freqs2)

    def test_cross_self_equals_amplitude(self):
        A, freqs, t = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 3)
        Ax, freqs_x, t_x = cross_spectrogram(
            self.data, self.data, self.fs, self.win_len, 0.5, 3)
        np.testing.assert_allclose(A, Ax, rtol=1e-10)
        np.testing.assert_allclose(t, t_x)
        np.testing.assert_array_equal(freqs, freqs_x)

    def test_cross_spectrogram_formula(self):
        rng = np.random.default_rng(7)
        data2 = rng.standard_normal(self.n)
        A, freqs, t = cross_spectrogram(
            self.data, data2, self.fs, self.win_len, 0, 2)
        N = self.win_len
        w = get_window('hann', N)
        # group 1 (i.e., A[:, 1]) consists of windows 2 and 3
        U1 = [np.fft.rfft(self.data[k * N:(k + 1) * N] * w) for k in range(4)]
        U2 = [np.fft.rfft(data2[k * N:(k + 1) * N] * w) for k in range(4)]
        expected = np.sqrt(np.abs(np.mean(
            [U1[2] * np.conj(U2[2]), U1[3] * np.conj(U2[3])], axis=0)))
        np.testing.assert_allclose(A[:, 1], expected, rtol=1e-10)

    def test_navg_median(self):
        A1, _, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0, 1)
        A3, _, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0, 3, averaging='median')
        expected = np.sqrt(np.median(A1[:, :3] ** 2, axis=1))
        np.testing.assert_allclose(A3[:, 0], expected, rtol=1e-10)

    def test_median_robust_against_transient(self):
        # a large transient in one of five windows dominates the mean but
        # not the median
        data = self.data.copy()
        data[self.win_len + 100:self.win_len + 300] += 1e4
        A_ref, _, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0, 5)
        A_mean, _, _ = amplitude_spectrogram(
            data, self.fs, self.win_len, 0, 5, averaging='mean')
        A_med, _, _ = amplitude_spectrogram(
            data, self.fs, self.win_len, 0, 5, averaging='median')
        err_mean = np.median(np.abs(A_mean[:, 0] / A_ref[:, 0] - 1))
        err_med = np.median(np.abs(A_med[:, 0] / A_ref[:, 0] - 1))
        self.assertGreater(err_mean, 10)
        self.assertLess(err_med, 0.5)

    def test_cross_self_equals_amplitude_median(self):
        A, _, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 3, averaging='median')
        Ax, _, _ = cross_spectrogram(
            self.data, self.data, self.fs, self.win_len, 0.5, 3,
            averaging='median')
        np.testing.assert_allclose(A, Ax, rtol=1e-10)

    def test_cross_median_real_imag(self):
        rng = np.random.default_rng(7)
        data2 = rng.standard_normal(self.n)
        A, _, _ = cross_spectrogram(
            self.data, data2, self.fs, self.win_len, 0, 3,
            averaging='median')
        N = self.win_len
        w = get_window('hann', N)
        X = np.array([
            np.fft.rfft(self.data[k * N:(k + 1) * N] * w) * np.conj(
                np.fft.rfft(data2[k * N:(k + 1) * N] * w))
            for k in range(3)])
        expected = np.sqrt(np.abs(
            np.median(X.real, axis=0) + 1j * np.median(X.imag, axis=0)))
        np.testing.assert_allclose(A[:, 0], expected, rtol=1e-10)

    def test_unknown_averaging(self):
        with self.assertRaises(ValueError):
            amplitude_spectrogram(
                self.data, self.fs, self.win_len, 0, 2, averaging='mode')

    def test_amplitude_average_option(self):
        N = self.win_len
        w = get_window('hann', N)
        U = [np.abs(np.fft.rfft(self.data[k * N:(k + 1) * N] * w))
             for k in range(2)]
        A_pow, _, _ = amplitude_spectrogram(
            self.data, self.fs, N, 0, 2, amplitude_average='power')
        A_amp, _, _ = amplitude_spectrogram(
            self.data, self.fs, N, 0, 2, amplitude_average='amplitude')
        np.testing.assert_allclose(
            A_pow[:, 0], np.sqrt((U[0] ** 2 + U[1] ** 2) / 2), rtol=1e-10)
        np.testing.assert_allclose(
            A_amp[:, 0], (U[0] + U[1]) / 2, rtol=1e-10)
        # for n_avg == 1, power and amplitude averaging are identical
        A1p, _, _ = amplitude_spectrogram(
            self.data, self.fs, N, 0, 1, amplitude_average='power')
        A1a, _, _ = amplitude_spectrogram(
            self.data, self.fs, N, 0, 1, amplitude_average='amplitude')
        np.testing.assert_allclose(A1p, A1a, rtol=1e-10)

    def test_invalid_amplitude_average(self):
        with self.assertRaises(ValueError):
            amplitude_spectrogram(
                self.data, self.fs, self.win_len, 0, 2,
                amplitude_average='rms')

    def test_taper_option(self):
        N = self.win_len
        A, _, _ = amplitude_spectrogram(
            self.data, self.fs, N, 0, 1, taper=('tukey', 0.1))
        expected = np.abs(np.fft.rfft(
            self.data[:N] * get_window(('tukey', 0.1), N)))
        np.testing.assert_allclose(A[:, 0], expected, rtol=1e-10)

    def test_fmax_crop(self):
        A_full, freqs_full, t_full = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1)
        A, freqs, t = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1, fmax=3.)
        self.assertTrue(freqs[-1] <= 3.)
        self.assertEqual(A.shape[0], len(freqs))
        self.assertEqual(A.shape[1], A_full.shape[1])
        np.testing.assert_array_equal(t, t_full)
        np.testing.assert_allclose(
            A, A_full[:len(freqs)], rtol=1e-10)
        with self.assertRaises(ValueError):
            amplitude_spectrogram(
                self.data, self.fs, self.win_len, 0.5, 1, fmax=-1)

    def test_nfft_zero_padding(self):
        # zero padding interpolates the spectrum: the samples at the old
        # frequency bins are unchanged
        A0, f0, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1)
        A2, f2, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1, nfft=2 * self.win_len)
        self.assertEqual(len(f2), 2 * len(f0) - 1)
        np.testing.assert_allclose(f2[::2], f0, rtol=1e-12)
        np.testing.assert_allclose(A2[::2], A0, rtol=1e-6)
        with self.assertRaises(ValueError):
            amplitude_spectrogram(
                self.data, self.fs, self.win_len, 0.5, 1,
                nfft=self.win_len - 2)

    def test_workers_do_not_change_result(self):
        A1, _, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1, workers=1)
        A2, _, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1, workers=2)
        np.testing.assert_array_equal(A1, A2)

    def test_chunk_size_does_not_change_result(self):
        A1, _, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 3, chunk_size=1)
        A2, _, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 3, chunk_size=128)
        # batched FFTs of different sizes may round differently in the
        # last ULPs (pocketfft vectorises across rows on some platforms)
        np.testing.assert_allclose(A1, A2, rtol=1e-12, atol=0)

    def test_float32_output(self):
        A, _, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1, dtype=np.float32)
        self.assertEqual(A.dtype, np.float32)
        A64, _, _ = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, 1, dtype=np.float64)
        np.testing.assert_allclose(A, A64, rtol=1e-5)

    def test_regression_against_legacy_implementation(self):
        # the new sliding-window/scipy.fft path must reproduce the legacy
        # fancy-indexing/numpy.fft path
        for kw in ({}, {'n_avg': 4}, {'n_avg': 4, 'averaging': 'median'}):
            A_ref, freqs, t = _amplitude_spectrogram_ref(
                self.data, self.fs, self.win_len, 0.5, **kw)
            A64, freqs64, t64 = amplitude_spectrogram(
                self.data, self.fs, self.win_len, 0.5,
                dtype=np.float64, **kw)
            np.testing.assert_allclose(A64, A_ref, rtol=1e-10)
            np.testing.assert_array_equal(freqs, freqs64)
            np.testing.assert_allclose(t, t64, rtol=1e-12)
            # float32 (the production default of the Spectroscope)
            A32, _, _ = amplitude_spectrogram(
                self.data, self.fs, self.win_len, 0.5, dtype=np.float32,
                **kw)
            np.testing.assert_allclose(A32, A_ref, rtol=1e-4)

    def test_cross_regression_against_legacy_implementation(self):
        rng = np.random.default_rng(11)
        data2 = rng.standard_normal(self.n)
        A_ref, freqs, t = _cross_spectrogram_ref(
            self.data, data2, self.fs, self.win_len, 0.5, 3)
        A64, freqs64, t64 = cross_spectrogram(
            self.data, data2, self.fs, self.win_len, 0.5, 3,
            dtype=np.float64)
        np.testing.assert_allclose(A64, A_ref, rtol=1e-10)
        np.testing.assert_array_equal(freqs, freqs64)
        np.testing.assert_allclose(t, t64, rtol=1e-12)
        A32, _, _ = cross_spectrogram(
            self.data, data2, self.fs, self.win_len, 0.5, 3,
            dtype=np.float32)
        np.testing.assert_allclose(A32, A_ref, rtol=1e-4)

    def test_cross_from_spectra_matches(self):
        rng = np.random.default_rng(11)
        data2 = rng.standard_normal(self.n)
        A_ref, freqs, t = cross_spectrogram(
            self.data, data2, self.fs, self.win_len, 0.5, 2)
        U1, starts, freqs2 = _window_spectra(
            self.data, self.fs, self.win_len, 0.5)
        U2, _, _ = _window_spectra(data2, self.fs, self.win_len, 0.5)
        A = cross_spectrogram_from_spectra(U1, U2, n_avg=2)
        np.testing.assert_allclose(A.T, A_ref, rtol=1e-12)
        np.testing.assert_array_equal(freqs, freqs2)

    def test_cross_amplitude_average(self):
        rng = np.random.default_rng(11)
        data2 = rng.standard_normal(self.n)
        N = self.win_len
        w = get_window('hann', N)
        X = np.array([
            np.fft.rfft(self.data[k * N:(k + 1) * N] * w)
            * np.conj(np.fft.rfft(data2[k * N:(k + 1) * N] * w))
            for k in range(2)])
        A, _, _ = cross_spectrogram(
            self.data, data2, self.fs, N, 0, 2, amplitude_average='amplitude')
        np.testing.assert_allclose(
            A[:, 0], np.mean(np.abs(X), axis=0), rtol=1e-10)

    def test_cross_from_spectra_navg1(self):
        # the n_avg=1 shortcut gives the formula of the general path
        rng = np.random.default_rng(12)
        data2 = rng.standard_normal(self.n)
        U1, _, _ = _window_spectra(self.data, self.fs, self.win_len, 0.5)
        U2, _, _ = _window_spectra(data2, self.fs, self.win_len, 0.5)
        X = U1 * np.conj(U2)
        np.testing.assert_allclose(
            cross_spectrogram_from_spectra(U1, U2, n_avg=1),
            np.sqrt(np.abs(X)), rtol=1e-12)
        np.testing.assert_allclose(
            cross_spectrogram_from_spectra(
                U1, U2, n_avg=1, amplitude_average='amplitude'),
            np.abs(X), rtol=1e-12)

    def test_navg1_matches_power_path(self):
        # n_avg=1 skips the averaging; same result as sqrt(|U|**2)
        A, _, t = amplitude_spectrogram(
            self.data, self.fs, self.win_len, 0.5, averaging='median')
        U, starts, _ = _window_spectra(self.data, self.fs, self.win_len, 0.5)
        np.testing.assert_allclose(A, np.sqrt(np.abs(U) ** 2).T, rtol=1e-12)
        np.testing.assert_array_equal(t, starts / self.fs)

    def test_average_median_with_and_without_nans(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((5, 7))
        np.testing.assert_array_equal(
            _average(x, 1, 'median'), np.median(x, axis=1))
        x[1, 2] = np.nan
        x[4, :] = np.nan
        with np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            np.testing.assert_array_equal(
                _average(x, 1, 'median'), np.nanmedian(x, axis=1))
            xc = x + 1j * x[::-1]
            np.testing.assert_array_equal(
                _average(xc, 1, 'median'),
                np.nanmedian(xc.real, axis=1)
                + 1j * np.nanmedian(xc.imag, axis=1))

    def test_dv_float32_within_one_stretch_step(self):
        # the float32 production path changes the dv/v by much less than
        # one stretch step (same test case as TestSpectralStretch)
        eps = -0.01
        fs, dur = 100., 60.
        npts = int(fs * dur)
        t = np.arange(npts) / fs
        g = spike_train(npts)
        w = ricker_wavelet(int(1. * fs), fs, 4)
        u = np.convolve(g, w, mode='same')
        g_eps = np.interp(t * (1 + eps), t, g)
        u_eps = np.convolve(g_eps, w, mode='same')
        A_ref64, freqs, _, _ = make_spectrum(u, fs)
        A_eps64, _, _, _ = make_spectrum(u_eps, fs)
        ref32, _, _ = amplitude_spectrogram(
            u, fs, len(u), 0, 1, dtype=np.float32)
        eps32, _, _ = amplitude_spectrogram(
            u_eps, fs, len(u_eps), 0, 1, dtype=np.float32)
        A_s, A_f = split_spectrum(ref32, freqs, 'butterworth', smooth=1.)
        ref32 = normalise_fluctuations(A_f, A_s)
        A_s, A_f = split_spectrum(eps32, freqs, 'butterworth', smooth=1.)
        eps32 = normalise_fluctuations(A_f, A_s)
        dv64 = spectral_stretch(
            A_eps64, freqs, A_ref64[:, 0], freq_min=1.5, freq_max=5.,
            stretch_range=0.03, stretch_steps=1001)
        dv32 = spectral_stretch(
            eps32, freqs, ref32[:, 0], freq_min=1.5, freq_max=5.,
            stretch_range=0.03, stretch_steps=1001)
        step = 2 * 0.03 / 1000
        self.assertLess(abs(dv32['value'] - dv64['value']), step)

    def test_too_short_data(self):
        A, freqs, t = amplitude_spectrogram(
            self.data[:10], self.fs, self.win_len, 0.5, 1)
        self.assertEqual(A.shape[1], 0)
        self.assertEqual(len(t), 0)


class TestSplitSpectrum(unittest.TestCase):
    def setUp(self) -> None:
        freqs = np.fft.rfftfreq(2048, 1 / 20)
        rng = np.random.default_rng(1)
        A = rng.standard_normal((len(freqs), 4))
        # add a smooth component
        A += 10 * np.exp(-((freqs - 4)[:, None] / 2) ** 2)
        self.A = A
        self.freqs = freqs

    def test_complement_butterworth(self):
        A_s, A_f = split_spectrum(self.A, self.freqs, 'butterworth')
        self.assertEqual(A_s.shape, self.A.shape)
        self.assertEqual(A_f.shape, self.A.shape)
        np.testing.assert_allclose(A_s + A_f, self.A, rtol=1e-10, atol=1e-10)

    def test_complement_gaussian(self):
        A_s, A_f = split_spectrum(self.A, self.freqs, 'gaussian', width=0.5)
        np.testing.assert_allclose(A_s + A_f, self.A, rtol=1e-10, atol=1e-10)

    def test_complement_moving_average(self):
        A_s, A_f = split_spectrum(
            self.A, self.freqs, 'moving_average', width=1.)
        np.testing.assert_allclose(A_s + A_f, self.A, rtol=1e-10, atol=1e-10)

    def test_smooth_part_is_smooth(self):
        # A_s must be smoother than A: high-quefrency power of A_s is
        # much smaller than that of A
        A_s, _ = split_spectrum(self.A, self.freqs, 'butterworth', smooth=1.)
        # rough measure: variance of the difference of neighbouring samples
        self.assertLess(
            np.std(np.diff(A_s, axis=0)), np.std(np.diff(self.A, axis=0)))

    def test_default_is_gaussian(self):
        A_s, A_f = split_spectrum(self.A, self.freqs)
        A_s_g, _ = split_spectrum(self.A, self.freqs, 'gaussian')
        np.testing.assert_array_equal(A_s, A_s_g)

    def test_derived_width_half_amplitude_at_cutoff(self):
        # a spectral ripple at the quefrency q = smooth is attenuated to
        # half its amplitude by the smoothing kernel with the derived width
        freqs = np.fft.rfftfreq(2 ** 14, 1 / 20)
        q = 1.0
        A = 2 + np.cos(2 * np.pi * q * freqs)
        mid = slice(len(freqs) // 4, 3 * len(freqs) // 4)
        for method in ('gaussian', 'moving_average', 'butterworth'):
            A_s, _ = split_spectrum(A, freqs, method, smooth=q)
            ripple = (A_s[mid].max() - A_s[mid].min()) / 2
            self.assertAlmostEqual(ripple, 0.5, delta=0.03, msg=method)

    def test_gaussian_smooth_part_positive(self):
        # unlike butterworth, a gaussian never gives a negative A_s for a
        # positive spectrum with a large dynamic range
        A = np.exp(-self.freqs / 0.2) * 1e6 + 1
        A_s, _ = split_spectrum(A, self.freqs, 'gaussian')
        self.assertTrue(np.all(A_s > 0))

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            split_spectrum(self.A, self.freqs, 'hanning')

    def test_invalid_cutoff(self):
        # a quefrency cut-off below the frequency spacing is not resolvable
        with self.assertRaises(ValueError):
            split_spectrum(self.A, self.freqs, 'butterworth', smooth=1e-4)


class TestSplitSpectrumBandpass(unittest.TestCase):
    def setUp(self) -> None:
        # quefrency Nyquist: 1 / (2 * df) = 51.2 s; minimum resolvable
        # quefrency: 1 / (freqs[-1] - freqs[0]) ~ 0.1 s
        freqs = np.fft.rfftfreq(2048, 1 / 20)
        self.freqs = freqs
        # two ripples: one inside the band (q = 10 s), one outside
        # (q = 2 s, below the lower band edge)
        self.A = 5 + (
            np.cos(2 * np.pi * 10. * freqs)[:, None]
            + np.cos(2 * np.pi * 2. * freqs)[:, None])

    def test_complement(self):
        A_s, A_f = split_spectrum(self.A, self.freqs, 'bandpass', band=(4, 49))
        self.assertEqual(A_s.shape, self.A.shape)
        self.assertEqual(A_f.shape, self.A.shape)
        np.testing.assert_allclose(A_s + A_f, self.A, rtol=1e-10, atol=1e-10)

    def test_selects_quefrencies(self):
        # the fluctuating part keeps the ripple inside the quefrency band
        # (q = 10 s) and suppresses the one below the band edge (q = 2 s)
        # and the constant. Both ripples extend over the whole frequency
        # axis, so compare A_f with the in-band ripple away from the edges
        # (filter edge effects).
        _, A_f = split_spectrum(self.A, self.freqs, 'bandpass', band=(4, 49))
        inner = (self.freqs > 1.) & (self.freqs < self.freqs[-1] - 1.)
        expected = np.cos(2 * np.pi * 10. * self.freqs)[inner]
        resid = A_f[inner, 0] - expected
        # the in-band ripple passes almost unchanged ...
        self.assertGreater(np.corrcoef(A_f[inner, 0], expected)[0, 1], 0.99)
        # ... and the out-of-band ripple (amplitude 1) is suppressed
        self.assertLess(abs(resid).max(), 0.1)

    def test_order(self):
        # order 3 (as in CorrBulk.filter) is accepted
        A_s, A_f = split_spectrum(
            self.A, self.freqs, 'bandpass', band=(4, 49), order=3)
        np.testing.assert_allclose(A_s + A_f, self.A, rtol=1e-10, atol=1e-10)

    def test_invalid_band(self):
        with self.assertRaises(ValueError):
            split_spectrum(self.A, self.freqs, 'bandpass')
        with self.assertRaises(ValueError):
            split_spectrum(self.A, self.freqs, 'bandpass', band=(4, 100))
        with self.assertRaises(ValueError):
            split_spectrum(self.A, self.freqs, 'bandpass', band=(1e-3, 49))


class TestNormaliseEnergy(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(3)
        self.freqs = np.fft.rfftfreq(256, 1 / 20)
        self.A = rng.standard_normal((len(self.freqs), 10))
        self.band = (2., 5.)

    def test_formula(self):
        out = normalise_energy(self.A, self.freqs, band=self.band)
        sel = (self.freqs >= self.band[0]) & (self.freqs <= self.band[1])
        expected = self.A / np.sqrt(
            np.mean(self.A[sel] ** 2, axis=0))[None, :]
        np.testing.assert_allclose(out, expected, rtol=1e-10)

    def test_band_is_selective(self):
        # values outside of the band do not change the normalisation
        A = self.A.copy()
        A[:10] *= 1e6
        out1 = normalise_energy(self.A, self.freqs, band=self.band)
        out2 = normalise_energy(A, self.freqs, band=self.band)
        sel = (self.freqs >= self.band[0]) & (self.freqs <= self.band[1])
        np.testing.assert_allclose(out1[sel], out2[sel], rtol=1e-10)

    def test_default_band_is_full_axis(self):
        out = normalise_energy(self.A, self.freqs)
        expected = self.A / np.sqrt(np.mean(self.A ** 2, axis=0))[None, :]
        np.testing.assert_allclose(out, expected, rtol=1e-10)

    def test_no_nans(self):
        A = self.A.copy()
        A[:, 0] = 0  # zero column: rms = 0
        out = normalise_energy(A, self.freqs, band=self.band)
        self.assertFalse(np.any(np.isnan(out)))
        self.assertFalse(np.any(np.isinf(out)))
        self.assertTrue(np.all(out[:, 0] == 0))

    def test_invalid_band(self):
        with self.assertRaises(ValueError):
            normalise_energy(self.A, self.freqs, band=(100., 200.))


class TestNormaliseFluctuations(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(3)
        self.A_f = rng.standard_normal((64, 10))
        self.A_s = rng.standard_normal((64, 10)) + 5
        self.A_s_ref = rng.standard_normal(64) + 5

    def test_formula(self):
        A_f_norm = normalise_fluctuations(
            self.A_f, self.A_s, A_s_ref=self.A_s_ref)
        expected = self.A_f * np.sqrt(
            self.A_s * self.A_s_ref[:, None]) / self.A_s
        np.testing.assert_allclose(A_f_norm, expected, rtol=1e-10)

    def test_default_ref_is_temporal_mean(self):
        A_f_norm = normalise_fluctuations(self.A_f, self.A_s)
        expected = self.A_f * np.sqrt(
            self.A_s * np.nanmean(self.A_s, axis=1)[:, None]) / self.A_s
        np.testing.assert_allclose(A_f_norm, expected, rtol=1e-10)

    def test_no_nans(self):
        A_s = self.A_s.copy()
        A_s[0, :] = 0  # zero smooth part
        A_f_norm = normalise_fluctuations(self.A_f, A_s)
        self.assertFalse(np.any(np.isnan(A_f_norm)))
        self.assertFalse(np.any(np.isinf(A_f_norm)))


class TestSpectralStretch(unittest.TestCase):
    fs = 100.
    dur = 60.
    eps = -0.01  # relative velocity change

    def _spectra(self):
        npts = int(self.fs * self.dur)
        t = np.arange(npts) / self.fs
        g = spike_train(npts)
        # ricker wavelet (source signal)
        w = ricker_wavelet(int(1. * self.fs), self.fs, 4)
        u = np.convolve(g, w, mode='same')
        # stretched version of the spike train: dv/v = eps
        g_eps = np.interp(t * (1 + self.eps), t, g)
        u_eps = np.convolve(g_eps, w, mode='same')
        A_ref, freqs, _, _ = make_spectrum(u, self.fs)
        A_eps, _, _, _ = make_spectrum(u_eps, self.fs)
        return A_ref[:, 0], A_eps, freqs

    def test_velocity_change_recovered(self):
        ref, A_eps, freqs = self._spectra()
        dv = spectral_stretch(
            A_eps, freqs, ref, freq_min=1.5, freq_max=5.,
            stretch_range=0.03, stretch_steps=1001)
        step = 2 * 0.03 / 1000
        # the dv/v has to be recovered within a few stretch steps with the
        # correct sign (stored value = -dv/v = -eps)
        self.assertAlmostEqual(dv['value'], -self.eps, delta=5 * step)
        self.assertGreater(dv['corr'], 0.8)

    def test_stretch_axis_ascending(self):
        # second_axis ascends like in the time-domain methods (otherwise
        # DV.plot shows the dv/v axis upside down) and the similarity
        # matrix peaks at the stored value
        ref, A_eps, freqs = self._spectra()
        dv = spectral_stretch(
            A_eps, freqs, ref, freq_min=1.5, freq_max=5.,
            stretch_range=0.03, stretch_steps=1001)
        axis = np.asarray(dv['second_axis'])
        self.assertTrue(np.all(np.diff(axis) > 0))
        sim_mat = np.atleast_2d(dv['sim_mat'])
        self.assertAlmostEqual(
            axis[np.argmax(sim_mat[0])], float(np.ravel(dv['value'])[0]))

    def test_multi_reference(self):
        ref, A_eps, freqs = self._spectra()
        # multi_ref_vchange_and_align needs more than one time step:
        # the first column is the unperturbed, the second the perturbed
        # spectrum
        mat = np.hstack([ref[:, None], A_eps])
        dv = spectral_stretch(
            mat, freqs, np.vstack([ref, ref]), freq_min=1.5, freq_max=5.,
            stretch_range=0.03, stretch_steps=1001)
        step = 2 * 0.03 / 1000
        value = np.ravel(dv['value'])
        self.assertAlmostEqual(value[1] - value[0], -self.eps, delta=5 * step)

    def test_source_change_ignored(self):
        npts = int(self.fs * self.dur)
        g = spike_train(npts)
        w = ricker_wavelet(int(1. * self.fs), self.fs, 4)
        # source with 50% lower frequency content
        w2 = ricker_wavelet(int(2. * self.fs), self.fs, 2)
        u = np.convolve(g, w, mode='same')
        u2 = np.convolve(g, w2, mode='same')
        A_ref, freqs, _, _ = make_spectrum(u, self.fs)
        A_2, _, _, _ = make_spectrum(u2, self.fs)
        dv = spectral_stretch(
            A_2, freqs, A_ref[:, 0], freq_min=1.5, freq_max=5.,
            stretch_range=0.03, stretch_steps=1001)
        # the source change does not shift the fluctuating part of the
        # spectrum
        self.assertAlmostEqual(dv['value'], 0, delta=0.005)
        self.assertGreater(dv['corr'], 0.6)

    def test_noise(self):
        fs = 100.
        win = 20.
        n_win = 10
        n_avg = 5
        npts = int(win * fs)
        t = np.arange(npts) / fs
        g = spike_train(npts)
        g_eps = np.interp(t * (1 + self.eps), t, g)
        w = ricker_wavelet(int(1. * fs), fs, 4)
        rng = np.random.default_rng(99)
        # reference period: n_win realisations of noise convolved with g
        # perturbed period: n_win realisations of noise convolved with g_eps
        sig = []
        for gg in (g, g_eps):
            for _ in range(n_win):
                # white noise convolved with the Green's function g
                # (and the source wavelet)
                noise = rng.standard_normal(2 * npts)
                u = np.convolve(np.convolve(noise, gg)[npts:2 * npts], w,
                                mode='same')
                sig.append(u)
        data = np.hstack(sig)
        A, freqs, _ = amplitude_spectrogram(
            data, fs, npts, 0, n_avg)  # power average over n_avg windows
        A_s, A_f = split_spectrum(A, freqs, 'butterworth', smooth=1.)
        A_f_norm = normalise_fluctuations(A_f, A_s)
        n_col = n_win // n_avg
        ref = np.nanmean(A_f_norm[:, :n_col], axis=1)
        dv = spectral_stretch(
            A_f_norm, freqs, ref, freq_min=1.5, freq_max=5.,
            stretch_range=0.03, stretch_steps=1001)
        value = np.atleast_1d(dv['value'])
        self.assertEqual(len(value), 2 * n_col)
        # the perturbed period shows the velocity change with the
        # correct sign
        self.assertGreater(np.nanmean(value[n_col:]), 0)
        self.assertAlmostEqual(
            np.nanmean(value[n_col:]), -self.eps, delta=0.003)
        # the reference period does not
        self.assertAlmostEqual(np.nanmean(value[:n_col]), 0, delta=0.002)

    def test_invalid_axis(self):
        ref, A_eps, freqs = self._spectra()
        with self.assertRaises(ValueError):
            spectral_stretch(A_eps, freqs + 1, ref)
        with self.assertRaises(ValueError):
            spectral_stretch(A_eps, freqs, ref, freq_min=5, freq_max=1.5)


if __name__ == '__main__':
    unittest.main()
