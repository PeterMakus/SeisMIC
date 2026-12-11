'''
Ambient noise spectroscopy: computation of amplitude and cross-spectrograms
and the estimation of velocity changes from the fluctuating part of the
spectrum.

Implements the method of Sens-Schoenfelder (2026, GJI 247, ggag333,
"Ambient noise spectroscopy for efficient monitoring of unbiased seismic
velocity changes").

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Friday, 5th December 2026 10:00:00 am
'''
from typing import Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft as sp_rfft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt, get_window

from seismic.monitor.stretch_mod import (
    time_stretch_estimate, multi_ref_vchange_and_align)

#: Default number of short-time windows that are tapered, padded, and
#: transformed per chunk (bounds the memory footprint of the intermediate
#: window matrix).
DEFAULT_CHUNK_SIZE = 128


def _window_indices(
        npts: int, win_len: int, overlap: float) -> Tuple[np.ndarray, int]:
    """
    Returns the starting indices of all windows and the step between
    consecutive windows.
    """
    if win_len < 2:
        raise ValueError('win_len must be at least 2 samples.')
    if not 0 <= overlap < 1:
        raise ValueError('overlap must be in [0, 1).')
    step = int(round(win_len * (1 - overlap)))
    step = max(step, 1)
    if npts < win_len:
        return np.array([], dtype=int), step
    return np.arange(0, npts - win_len + 1, step), step


def _spectrogram_windows(
    data: np.ndarray, win_len: int, overlap: float,
        taper: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cuts `data` into overlapping, tapered windows.

    This is the legacy implementation based on fancy indexing (i.e., it
    materialises a full copy of all windows). It is kept as the reference
    for regression tests and benchmarks; the production path is
    :func:`_window_spectra`.

    :param data: 1D data array. May contain NaNs (e.g., from masked gaps).
    :type data: np.ndarray
    :param win_len: Window length in samples.
    :type win_len: int
    :param overlap: Fraction of overlap between consecutive windows.
    :type overlap: float
    :param taper: Taper of the length `win_len`.
    :type taper: np.ndarray
    :return: Windows of shape (n_win, win_len) and their start indices.
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    starts, _ = _window_indices(len(data), win_len, overlap)
    if not len(starts):
        return np.empty((0, win_len), dtype=complex), starts
    idx = starts[:, None] + np.arange(win_len)[None, :]
    wins = data[idx].astype(float) * taper[None, :]
    return wins, starts


def _resolve_taper(
        taper, win_len: int, dtype: np.dtype) -> np.ndarray:
    """
    Resolves the ``taper`` argument into a concrete window of the length
    ``win_len``.

    :param taper: A window name accepted by
        :func:`scipy.signal.get_window` (e.g., ``'hann'``) or a tuple/list
        such as ``('tukey', 0.1)`` (a cosine taper over 5 % of the window
        at each end).
    :param win_len: Window length in samples.
    :param dtype: Data type of the returned window.
    """
    if taper is None:
        taper = 'hann'
    if isinstance(taper, list):
        taper = tuple(taper)
    return np.asarray(get_window(taper, win_len), dtype=dtype)


def _frequency_axis(nfft: int, fs: float, fmax: Optional[float]) -> np.ndarray:
    """
    The (linear) frequency axis of the real FFT, optionally cropped to the
    frequencies below ``fmax``.
    """
    freqs = np.fft.rfftfreq(int(nfft), d=1 / fs)
    if fmax is None:
        return freqs
    if fmax <= 0:
        raise ValueError('fmax must be a positive frequency in Hz.')
    nf = int(np.searchsorted(freqs, float(fmax), side='right'))
    if nf < 2:
        raise ValueError(
            f'fmax={fmax} Hz is below the frequency resolution '
            f'({freqs[1]} Hz) of the spectrogram.')
    return freqs[:nf]


def _window_spectra(
        data: np.ndarray, fs: float, win_len: int, overlap: float,
        taper='hann', nfft: Optional[int] = None, fmax: Optional[float] = None,
        workers: int = -1, dtype=np.float64,
        chunk_size: int = DEFAULT_CHUNK_SIZE) -> Tuple[
            np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the (not yet averaged) spectra of all short-time windows.

    The windows are generated with
    :func:`numpy.lib.stride_tricks.sliding_window_view` (a strided view, no
    copy), tapered and transformed in chunks of ``chunk_size`` windows so
    that the peak memory stays bounded, and transformed with
    :func:`scipy.fft.rfft`, which computes natively in single precision for
    a ``float32`` input (like the correlation machinery of SeisMIC).

    :param data: 1D data array. May contain NaNs (e.g., from masked gaps).
    :param fs: Sampling rate in Hz.
    :param win_len: Window length in samples.
    :param overlap: Fraction of overlap between consecutive windows.
    :param taper: Window definition for :func:`scipy.signal.get_window`
        (e.g., ``'hann'`` or ``('tukey', 0.1)``), defaults to 'hann'.
    :param nfft: Length of the FFT in samples. If larger than ``win_len``,
        the windows are zero padded (note that this changes the frequency
        spacing ``df`` and the Nyquist quefrency), defaults to None (i.e.,
        ``win_len``).
    :param fmax: If given, crop the spectra to the frequencies below
        ``fmax`` in Hz (saves memory and disk space), defaults to None.
    :param workers: Number of parallel workers for the FFT, defaults to -1
        (all cores).
    :param dtype: Data type of the FFT input. ``np.float32`` produces a
        complex64 output (half the memory and roughly twice the speed of
        float64), defaults to np.float64.
    :param chunk_size: Number of windows per taper/FFT chunk, defaults to
        128. Does not affect the result, only the memory footprint.
    :return: The complex window spectra ``U`` of the shape (n_win, nf), the
        start sample of each window, and the (possibly cropped) frequency
        axis in Hz.
    """
    nfft = int(nfft) if nfft else int(win_len)
    if nfft < win_len:
        raise ValueError(
            f'The FFT length nfft={nfft} must not be smaller than the '
            f'window length ({win_len} samples).')
    freqs = _frequency_axis(nfft, fs, fmax)
    nf = len(freqs)
    starts, step = _window_indices(len(data), win_len, overlap)
    out_dtype = np.result_type(np.dtype(dtype), np.complex64)
    if not len(starts):
        return np.empty((0, nf), dtype=out_dtype), starts, freqs
    win_taper = _resolve_taper(taper, win_len, dtype)
    d = np.asarray(data, dtype=dtype)
    # strided view on all windows -- no copy is made
    W = sliding_window_view(d, win_len)[::step]
    U = np.empty((len(starts), nf), dtype=out_dtype)
    chunk_size = max(int(chunk_size), 1)
    for i0 in range(0, len(starts), chunk_size):
        i1 = min(i0 + chunk_size, len(starts))
        # the taper multiplication materialises only this chunk
        U[i0:i1] = sp_rfft(
            W[i0:i1] * win_taper, n=nfft, axis=1, workers=workers)[:, :nf]
    return U, starts, freqs


def _average(x: np.ndarray, axis: int, averaging: str) -> np.ndarray:
    """
    Averages ``x`` along ``axis`` with the mean or the median, ignoring
    NaNs. For complex input, the median is taken of the real and the
    imaginary part separately.
    """
    if averaging == 'mean':
        return np.nanmean(x, axis=axis)
    elif averaging == 'median':
        # np.median is about twice as fast as np.nanmedian and gives the
        # same result if there are no NaNs (the check is cheap)
        med = np.nanmedian if np.isnan(x).any() else np.median
        if np.iscomplexobj(x):
            return med(x.real, axis=axis) + 1j * med(x.imag, axis=axis)
        return med(x, axis=axis)
    raise ValueError(
        f"averaging='{averaging}' is unknown. Use 'mean' or 'median'.")


def amplitude_spectrogram(
    data: np.ndarray, fs: float, win_len: int = 2048, overlap: float = 0.5,
        n_avg: int = 1, averaging: str = 'mean',
        amplitude_average: str = 'power', taper='hann',
        nfft: Optional[int] = None, fmax: Optional[float] = None,
        workers: int = -1, dtype=np.float64,
        chunk_size: int = DEFAULT_CHUNK_SIZE) -> Tuple[
            np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the amplitude spectrogram of a time series following
    Sens-Schoenfelder (2026, GJI 247, ggag333).

    The data are cut into short, tapered windows and transformed into the
    frequency domain via the real FFT on a LINEAR frequency axis. For
    ``n_avg`` > 1, the spectra of ``n_avg`` consecutive windows are
    averaged before the modulus is taken. The result is one column of
    the spectrogram per group of ``n_avg`` windows.

    .. note::

        Windows containing NaNs (e.g., data gaps) will produce NaN columns.

    :param data: The time series. 1D array.
    :type data: np.ndarray
    :param fs: Sampling rate of the data in Hz.
    :type fs: float
    :param win_len: Length of the short-time windows in samples,
        defaults to 2048.
    :type win_len: int, optional
    :param overlap: Fraction of overlap between consecutive windows,
        defaults to 0.5.
    :type overlap: float, optional
    :param n_avg: Number of consecutive windows over which the spectra are
        averaged, defaults to 1.
    :type n_avg: int, optional
    :param averaging: How the spectra of the ``n_avg`` windows are
        averaged: ``'mean'`` or ``'median'``. The median is robust against
        transients (e.g., earthquakes) in single windows,
        defaults to 'mean'.
    :type averaging: str, optional
    :param amplitude_average: What is averaged over the ``n_avg`` windows:
        the ``'power'`` spectra (then averaged with ``averaging`` and the
        square root is taken) or the ``'amplitude'`` spectra (then averaged
        with ``averaging``; no square root). For ``n_avg`` = 1 both are
        identical, defaults to 'power'.
    :type amplitude_average: str, optional
    :param taper: Window for the short-time spectra; anything accepted by
        :func:`scipy.signal.get_window` (e.g., ``'hann'`` or a tuple such
        as ``('tukey', 0.1)`` for a cosine taper over 5 % of the window at
        each end), defaults to 'hann'.
    :type taper: str or tuple, optional
    :param nfft: Length of the FFT in samples. If larger than ``win_len``,
        the windows are zero padded (this changes the frequency spacing
        ``df`` and the quefrency Nyquist), defaults to None (i.e.,
        ``win_len``).
    :type nfft: int, optional
    :param fmax: If given, crop the spectrogram to the frequencies below
        ``fmax`` in Hz (saves memory and disk space), defaults to None.
    :type fmax: float, optional
    :param workers: Number of parallel workers for the FFT, defaults to -1
        (all cores).
    :type workers: int, optional
    :param dtype: Data type of the FFT input. ``np.float32`` produces a
        complex64 output (half the memory, roughly twice the speed); the
        dv/v changes by much less than one stretch step, defaults to
        np.float64.
    :type dtype: np.dtype, optional
    :param chunk_size: Number of windows per taper/FFT chunk. Does not
        affect the result, only the memory footprint, defaults to 128.
    :type chunk_size: int, optional
    :return: The amplitude spectrogram of the shape (nf, n_times), the
            (possibly cropped) frequency axis in Hz, and the start time of
            each column in seconds relative to the start of ``data``.
    :rtype: Tuple[np.ndarray, np.ndarray, np.ndarray]
    """
    if n_avg < 1:
        raise ValueError('n_avg must be a positive integer.')
    if amplitude_average not in ('power', 'amplitude'):
        raise ValueError(
            f"amplitude_average='{amplitude_average}' is unknown. Use "
            "'power' or 'amplitude'.")
    nfft = int(nfft) if nfft else int(win_len)
    freqs = _frequency_axis(nfft, fs, fmax)
    if not len(data):
        return np.empty((len(freqs), 0)), freqs, np.array([])
    U, starts, freqs = _window_spectra(
        data, fs, win_len, overlap, taper=taper, nfft=nfft, fmax=fmax,
        workers=workers, dtype=dtype, chunk_size=chunk_size)
    if not len(starts):
        return np.empty((len(freqs), 0)), freqs, np.array([])
    if n_avg == 1:
        # nothing to average; sqrt(|U|**2) == |U|
        return np.abs(U).T, freqs, starts / fs
    # group consecutive windows
    n_groups = len(starts) // n_avg
    U = U[:n_groups * n_avg].reshape(n_groups, n_avg, U.shape[1])
    if amplitude_average == 'power':
        # average power, then sqrt
        A = np.sqrt(_average(np.abs(U) ** 2, 1, averaging))  # (n_groups, nf)
    else:
        # average amplitudes directly
        A = _average(np.abs(U), 1, averaging)
    times = starts[:n_groups * n_avg:n_avg] / fs
    return A.T, freqs, times


def cross_spectrogram(
    data1: np.ndarray, data2: np.ndarray, fs: float, win_len: int = 2048,
        overlap: float = 0.5, n_avg: int = 1, averaging: str = 'mean',
        amplitude_average: str = 'power', taper='hann',
        nfft: Optional[int] = None, fmax: Optional[float] = None,
        workers: int = -1, dtype=np.float64,
        chunk_size: int = DEFAULT_CHUNK_SIZE) -> Tuple[
            np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the cross-spectrogram of two time series recorded at the same
    station (eq. 16 in Sens-Schoenfelder, 2026, GJI 247, ggag333).

    The complex cross-spectrum ``u1(f) * conj(u2(f))`` is averaged over
    ``n_avg`` windows before the modulus is taken. With the default
    ``amplitude_average='power'``, the amplitude is defined as
    ``sqrt(|mean(u1(f) * conj(u2(f)))|)``; with ``'amplitude'``, the
    moduli of the cross-spectra are averaged directly.

    .. note::

        The cross-spectrogram of a channel with itself is identical to its
        amplitude spectrogram.

    .. note::

        For ``combinations='same_station'``, each channel's window spectra
        should be computed once with :func:`_window_spectra` and the
        cross-spectra formed with
        :func:`cross_spectrogram_from_spectra` (this function recomputes
        the FFTs of both channels for every pair).

    :param data1: First time series. 1D array. Must have the same length
        and sampling rate as ``data2``.
    :type data1: np.ndarray
    :param data2: Second time series. 1D array.
    :type data2: np.ndarray
    :param fs: Sampling rate of the data in Hz.
    :type fs: float
    :param win_len: Length of the short-time windows in samples,
        defaults to 2048.
    :type win_len: int, optional
    :param overlap: Fraction of overlap between consecutive windows,
        defaults to 0.5.
    :type overlap: float, optional
    :param n_avg: Number of consecutive windows over which the complex
        cross-spectrum is averaged, defaults to 1.
    :type n_avg: int, optional
    :param averaging: How the complex cross-spectra of the ``n_avg``
        windows are averaged: ``'mean'`` or ``'median'``. For the median,
        real and imaginary parts are averaged separately,
        defaults to 'mean'.
    :type averaging: str, optional
    :param amplitude_average: Average the complex cross-spectra
        (``'power'``; then the modulus of the average is taken) or their
        moduli (``'amplitude'``), defaults to 'power'.
    :type amplitude_average: str, optional
    :param taper: Window for the short-time spectra; anything accepted by
        :func:`scipy.signal.get_window`, defaults to 'hann'.
    :type taper: str or tuple, optional
    :param nfft: Length of the FFT in samples. If larger than ``win_len``,
        the windows are zero padded (this changes the frequency spacing
        ``df`` and the quefrency Nyquist), defaults to None (i.e.,
        ``win_len``).
    :type nfft: int, optional
    :param fmax: If given, crop the spectrogram to the frequencies below
        ``fmax`` in Hz, defaults to None.
    :type fmax: float, optional
    :param workers: Number of parallel workers for the FFT, defaults to -1
        (all cores).
    :type workers: int, optional
    :param dtype: Data type of the FFT input, defaults to np.float64.
    :type dtype: np.dtype, optional
    :param chunk_size: Number of windows per taper/FFT chunk, defaults to
        128.
    :type chunk_size: int, optional
    :return: The cross-spectrogram of the shape (nf, n_times), the
            (possibly cropped) frequency axis in Hz, and the start time of
            each column in seconds relative to the start of ``data1``.
    :rtype: Tuple[np.ndarray, np.ndarray, np.ndarray]
    """
    if len(data1) != len(data2):
        raise ValueError('data1 and data2 must have the same length.')
    if n_avg < 1:
        raise ValueError('n_avg must be a positive integer.')
    if amplitude_average not in ('power', 'amplitude'):
        raise ValueError(
            f"amplitude_average='{amplitude_average}' is unknown. Use "
            "'power' or 'amplitude'.")
    nfft = int(nfft) if nfft else int(win_len)
    freqs = _frequency_axis(nfft, fs, fmax)
    if not len(data1):
        return np.empty((len(freqs), 0)), freqs, np.array([])
    U1, starts, freqs = _window_spectra(
        data1, fs, win_len, overlap, taper=taper, nfft=nfft, fmax=fmax,
        workers=workers, dtype=dtype, chunk_size=chunk_size)
    if not len(starts):
        return np.empty((len(freqs), 0)), freqs, np.array([])
    U2, _, _ = _window_spectra(
        data2, fs, win_len, overlap, taper=taper, nfft=nfft, fmax=fmax,
        workers=workers, dtype=dtype, chunk_size=chunk_size)
    A = cross_spectrogram_from_spectra(
        U1, U2, n_avg=n_avg, averaging=averaging,
        amplitude_average=amplitude_average)
    times = starts[:len(starts) // n_avg * n_avg:n_avg] / fs
    return A.T, freqs, times


def cross_spectrogram_from_spectra(
    U1: np.ndarray, U2: np.ndarray, n_avg: int = 1, averaging: str = 'mean',
        amplitude_average: str = 'power') -> np.ndarray:
    """
    Computes the cross-spectrogram from the (already computed) window
    spectra of two channels (eq. 16 in Sens-Schoenfelder, 2026, GJI 247,
    ggag333). Used to avoid recomputing the FFTs of both channels for
    every channel pair (see :func:`cross_spectrogram`).

    :param U1: Window spectra of the first channel. Complex array of the
        shape (n_win, nf).
    :param U2: Window spectra of the second channel. Same shape as ``U1``.
    :param n_avg: Number of consecutive windows over which the complex
        cross-spectrum is averaged, defaults to 1.
    :param averaging: ``'mean'`` or ``'median'`` (of the real and imaginary
        parts separately), defaults to 'mean'.
    :param amplitude_average: Average the complex cross-spectra
        (``'power'``; the result is ``sqrt(|mean(u1 * conj(u2))|)``) or
        their moduli (``'amplitude'``; the result is
        ``mean(|u1 * conj(u2)|)``), defaults to 'power'.
    :return: The cross-spectrogram of the shape (n_groups, nf).
    :rtype: np.ndarray
    """
    if U1.shape != U2.shape:
        raise ValueError('U1 and U2 must have the same shape.')
    if n_avg < 1:
        raise ValueError('n_avg must be a positive integer.')
    if amplitude_average not in ('power', 'amplitude'):
        raise ValueError(
            f"amplitude_average='{amplitude_average}' is unknown. Use "
            "'power' or 'amplitude'.")
    if n_avg == 1:
        # nothing to average
        X = np.abs(U1 * np.conj(U2))
        return np.sqrt(X) if amplitude_average == 'power' else X
    n_groups = len(U1) // n_avg
    X = (U1[:n_groups * n_avg] * np.conj(
        U2[:n_groups * n_avg])).reshape(n_groups, n_avg, U1.shape[1])
    if amplitude_average == 'power':
        return np.sqrt(np.abs(_average(X, 1, averaging)))
    return _average(np.abs(X), 1, averaging)


def _amplitude_spectrogram_ref(
    data: np.ndarray, fs: float, win_len: int = 2048, overlap: float = 0.5,
        n_avg: int = 1, averaging: str = 'mean') -> Tuple[
            np.ndarray, np.ndarray, np.ndarray]:
    """
    Legacy reference implementation of :func:`amplitude_spectrogram`
    (numpy fancy indexing and :func:`numpy.fft.rfft` on float64). Kept for
    regression tests and benchmarks; not used in production.
    """
    if n_avg < 1:
        raise ValueError('n_avg must be a positive integer.')
    if not len(data):
        return (
            np.empty((win_len // 2 + 1, 0)), np.fft.rfftfreq(win_len, 1 / fs),
            np.array([]))
    taper = get_window('hann', win_len)
    wins, starts = _spectrogram_windows(data, win_len, overlap, taper)
    if not len(starts):
        return (
            np.empty((win_len // 2 + 1, 0)), np.fft.rfftfreq(win_len, 1 / fs),
            np.array([]))
    U = np.fft.rfft(wins, axis=1)  # (n_win, nf), complex
    n_groups = len(starts) // n_avg
    U = U[:n_groups * n_avg].reshape(n_groups, n_avg, U.shape[1])
    A = np.sqrt(_average(np.abs(U) ** 2, 1, averaging))  # (n_groups, nf)
    freqs = np.fft.rfftfreq(win_len, d=1 / fs)
    times = starts[:n_groups * n_avg:n_avg] / fs
    return A.T.astype(float), freqs, times


def _cross_spectrogram_ref(
    data1: np.ndarray, data2: np.ndarray, fs: float, win_len: int = 2048,
        overlap: float = 0.5, n_avg: int = 1,
        averaging: str = 'mean') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Legacy reference implementation of :func:`cross_spectrogram`. Kept for
    regression tests and benchmarks; not used in production.
    """
    if len(data1) != len(data2):
        raise ValueError('data1 and data2 must have the same length.')
    if n_avg < 1:
        raise ValueError('n_avg must be a positive integer.')
    freqs = np.fft.rfftfreq(win_len, d=1 / fs)
    if not len(data1):
        return np.empty((len(freqs), 0)), freqs, np.array([])
    taper = get_window('hann', win_len)
    wins1, starts = _spectrogram_windows(data1, win_len, overlap, taper)
    if not len(starts):
        return np.empty((len(freqs), 0)), freqs, np.array([])
    wins2, _ = _spectrogram_windows(data2, win_len, overlap, taper)
    U1 = np.fft.rfft(wins1, axis=1)
    U2 = np.fft.rfft(wins2, axis=1)
    n_groups = len(starts) // n_avg
    X = (U1[:n_groups * n_avg] * np.conj(
        U2[:n_groups * n_avg])).reshape(n_groups, n_avg, U1.shape[1])
    A = np.sqrt(np.abs(_average(X, 1, averaging)))  # (n_groups, nf)
    times = starts[:n_groups * n_avg:n_avg] / fs
    return A.T.astype(float), freqs, times


def split_spectrum(
    A: np.ndarray, freqs: np.ndarray, method: str = 'gaussian',
        smooth: float = 1.0, width: Optional[float] = None, order: int = 4,
        band: Optional[Tuple[float, float]] = None) -> Tuple[
            np.ndarray, np.ndarray]:
    """
    Splits the spectrum ``A`` along the frequency axis into a smooth part
    ``A_s`` and a fluctuating part ``A_f`` with ``A_s + A_f == A``
    (Sens-Schoenfelder, 2026, GJI 247, ggag333, sec. 2).

    The cut-offs are given in quefrency (i.e., in Hz^-1 = s), treating the
    frequency spacing of ``freqs`` as the sample interval of the "signal"
    ``A(f)``. A quefrency of q Hz^-1 corresponds to spectral features that
    repeat every 1/q Hz.

    :param A: The spectrum or spectrogram. The frequency axis has to be the
        FIRST axis (i.e., shape (nf, ...)).
    :type A: np.ndarray
    :param freqs: The frequency axis in Hz (linear).
    :type freqs: np.ndarray
    :param method: Method to separate the smooth from the fluctuating part.
        Can be one of:

        * ``'gaussian'`` (default): ``A_s`` is ``A`` smoothed with a
          Gaussian kernel of the standard deviation ``width`` (Hz) along
          the frequency axis. Never produces a negative ``A_s`` for a
          non-negative ``A``.
        * ``'butterworth'``: zero-phase Butterworth filters (sosfiltfilt).
          ``A_s`` is low-passed at the quefrency ``smooth`` (Hz^-1),
          ``A_f = A - A_s`` is the corresponding high-pass. Note that the
          filter can ring and produce negative values of ``A_s`` for
          spectra with a large dynamic range (e.g., the microseism peak);
          these bins are set to zero by :func:`normalise_fluctuations`.
        * ``'moving_average'``: ``A_s`` is the moving average of ``A``
          over ``width`` (Hz) along the frequency axis.
        * ``'bandpass'``: ``A`` is band-passed in the QUEFRENCY band
          ``band`` = (q_min, q_max) in Hz^-1 with a zero-phase Butterworth
          filter of the order ``order``, and the band-passed spectrogram
          IS the fluctuating part ``A_f`` (i.e., there is no explicit
          ``A_s`` in this approach; ``A_s = A - A_f`` is only computed so
          that ``A_s + A_f == A`` holds). This is equivalent to filtering
          the spectrogram with, e.g.,
          :meth:`~seismic.correlate.stream.CorrBulk.filter`.

        , defaults to 'gaussian'.

        If ``width`` is not given, it is derived from the quefrency
        cut-off ``smooth`` (q) such that the transfer function of the
        smoothing kernel drops to 0.5 at q, i.e., the same point as the
        zero-phase (filtfilt) Butterworth filter:

        * Gaussian: the transfer function is
          :math:`\\exp(-2\\pi^2 \\sigma^2 q^2)`, so
          :math:`\\sigma = \\sqrt{\\ln 2 / 2} / (\\pi q)
          \\approx 0.187 / q` Hz (0.19 Hz for q = 1 Hz^-1).
        * Moving average: the transfer function is
          :math:`\\mathrm{sinc}(q L)`, which is 0.5 at
          :math:`q L \\approx 0.603`, so :math:`L \\approx 0.603 / q` Hz.
    :type method: str, optional
    :param smooth: Quefrency cut-off in Hz^-1 (= s) separating the smooth
        from the fluctuating part. Used by 'butterworth' and, if
        ``width`` is None, to derive the kernel width of 'gaussian' and
        'moving_average', defaults to 1.0.
    :type smooth: float, optional
    :param width: Width in Hz of the smoothing kernel (standard deviation
        for 'gaussian', length for 'moving_average'). Ignored by
        'butterworth' and 'bandpass'. If None, it is derived from
        ``smooth`` (see above), defaults to None.
    :type width: float, optional
    :param order: Order of the Butterworth filter, defaults to 4.
    :type order: int, optional
    :param band: Quefrency band (q_min, q_max) in Hz^-1 for
        ``method='bandpass'``, defaults to None.
    :type band: Tuple[float, float], optional
    :raises ValueError: for unknown methods or invalid filter parameters.
    :return: The smooth part ``A_s`` and the fluctuating part ``A_f``
        (for 'gaussian', 'butterworth', and 'moving_average':
        ``A_f = A - A_s``; for 'bandpass': the band-passed ``A`` and
        ``A_s = A - A_f``). Same shape as ``A``.
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    if freqs[-1] == freqs[0]:
        raise ValueError('The frequency axis must have a finite spacing.')
    df = freqs[1] - freqs[0]
    A = np.asarray(A)
    if method == 'butterworth':
        # treat the frequency axis as a time axis sampled with the
        # interval df: the pseudo sampling rate is 1/df (in Hz^-1), so the
        # pseudo Nyquist quefrency is 1/(2 df) and the normalised cut-off
        # of a quefrency q (in Hz^-1) is q / (1/(2 df)) = 2 q df
        q_min = 1 / (freqs[-1] - freqs[0])
        q_max = 1 / (2 * df)
        wn = 2 * df * float(smooth)
        if not q_min < float(smooth) < q_max:
            raise ValueError(
                f'The quefrency cut-off smooth={smooth} Hz^-1 is outside of '
                f'the resolvable range ({q_min:.4g}, {q_max:.4g}) Hz^-1 '
                'for the given frequency axis.')
        sos = butter(order, wn, btype='lowpass', output='sos')
        A_s = sosfiltfilt(sos, A, axis=0)
    elif method == 'bandpass':
        if band is None:
            raise ValueError(
                "method='bandpass' requires the quefrency band "
                "band=(q_min, q_max) in Hz^-1.")
        q_lo, q_hi = sorted(float(q) for q in band)
        q_min = 1 / (freqs[-1] - freqs[0])
        q_max = 1 / (2 * df)
        if not q_min < q_lo:
            raise ValueError(
                f'The lower quefrency bound q_min={q_lo} Hz^-1 is outside '
                f'of the resolvable range ({q_min:.4g}, {q_max:.4g}) Hz^-1 '
                'for the given frequency axis.')
        if not q_hi < q_max:
            raise ValueError(
                f'The upper quefrency bound q_max={q_hi} Hz^-1 is outside '
                f'of the resolvable range ({q_min:.4g}, {q_max:.4g}) Hz^-1 '
                'for the given frequency axis.')
        sos = butter(
            order, [2 * df * q_lo, 2 * df * q_hi], btype='bandpass',
            output='sos')
        A_f = sosfiltfilt(sos, A, axis=0)
        return A - A_f, A_f
    elif method == 'gaussian':
        if width is None:
            width = np.sqrt(np.log(2) / 2) / (np.pi * float(smooth))
        A_s = gaussian_filter1d(A, sigma=float(width) / df, axis=0)
    elif method == 'moving_average':
        if width is None:
            width = 0.603 / float(smooth)
        n = int(round(float(width) / df))
        if n < 1:
            raise ValueError(
                f'The width ({width} Hz) is smaller than the frequency '
                f'spacing ({df} Hz).')
        A_s = uniform_filter1d(A, size=n, axis=0, mode='nearest')
    else:
        raise ValueError(
            f"method='{method}' is unknown. Use 'butterworth', 'gaussian', "
            "'moving_average', or 'bandpass'.")
    return A_s, A - A_s


def normalise_fluctuations(
    A_f: np.ndarray, A_s: np.ndarray,
        A_s_ref: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Normalises the fluctuating part of the spectrum (eq. 12 in
    Sens-Schoenfelder, 2026, GJI 247, ggag333):

    .. math::

        A_{f,norm} = A_f \\cdot \\sqrt{A_s \\cdot A_{s,ref}} / A_s

    where :math:`A_{s,ref}` defaults to the temporal mean of :math:`A_s`.

    :param A_f: The fluctuating part of the spectrogram. The frequency axis
        has to be the first axis. Shape (nf, n_times).
    :type A_f: np.ndarray
    :param A_s: The smooth part of the spectrogram. Same shape as ``A_f``.
    :type A_s: np.ndarray
    :param A_s_ref: The smooth part of the reference spectrogram in form of
        a 1D array over frequency. Defaults to the temporal mean of
        ``A_s``, defaults to None.
    :type A_s_ref: np.ndarray, optional
    :return: The normalised fluctuating spectrogram.
    :rtype: np.ndarray
    """
    if A_s_ref is None:
        A_s_ref = np.nanmean(A_s, axis=1)
    A_s_ref = np.asarray(A_s_ref)
    with np.errstate(divide='ignore', invalid='ignore'):
        fac = np.sqrt(A_s * A_s_ref[:, None]) / A_s
    fac[~np.isfinite(fac)] = 0
    return A_f * fac


def normalise_energy(
        A: np.ndarray, freqs: np.ndarray,
        band: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """
    Per-column RMS ('energy') normalisation of the (fluctuating part of
    the) spectrogram over the frequency band ``band``: every time step is
    divided by one scalar, the root-mean-square of its amplitudes inside
    the band. An alternative to the frequency-dependent normalisation of
    eq. 12 (see :func:`normalise_fluctuations`).

    :param A: The spectrogram. The frequency axis has to be the first
        axis. Shape (nf, n_times).
    :type A: np.ndarray
    :param freqs: The frequency axis of ``A`` in Hz (linear).
    :type freqs: np.ndarray
    :param band: The frequency band (f_min, f_max) in Hz used for the RMS.
        Defaults to the entire frequency axis, defaults to None.
    :type band: Tuple[float, float], optional
    :raises ValueError: If the band does not intersect the frequency axis.
    :return: The normalised spectrogram. Same shape as ``A``.
    :rtype: np.ndarray
    """
    if band is None:
        band = (freqs[0], freqs[-1])
    sel = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(sel):
        raise ValueError(
            f'The normalisation band {band} Hz does not intersect the '
            f'frequency axis ({freqs[0]} - {freqs[-1]} Hz).')
    A = np.asarray(A)
    with np.errstate(divide='ignore', invalid='ignore'):
        rms = np.sqrt(np.nanmean(A[sel] ** 2, axis=0))
        out = A / rms[None, :]
    out[~np.isfinite(out)] = 0
    return out


def spectral_stretch(
    A_f_norm: np.ndarray, freqs: np.ndarray, ref: np.ndarray,
    freq_min: float = 1.5, freq_max: float = 5.0, stretch_range: float = 0.03,
        stretch_steps: int = 1001) -> dict:
    """
    Measures the spectral stretch (i.e., the relative velocity change) of
    the normalised fluctuating spectrogram ``A_f_norm`` with respect to the
    reference spectrum ``ref``.

    The stretching is measured with
    :func:`~seismic.monitor.stretch_mod.time_stretch_estimate` on a linear
    frequency axis that starts at 0 Hz (i.e., the stretch origin is the DC
    component) inside the band [``freq_min``, ``freq_max``] using
    ``sides='single'``.

    .. note::

        Sign convention: a shift of spectral features towards higher
        frequencies corresponds to a velocity increase
        (df/f = dv/v). The returned ``value`` follows the same convention
        as the time-domain stretching method of SeisMIC (i.e., it
        corresponds to -dv/v, so that a velocity drop is plotted as a drop
        by :meth:`seismic.monitor.dv.DV.plot`). The frequency stretching
        measured by :func:`~seismic.monitor.stretch_mod.time_stretch_estimate`
        is therefore inverted in sign here.

    :param A_f_norm: The normalised fluctuating spectrogram with the
        frequency axis as first axis. Shape (nf, n_times).
    :type A_f_norm: np.ndarray
    :param freqs: The frequency axis of ``A_f_norm`` in Hz (linear, the
        first entry has to be 0 Hz).
    :type freqs: np.ndarray
    :param ref: The reference spectrum or spectrogram (normalised the same
        way as ``A_f_norm``). 1D array of the length nf for a single
        reference or 2D array of the shape (n_ref, nf) for multiple
        reference spectra. Multiple references will be combined with
        :func:`~seismic.monitor.stretch_mod.multi_ref_vchange_and_align`.
    :type ref: np.ndarray
    :param freq_min: Lower bound of the frequency band in Hz that is used
        for the measurement, defaults to 1.5.
    :type freq_min: float, optional
    :param freq_max: Upper bound of the frequency band in Hz that is used
        for the measurement, defaults to 5.0.
    :type freq_max: float, optional
    :param stretch_range: Maximum relative stretch to test, defaults to
        0.03.
    :type stretch_range: float, optional
    :param stretch_steps: Number of stretch increments, defaults to 1001.
    :type stretch_steps: int, optional
    :raises ValueError: If the frequency axis does not start at 0 Hz or the
        band is outside of the frequency axis.
    :return: Dictionary with the keys ``value`` (the dv/v estimate in the
        usual SeisMIC convention, i.e., -dv/v), ``corr``, ``sim_mat``,
        ``second_axis``, ``value_type``, and ``method``. See
        :func:`~seismic.monitor.stretch_mod.time_stretch_estimate` for
        details.
    :rtype: dict
    """
    if freqs[0] != 0:
        raise ValueError(
            "The frequency axis has to start at 0 Hz (the stretch origin), "
            f"but starts at {freqs[0]} Hz.")
    if not freq_min < freq_max:
        raise ValueError('freq_min must be smaller than freq_max.')
    if freq_max > freqs[-1]:
        raise ValueError(
            f'freq_max={freq_max} Hz is above the highest frequency '
            f'({freqs[-1]} Hz) of the spectrogram.')
    # the trace that is stretched has to start at 0 Hz, so we keep all
    # frequencies up to freq_max and select the measurement window below
    imax = np.argmin(abs(freqs - freq_max)) + 1
    imin = np.argmin(abs(freqs - freq_min))
    if not imin < imax:
        raise ValueError(
            'The measurement window is empty. Increase the frequency '
            'resolution (i.e., the window length).')
    A_f_norm = np.atleast_2d(A_f_norm)
    if A_f_norm.shape[0] != len(freqs):
        # a single spectrum was passed as 1D array
        A_f_norm = A_f_norm.T
    mat = np.nan_to_num(A_f_norm[:imax, :].T)  # (n_times, nf)
    ref = np.atleast_2d(np.nan_to_num(ref))[:, :imax]
    # time window: indices of the band [freq_min, freq_max]
    tw = [np.arange(imin, imax, 1)]
    if ref.shape[0] == 1:
        ref = np.squeeze(ref)
        dv = time_stretch_estimate(
            mat, ref_trc=ref, tw=tw, stretch_range=stretch_range,
            stretch_steps=stretch_steps, sides='single', remove_nans=True)
        sim_mat = dv.get('sim_mat')
    else:
        dv = multi_ref_vchange_and_align(
            mat, ref, tw=tw, stretch_range=stretch_range,
            stretch_steps=stretch_steps, sides='single', remove_nans=True)
        sim_mat = dv.get('sim_mat')
    # The stretch measured on the frequency axis corresponds to +dv/v,
    # whereas SeisMIC's convention is to store -dv/v. Invert the sign of
    # the stretch axis and reverse it (and the similarity matrix along it),
    # so that ``second_axis`` stays ascending like in the time-domain
    # methods; otherwise :meth:`~seismic.monitor.dv.DV.plot` shows the
    # similarity matrix with an inverted (negative-up) dv/v axis.
    dv['value'] = -np.asarray(dv['value'])
    dv['second_axis'] = -np.asarray(dv['second_axis'])[::-1]
    if sim_mat is not None and np.size(sim_mat):
        sim_mat = np.asarray(sim_mat)
        dv['sim_mat'] = sim_mat[..., ::-1]
    return dv
