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
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt, get_window

from seismic.monitor.stretch_mod import (
    time_stretch_estimate, multi_ref_vchange_and_align)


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


def _average(x: np.ndarray, axis: int, averaging: str) -> np.ndarray:
    """
    Averages ``x`` along ``axis`` with the mean or the median, ignoring
    NaNs. For complex input, the median is taken of the real and the
    imaginary part separately.
    """
    if averaging == 'mean':
        return np.nanmean(x, axis=axis)
    elif averaging == 'median':
        if np.iscomplexobj(x):
            return np.nanmedian(x.real, axis=axis) + 1j * np.nanmedian(
                x.imag, axis=axis)
        return np.nanmedian(x, axis=axis)
    raise ValueError(
        f"averaging='{averaging}' is unknown. Use 'mean' or 'median'.")


def amplitude_spectrogram(
    data: np.ndarray, fs: float, win_len: int = 2048, overlap: float = 0.5,
        n_avg: int = 1, averaging: str = 'mean') -> Tuple[
            np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the amplitude spectrogram of a time series following
    Sens-Schoenfelder (2026, GJI 247, ggag333).

    The data are cut into short, tapered windows and transformed into the
    frequency domain via the real FFT on a LINEAR frequency axis. For
    ``n_avg`` > 1, the power spectra of ``n_avg`` consecutive windows are
    averaged before the square root is taken. The result is one column of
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
    :param n_avg: Number of consecutive windows over which the power
        spectrum is averaged, defaults to 1.
    :type n_avg: int, optional
    :param averaging: How the power spectra of the ``n_avg`` windows are
        averaged: ``'mean'`` or ``'median'``. The median is robust against
        transients (e.g., earthquakes) in single windows,
        defaults to 'mean'.
    :type averaging: str, optional
    :return: The amplitude spectrogram of the shape (nf, n_times), the
            frequency axis in Hz, and the start time of each column in
            seconds relative to the start of ``data``.
    :rtype: Tuple[np.ndarray, np.ndarray, np.ndarray]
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
    # group consecutive windows
    n_groups = len(starts) // n_avg
    U = U[:n_groups * n_avg].reshape(n_groups, n_avg, U.shape[1])
    # single channel with n_avg > 1: average power, then sqrt
    A = np.sqrt(_average(np.abs(U) ** 2, 1, averaging))  # (n_groups, nf)
    freqs = np.fft.rfftfreq(win_len, d=1 / fs)
    times = starts[:n_groups * n_avg:n_avg] / fs
    return A.T.astype(float), freqs, times


def cross_spectrogram(
    data1: np.ndarray, data2: np.ndarray, fs: float, win_len: int = 2048,
        overlap: float = 0.5, n_avg: int = 1,
        averaging: str = 'mean') -> Tuple[
            np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the cross-spectrogram of two time series recorded at the same
    station (eq. 16 in Sens-Schoenfelder, 2026, GJI 247, ggag333).

    The complex cross-spectrum ``u1(f) * conj(u2(f))`` is averaged over
    ``n_avg`` consecutive windows before the modulus is taken. The amplitude
    is defined as ``sqrt(|mean(u1(f) * conj(u2(f)))|)``.

    .. note::

        The cross-spectrogram of a channel with itself is identical to its
        amplitude spectrogram.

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
    :return: The cross-spectrogram of the shape (nf, n_times), the
            frequency axis in Hz, and the start time of each column in
            seconds relative to the start of ``data1``.
    :rtype: Tuple[np.ndarray, np.ndarray, np.ndarray]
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
    # eq. 16: average the complex cross-spectrum over n_avg windows
    # before taking the modulus
    n_groups = len(starts) // n_avg
    X = (U1[:n_groups * n_avg] * np.conj(
        U2[:n_groups * n_avg])).reshape(n_groups, n_avg, U1.shape[1])
    A = np.sqrt(np.abs(_average(X, 1, averaging)))  # (n_groups, nf)
    times = starts[:n_groups * n_avg:n_avg] / fs
    return A.T.astype(float), freqs, times


def split_spectrum(
    A: np.ndarray, freqs: np.ndarray, method: str = 'gaussian',
        smooth: float = 1.0, width: Optional[float] = None,
        order: int = 4) -> Tuple[np.ndarray, np.ndarray]:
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
        'butterworth'. If None, it is derived from ``smooth`` (see above),
        defaults to None.
    :type width: float, optional
    :param order: Order of the Butterworth filter, defaults to 4.
    :type order: int, optional
    :raises ValueError: for unknown methods or invalid filter parameters.
    :return: The smooth part ``A_s`` and the fluctuating part ``A_f``
        (``A_f = A - A_s``). Same shape as ``A``.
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
            "or 'moving_average'.")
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
    # the stretch axis. Since the stretch vector is symmetric, this is
    # equivalent to flipping the similarity matrix along the stretch axis.
    dv['value'] = -np.asarray(dv['value'])
    dv['second_axis'] = -np.asarray(dv['second_axis'])
    if sim_mat is not None and np.size(sim_mat):
        sim_mat = np.asarray(sim_mat)
        dv['sim_mat'] = sim_mat[..., ::-1]
    return dv
