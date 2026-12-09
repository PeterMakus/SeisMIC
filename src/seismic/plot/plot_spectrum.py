'''
Plotting specral time series.

:copyright:
   The SeisMIC development team (makus@gfz-potsdam.de).
:license:
   EUROPEAN UNION PUBLIC LICENCE Version 1.2
   (https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12)
:author:
   Peter Makus (makus@gfz-potsdam.de)

Created: Wednesday, 21st June 2023 04:54:20 pm
Last Modified: Monday, 7th July 2025 11:43:50 am
'''

import os
from datetime import datetime
from typing import List, Tuple
import locale

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import dates as mdates
from matplotlib import colors
from matplotlib.image import NonUniformImage
from obspy import UTCDateTime

from seismic.plot.plot_utils import set_mpl_params

# Batlow colour scale
batlow = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), 'batlow.txt')


def plot_spct_series(
    S: np.ndarray, f: np.ndarray, t: np.ndarray, norm: str = None,
    norm_method: str = None, flim: Tuple[float, float] | float = None,
    tlim: Tuple[datetime, datetime] = None, cmap: str = 'batlow', vmin=None,
        vmax=None, log_scale: bool = False,
        colorscale: str = 'log') -> plt.Axes:
    """
    Plots a spectral series.

    :param S: A spectral series with dim=2.
    :type S: np.ndarray
    :param f: Vector containing frequencies (Hz)
    :type f: np.ndarray
    :param t: Vector containing times as UTCDateTimes
    :type t: np.ndarray
    :param norm: Normalise the spectrum either on the time axis with
        norm='t' or on the frequency axis with norm='f', defaults to None.
    :type norm: str, optional
    :param norm_method: Normation method to use.
        Either 'linalg' (i.e., length of vector),
        'mean', 'max', or 'median'.
    :param title: Plot title, defaults to None
    :type title: str, optional
    :param outfile: location to save the plot to, defaults to None
    :type outfile: str, optional
    :param fmt: Format to save figure, defaults to 'pdf'
    :type fmt: str, optional
    :param flim: Limit Frequency axis and Normalisation to the values
        in the given window. Can be a tuple of floats or a single float.
        If a single float is given, a 2D plot is created.
    :type flim: Tuple[int, int] | float, optional
    :param tlim: Limit time axis to the values in the given window
    :type tlim: Tuple[datetime, datetime], optional
    :param cmap: Colormap to use, defaults to 'batlow'
    :type cmap: str, optional
    :param vmin: Minimum value for color normalization, defaults to None
    :type vmin: float, optional
    :param vmax: Maximum value for color normalization, defaults to None
    :type vmax: float, optional
    :param log_scale: Use logarithmic scale for the color map,
        defaults to False
    :type log_scale: bool, optional
    :param colorscale: Colour scale of the pcolormesh. Can be 'log'
        (default) or 'linear'. Use 'linear' for the normalised fluctuating
        part of the spectrum, which can take negative values.
    :type colorscale: str, optional
    :return: The axis object of the plot.
    :rtype: plt.Axes
    """
    # Mask nans
    S = np.ma.masked_invalid(S)

    # Show dates in English format
    _set_english_locale()
    # Create UTC time series

    set_mpl_params()

    if log_scale:
        plt.yscale('log')
    if isinstance(flim, (float, int)):
        # Call 1D plotting function
        return _plot_spct_series_1d(S, f, t, flim, tlim)
    elif flim is not None:
        plt.ylim(flim)
        ii = np.argmin(abs(f-flim[0]))
        jj = np.argmin(abs(f-flim[1])) + 1
        f = f[ii:jj]
        S = S[ii:jj, :]
    else:
        plt.ylim(.1, f.max())

    t = _to_datetime(t)

    if tlim is not None:
        plt.xlim(tlim)
        ii = np.argmin(abs(t-tlim[0]))
        jj = np.argmin(abs(t-tlim[1]))
        t = t[ii:jj]
        S = S[:, ii:jj]

    # Normalise
    if not norm:
        pass
    elif norm == 'f':
        if norm_method == 'linalg':
            S = np.divide(S, np.linalg.norm(S, axis=1)[:, np.newaxis])
        elif norm_method == 'mean':
            S = np.divide(S, np.nanmean(S, axis=1)[:, np.newaxis])
        elif norm_method == 'median':
            S = np.divide(S, np.nanmedian(S, axis=1)[:, np.newaxis])
        elif norm_method == 'max':
            S = np.divide(S, np.nanmax(S, axis=1)[:, np.newaxis])
        else:
            raise ValueError('Normalisation method %s unkown.' % norm_method)
    elif norm == 't':
        if norm_method == 'linalg':
            S = np.divide(S, np.linalg.norm(S, axis=0))
        elif norm_method == 'mean':
            S = np.divide(S, np.nanmean(S, axis=0))
        elif norm_method == 'median':
            S = np.divide(S, np.nanmedian(S, axis=0))
        elif norm_method == 'max':
            S = np.divide(S, np.nanmax(S, axis=0))
        else:
            raise ValueError('Normalisation method %s unkown.' % norm_method)
    else:
        raise ValueError('Normalisation %s unkown.' % norm)
    if cmap == 'batlow':
        cmap = colors.LinearSegmentedColormap.from_list(
            'batlow', np.loadtxt(batlow))
        cmap.set_bad('k')
    S /= S.max()
    if colorscale == 'log':
        norm_ = colors.LogNorm()
    elif colorscale == 'linear':
        norm_ = None
    else:
        raise ValueError("colorscale has to be 'log' or 'linear'.")
    if norm_ is None:
        norm_ = colors.Normalize(vmin=vmin, vmax=vmax)
    else:
        norm_.vmin, norm_.vmax = vmin, vmax
    ax = plt.gca()
    pcm = _draw_spectrogram(ax, t, f, S, cmap, norm_)
    if tlim is None:
        ax.set_xlim(t[0], t[-1])
    plt.colorbar(
        pcm, label='Energy (normalised)', orientation='horizontal', shrink=.6,
        pad=.25)
    plt.ylabel(r'$f$ [Hz]')
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(
        mdates.AutoDateFormatter(ax.xaxis.get_major_locator()))
    plt.xticks(rotation=35)
    return ax


def _plot_spct_series_1d(
    S: np.ndarray, f: np.ndarray, t: np.ndarray,
        freq: float, tlim: Tuple[datetime, datetime] = None) -> plt.Axes:
    """
    Plots a 1D spectral series for a specific frequency.

    :param S: A spectral series with dim=2.
    :type S: np.ndarray
    :param f: Vector containing frequencies (Hz)
    :type f: np.ndarray
    :param t: Vector containing times as UTCDateTimes
    :type t: np.ndarray
    :param freq: Specific frequency to plot
    :type freq: float
    :param tlim: Limit time axis to the values in the given window
    :type tlim: Tuple[datetime, datetime], optional
    """
    # Find the index of the closest frequency
    freq_idx = np.argmin(abs(f - freq))

    # Extract the spectral series for the specific frequency
    S_1d = S[freq_idx, :]

    # Convert times to datetime
    t = np.array([UTCDateTime(tt).datetime for tt in t])

    # Apply time limits if provided
    if tlim is not None:
        plt.xlim(tlim)
        ii = np.argmin(abs(t - tlim[0]))
        jj = np.argmin(abs(t - tlim[1]))
        t = t[ii:jj]
        S_1d = S_1d[ii:jj]

    set_mpl_params()

    # Plot the 1D spectral series
    plt.plot(t, S_1d, label=f'{freq:.2f} Hz')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True)
    # y-axis in log scale
    plt.yscale('log')
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(
        mdates.AutoDateFormatter(ax.xaxis.get_major_locator()))
    plt.xticks(rotation=35)
    return ax


def plot_spectrogram_split(
    A: np.ndarray, A_s: np.ndarray, A_f_norm: np.ndarray, f: np.ndarray,
    t: np.ndarray, flim: Tuple[float, float] = None,
    tlim: Tuple[datetime, datetime] = None, cmap: str = 'batlow',
    figsize: Tuple[float, float] = (9, 9),
        clip_percentile: float = 99.) -> Tuple[
            plt.Figure, List[plt.Axes]]:
    """
    Plots the raw spectrogram, its smooth part and the normalised
    fluctuating part (see Sens-Schoenfelder, 2026, GJI 247, ggag333).

    The raw and smooth parts are shown with a logarithmic colour scale,
    while the normalised fluctuating part uses a linear colour scale that
    is symmetric around zero (it can take negative values) and clipped at
    the ``clip_percentile`` of its absolute values, so that single
    transients (e.g., earthquakes) do not dominate the colour scale.

    :param A: The raw spectrogram (frequency axis first).
    :type A: np.ndarray
    :param A_s: The smooth part of the spectrogram.
    :type A_s: np.ndarray
    :param A_f_norm: The normalised fluctuating part of the spectrogram.
    :type A_f_norm: np.ndarray
    :param f: Frequency axis in Hz (linear).
    :type f: np.ndarray
    :param t: Time axis as UTCDateTimes.
    :type t: np.ndarray
    :param flim: Frequency limits of the plot, defaults to None.
    :type flim: Tuple[float, float], optional
    :param tlim: Time limits of the plot, defaults to None.
    :type tlim: Tuple[datetime, datetime], optional
    :param cmap: Colormap to use, defaults to 'batlow'
    :type cmap: str, optional
    :param figsize: Size of the figure, defaults to (9, 9)
    :type figsize: Tuple[float, float], optional
    :param clip_percentile: Percentile of the absolute values of the
        normalised fluctuating part at which its colour scale is clipped,
        defaults to 99.
    :type clip_percentile: float, optional
    :return: The figure and its three axes.
    :rtype: Tuple[plt.Figure, List[plt.Axes]]
    """
    _set_english_locale()
    set_mpl_params()
    if cmap == 'batlow':
        cmap_ = colors.LinearSegmentedColormap.from_list(
            'batlow', np.loadtxt(batlow))
        cmap_.set_bad('k')
    else:
        cmap_ = cmap

    t = _to_datetime(t)
    panels = [
        (A, 'log', 'Raw spectrogram'),
        (A_s, 'log', 'Smooth part $A_s$'),
        (A_f_norm, 'linear', 'Normalised fluctuating part $A_{f,norm}$')]
    fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=figsize)
    for ax, (S, cscale, title) in zip(axes, panels):
        S = np.ma.masked_invalid(S)
        if flim is not None:
            ii = np.argmin(abs(f - flim[0]))
            jj = np.argmin(abs(f - flim[1])) + 1
            f_, S_ = f[ii:jj], S[ii:jj, :]
        else:
            f_, S_ = f, S
        if tlim is not None:
            ii = np.argmin(abs(t - tlim[0]))
            jj = np.argmin(abs(t - tlim[1]))
            t_, S_ = t[ii:jj], S_[:, ii:jj]
        else:
            t_ = t
        if cscale == 'linear':
            vmax = np.nanpercentile(
                np.abs(S_.filled(np.nan)), clip_percentile)
            norm_ = colors.Normalize(vmin=-vmax, vmax=vmax)
        else:
            norm_ = colors.LogNorm()
        pcm = _draw_spectrogram(ax, t_, f_, S_, cmap_, norm_)
        ax.set_xlim(t_[0], t_[-1])
        ax.set_ylim(f_[0], f_[-1])
        ax.set_title(title)
        ax.set_ylabel(r'$f$ [Hz]')
        ax.set_yscale('log')
        fig.colorbar(pcm, ax=ax, pad=.01)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(
        mdates.AutoDateFormatter(ax.xaxis.get_major_locator()))
    plt.xticks(rotation=35)
    return fig, axes


def _set_english_locale():
    """
    Shows dates in English format. Silently keeps the current locale if
    no English locale is installed (e.g., in minimal containers).
    """
    # for MAC-OS the name is slightly different -_-
    for name in ('en_GB.utf8', 'en_GB.UTF-8'):
        try:
            locale.setlocale(locale.LC_ALL, name)
            return
        except locale.Error:
            continue


def _to_datetime(t: np.ndarray) -> np.ndarray:
    """
    Converts an array of times (UTCDateTimes, datetimes, or POSIX
    timestamps) to an array of datetimes.
    """
    t = np.asarray(t)
    if t.dtype == object and len(t) and isinstance(t[0], datetime):
        return t
    return np.array([UTCDateTime(tt).datetime for tt in t])


def _draw_spectrogram(
    ax: plt.Axes, t: np.ndarray, f: np.ndarray, S: np.ndarray, cmap,
        norm: colors.Normalize) -> NonUniformImage:
    """
    Draws a spectrogram as an image with bilinear interpolation between
    the (possibly unevenly spaced) samples.

    This looks like ``pcolormesh(..., shading='gouraud')`` but is rendered
    as a single image, which is orders of magnitude faster for long
    spectrograms with many thousands of time samples (the cost of the
    image scales with the number of pixels of the figure, not with the
    number of samples).

    :return: The image (a ScalarMappable that can be used for colorbars).
    """
    x = mdates.date2num(t)
    S = np.ma.masked_invalid(S)
    im = NonUniformImage(
        ax, interpolation='bilinear', cmap=cmap, norm=norm)
    im.set_data(x, f, S)
    ax.add_image(im)
    ax.xaxis_date()
    return im
