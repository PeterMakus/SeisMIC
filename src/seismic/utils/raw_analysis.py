'''
Module for waveform data analysis. Contains spectrogram computation.

:copyright:
   The SeisMIC development team (makus@gfz-potsdam.de).
:license:
   EUROPEAN UNION PUBLIC LICENCE Version 1.2
   (https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12)
:author:
   Peter Makus (makus@gfz-potsdam.de)

Created: Wednesday, 21st June 2023 12:22:00 pm
Last Modified: Thursday, 31st August 2023 04:40:30 pm
'''
from typing import Iterator, Optional
import warnings

from mpi4py import MPI
import numpy as np
from obspy import Stream, Trace
from scipy.interpolate import pchip_interpolate
from scipy.signal import get_window
from obspy.signal.invsim import cosine_taper, invert_spectrum
from obspy.signal.util import _npts2nfft

from seismic.utils.miic_utils import resample_or_decimate


def _welch_vectorized(
        data: np.ndarray, fs: float, nperseg: int = 256) -> tuple:
    """
    Welch power spectral density estimate, evaluated with batched vectorized
    operations.

    Replicates :func:`scipy.signal.welch` with its default parameters
    (Hann window, 50 % overlap, detrend 'constant', density scaling, mean
    averaging). Recent scipy versions evaluate the segment FFTs segment by
    segment in Python (via :class:`scipy.signal.ShortTimeFFT`), which
    dominates the runtime for long recordings; this implementation computes
    all segments of a window in a single batched operation with identical
    results (verified bitwise against scipy).

    :param data: Time series. Masked arrays are converted with
        :func:`numpy.asarray` (the masked entries' underlying values are
        used), exactly as scipy does.
    :param fs: Sampling rate in Hz.
    :param nperseg: Segment length in samples, defaults to 256 (scipy's
        default). If the input is shorter, it is clamped to the input
        length like scipy does.
    :return: Frequency vector and power spectral density.
    """
    x = np.asarray(data)
    n = x.shape[-1]
    noverlap = nperseg // 2
    if n < nperseg:
        # scipy warns and clamps nperseg to the input length
        nperseg = n
        noverlap = nperseg // 2
    nfft = nperseg
    win = get_window('hann', nperseg)
    scale = 1.0 / (fs * (win * win).sum())
    step = nperseg - noverlap

    segs = np.lib.stride_tricks.sliding_window_view(x, nperseg)[::step]
    # detrend='constant': subtract the mean of each segment
    segs = segs - segs.mean(axis=-1, keepdims=True)
    segs = segs * win
    spec = np.fft.rfft(segs, n=nfft)
    p = (spec.conj() * spec).real
    del spec
    if nfft % 2:
        p[..., 1:] *= 2
    else:
        # Last point is the unpaired Nyquist frequency, don't double
        p[..., 1:-1] *= 2
    p *= scale
    return np.fft.rfftfreq(nfft, 1 / fs), p.mean(axis=0)


def _remove_response_mem_safe(tr: Trace, resp_cache: Optional[dict] = None):
    """
    Memory-lean equivalent of :meth:`obspy.core.trace.Trace.remove_response`
    with default parameters (output 'VEL', water level 60, zero_mean,
    5 % SAC taper) for the standard evalresp-type responses.

    Replicates obspy's frequency-domain deconvolution operation by
    operation, but frees the intermediate arrays that obspy keeps alive
    and *caches the inverted instrument response spectrum* across traces:
    during a spectral time-series computation the response only depends on
    the sampling interval and the FFT length, which are mostly constant
    from day to day. This saves both the repeated evalresp evaluation and
    a substantial amount of transient memory per trace.

    Responses that obspy handles by its polynomial shortcuts fall back to
    :meth:`obspy.core.trace.Trace.remove_response`.

    :param tr: Trace with an attached response. The raw data is destroyed
        (as with the obspy method).
    :param resp_cache: Optional dictionary for caching the inverted
        response spectra across calls. The caller should pass the same
        dictionary for all traces of one station/channel.
    """
    if 'response' not in tr.stats:
        # let obspy raise its proper error message
        tr.remove_response()
        return
    response = tr.stats['response']
    from obspy.core.inventory import PolynomialResponseStage
    if (not response.response_stages and response.instrument_polynomial) \
            or (response.response_stages and isinstance(
                response.response_stages[0], PolynomialResponseStage)):
        # obspy handles polynomial responses with a simple time-domain
        # shortcut; keep its implementation
        tr.remove_response()
        return

    if tr.data.dtype != np.float64:
        tr.data = tr.data.astype(np.float64)
    data = tr.data
    npts = len(data)
    # time domain pre-processing (obspy defaults)
    data -= data.mean()
    tap = cosine_taper(npts, 0.05, sactaper=True, halfcosine=False)
    data *= tap
    del tap

    # smart calculation of nfft dodging large primes
    nfft = _npts2nfft(npts)
    spec = np.fft.rfft(data, n=nfft)
    # The raw time series is no longer needed and the evalresp evaluation
    # below transiently allocates a multiple of the spectrum size; free
    # the raw data before it (the operation is destructive anyway).
    # obspy's data setter would reject None, hence the direct assignment.
    object.__setattr__(tr, 'data', None)
    del data

    if resp_cache is None:
        resp_cache = {}
    # The response is keyed on the channel's SEED id and verified by
    # equality: responses attached to split traces are copies, so identity
    # cannot be used, while the equality check protects against epoch
    # changes of the response within a run.
    key = (tr.id, float(tr.stats.delta), nfft, 'VEL')
    entry = resp_cache.get(key)
    if entry is not None and entry[0] == response:
        fr = entry[1]
    else:
        fr, _ = response.get_evalresp_response(
            tr.stats.delta, nfft, output='VEL')
        # invert_spectrum operates in place; the inverted response can be
        # reused for every trace with the same (response, delta, nfft)
        invert_spectrum(fr, 60)
        resp_cache[key] = (response, fr)

    spec *= fr
    spec[-1] = abs(spec[-1]) + 0.0j
    tr.data = np.fft.irfft(spec)[0:npts]


def spct_series_welch(
    streams: Iterator[Stream], window_length: int, freqmax: float,
        remove_response: bool = True):
    """
    Computes a spectral time series. Each point in time is computed using the
    welch method. Windows overlap by half the windolength. The input stream can
    contain one or several traces from the same station. Frequency axis is
    logarithmic.

    .. note::
        MPI support since version 0.4.2. Then the result is only
        available on rank 0. All other ranks return None. (to save RAM)

    :param st: Input Stream with data from one station.
    :type st: ~obspy.core.Stream
    :param window_length: window length in seconds for each datapoint in time
    :type window_length: int or float
    :param freqmax: maximum frequency to be considered
    :type freqmax: float
    :return: Arrays containing a frequency and time series and the spectral
        series.
    :rtype: np.ndarray
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    psize = comm.Get_size()
    specl = []
    # List of actually available times
    t = []
    # The inverted instrument response only depends on the sampling
    # interval and the FFT length; cache it across the time steps
    resp_cache = {}
    for ii, st in enumerate(streams):
        # Find out which stream to process
        if ii % psize != rank:
            continue
        try:
            # Don't preprocess masked values
            tr = Stream(
                [preprocess(
                    tr,
                    freqmax,
                    remove_response,
                    resp_cache) for tr in st.split()]).merge()[0]
        except IndexError:
            warnings.warn('No data in stream for this time step.')
            continue
        except Exception as e:
            warnings.warn(
                'Error while preprocessing stream. Skipping... Message: '
                f'{e}')
            continue
        for wintr in tr.slide(window_length=window_length, step=window_length):
            try:
                f, S = _welch_vectorized(
                    wintr.data, fs=wintr.stats.sampling_rate)
                # interpolate onto a logarithmic frequency space
                # 512 points of resolution in f direction hardcoded for now
                f2 = np.logspace(-3, np.log10(f.max()), 512)
                S2 = pchip_interpolate(f, S, f2)
                specl.append(S2)
                t.append(wintr.stats.starttime)
            except Exception as e:
                warnings.warn(
                    'Error while computing welch spectrum for time window: '
                    f'{wintr.stats.starttime}. Skipping... Message: {e}')
                continue
    # Gather all the data
    specl = comm.gather(specl, root=0)
    t = comm.gather(t, root=0)
    if rank == 0:
        # Flatten the list
        specl = [item for sublist in specl for item in sublist]
        t = [item for sublist in t for item in sublist]
        # Sort from values in t
        specl = [x for _, x in sorted(zip(t, specl))]
        t = sorted(t)

        # Convert to numpy array
        S = np.array(specl)
        t = np.array(t)
        try:
            return f2, t, S.T
        except UnboundLocalError:
            raise ValueError(
                'A spectrum could not be computed. Check earlier log messages')
    else:
        return None, None, None


def preprocess(
        tr: Trace, freqmax: float, remove_response: bool,
        resp_cache: Optional[dict] = None):
    """
    Some very basic preprocessing on the string in order to plot the spectral
    series. Does the following steps:
    *1. Remove station response*
    *2. Detrend*
    *3. Decimate if sampling rate>50*
    *4. highpass filter with corner period of 300s.*
    :param st: The input Stream, should only contain Traces from one station.
    :type st: ~obspy.core.Stream
    :param freqmax: Maximum frequency to be considered in Hz. Determines the
        decimation factor.
    :type freqmax: float
    :param remove_response: Remove the instrument response?
    :type remove_response: bool
    :param resp_cache: Optional cache for the inverted instrument response
        spectra; pass the same dictionary for all traces of one station/
        channel to avoid the repeated evalresp evaluation.
    :type resp_cache: dict, optional
    :return: The output stream and station inventory object
    :rtype: ~obspy.core.Stream and ~obspy.core.Inventory
    """
    # Downsample to make computations faster
    resample_or_decimate(tr, freqmax*2)
    if remove_response:
        # Remove response (memory-lean, with response caching)
        _remove_response_mem_safe(tr, resp_cache)
    # Detrend
    tr.detrend(type='linear')

    # highpass filter
    tr.filter('highpass', freq=0.01)

    return tr
