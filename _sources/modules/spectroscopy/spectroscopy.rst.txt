Ambient Noise Spectroscopy
--------------------------

.. warning::

    The spectroscopy module is new in SeisMIC 1.0.0 and is still in **beta**.
    Its interface, parameters and defaults may change in minor releases.
    It has been validated against coda-wave stretching on single-station
    data, but please check your results carefully (e.g., against
    correlation-based dv/v) and report problems on
    `GitHub <https://github.com/PeterMakus/SeisMIC/issues>`_.

**SeisMIC** implements the ambient noise spectroscopy method of
`Sens-Schoenfelder (2026, GJI 247, ggag333)
<https://doi.org/10.1093/gji/ggag333>`_.
Instead of measuring the stretching of the correlation functions (coda), this
method measures the stretching of the *fluctuating part of the amplitude
spectrum* of the continuous noise recordings. The main advantages are that
the measurement is insensitive to changes of the noise source spectrum and
that it does not require the computation of correlations, which makes it
computationally efficient.

The workflow is:

1. Cut the continuous data into short windows (default 2048 samples at
   20 Hz with 50 % overlap), taper, and transform them into the frequency
   domain (linear frequency axis). For channel pairs, the complex
   cross-spectrum is averaged over ``n_avg`` windows before the modulus is
   taken (eq. 16 of the paper); for single channels the power is averaged
   (or, optionally, the amplitude).
2. Split each spectrum along the frequency axis into a smooth part
   :math:`A_s` and a fluctuating part :math:`A_f` with
   :math:`A = A_s + A_f`. The cut-offs are quefrencies in :math:`\mathrm{Hz}^{-1}`
   (i.e., a quefrency of 1 :math:`\mathrm{Hz}^{-1}` corresponds to spectral
   features repeating every 1 Hz).
3. Normalise the fluctuating part (eq. 12 of the paper):

   .. math::

       A_{f,norm} = A_f \cdot \sqrt{A_s \cdot A_{s,ref}} / A_s

   where :math:`A_{s,ref}` defaults to the temporal mean of :math:`A_s`.
   This removes the influence of the (source-dominated) smooth part of the
   spectrum. Alternatively, each spectrum can be normalised by its RMS in a
   frequency band (``normalisation: 'energy'``).
4. Measure the stretching of :math:`A_{f,norm}` with respect to a reference
   spectrum inside the frequency band [``freq_min``, ``freq_max``] using the
   same stretching technique that is used for the time-domain measurements
   (:py:meth:`seismic.monitor.stretch_mod.time_stretch_estimate`).

.. note::

    Sign convention: a velocity *increase* shifts spectral features towards
    *higher* frequencies (df/f = dv/v). The stored dv/v values follow the
    same convention as the time-domain SeisMIC dv/v (a velocity drop shows
    as a drop in the plot).

Arguments in ``params.yaml``
++++++++++++++++++++++++++++

The spectroscopy is configured with the top-level ``spec`` block of the
*params.yaml* file:

.. code-block:: yaml
    :linenos:

    spec:
        # subdirectory of 'proj_dir' to store the spectrograms
        subdir : 'spectrograms'
        # subdirectory for the dv/v results of the spectroscopy
        dv_subdir : 'vel_change_spec'
        # Plotting
        plot_vel_change : True
        # Sampling rate of the data used for the spectroscopy in Hz.
        sampling_rate : 20
        # Length of the short-time windows in seconds
        win_len : 102.4
        # fraction of overlap between consecutive short-time windows
        overlap : 0.5
        # number of windows over which the (cross-)power spectrum is averaged
        n_avg : 1
        # 'median' (default) or 'mean' averaging of the spectra within
        # one time step
        averaging : 'median'
        # 'single', 'same_station' (cross-spectra of the channel pairs of
        # one station), or 'between_stations' (inter-station cross-spectra)
        combinations : 'single'
        remove_response : False
        # --- optional, the defaults are shown ---
        # average 'power' or 'amplitude' spectra over the n_avg windows
        # amplitude_average : 'power'
        # taper of the short-time windows (scipy.signal.get_window)
        # taper : 'hann'
        # zero padding of the short-time FFT by an integer factor
        # mult : 1
        # crop the spectrograms above this frequency in Hz
        # fmax : None
        # FFT performance (do not change the result)
        # workers : -1
        # dtype : 'float32'
        # chunk_size : 128
        # write buffer in MB
        # write_buffer_mb : 1024
        # allow existing spectrogram files with other processing options
        # allow_different_params : False
        # Split of the spectrum into the smooth and the fluctuating part
        split :
            method : 'gaussian'
            args :
                smooth : 1.0        # quefrency cut-off in Hz^-1
        # 'eq12' (default) or 'energy' normalisation of the fluctuations
        # normalisation : 'eq12'
        # normalisation_band : [2, 5]   # only for 'energy'
        # frequency band in Hz used for the dv/v measurement
        freq_min : 1.5
        freq_max : 5.0
        stretch_range : 0.03
        stretch_steps : 1001
        # Reference extraction, same semantics as dv.dt_ref
        dt_ref : {'win_inc' : 0, 'method': 'mean', 'percentile': 50}

See *params_example.yaml* for a description of every option.

The calendar time windows of the dv/v measurements (``start_date``,
``end_date``, ``win_len``, and ``date_inc``) are taken from the ``dv`` block
unless they are defined in the ``spec`` block itself.

The ``split`` method can be ``'gaussian'`` (default; :math:`A_s` is ``A``
smoothed with a Gaussian with the standard deviation ``width`` in Hz),
``'butterworth'`` (zero-phase Butterworth filters; :math:`A_s` is low-passed
at the quefrency ``smooth``, :math:`A_f` is the remainder),
``'moving_average'`` (:math:`A_s` is the moving average over ``width`` in Hz),
or ``'bandpass'`` (``args: {band: [4, 49], order: 3}``: the spectrogram is
band-passed with a zero-phase Butterworth filter in the quefrency band
``band`` in Hz\ :sup:`-1`; the band-passed spectrogram *is* the fluctuating
part, as with :py:meth:`seismic.correlate.stream.CorrBulk.filter` applied to a
spectrogram).
If ``width`` is not given, it is derived from the quefrency cut-off
``smooth`` (in Hz\ :sup:`-1`) such that the kernel's transfer function drops
to 0.5 at ``smooth``, the same point as for the zero-phase Butterworth
filter. For the Gaussian, this gives
:math:`\sigma = \sqrt{\ln 2 / 2} / (\pi q) \approx 0.19` Hz for
:math:`q = 1` Hz\ :sup:`-1`. The Butterworth filter can ring on spectra with
a large dynamic range (e.g., the microseism peak) and produce a negative
smooth part, which the normalisation (eq. 12) cannot handle; these bins are
set to zero.

The ``averaging`` option controls how the short-time spectra are averaged
within one dv/v time window (and over ``n_avg`` windows). The default
``'median'`` is robust against transients such as earthquakes, which
otherwise dominate the linear mean of the amplitudes in their time window.
For cross-spectra, the median is taken of the real and the imaginary part
separately. Use ``'mean'`` for the plain average of eq. 16 in
Sens-Schoenfelder (2026).

Further options of the spectrogram computation:

* ``amplitude_average``: what is averaged over the ``n_avg`` windows of one
  column, the ``'power'`` spectra (default) or the ``'amplitude'`` spectra.
  Only has an effect for ``n_avg > 1``.
* ``taper``: the taper of the short-time windows, anything accepted by
  :py:func:`scipy.signal.get_window`, e.g. ``'hann'`` (default) or
  ``('tukey', 0.1)`` for a cosine taper over 5 % of the window at each end.
* ``mult``: zero padding of the short-time FFT by an integer factor. This
  refines the frequency sampling (and raises the largest resolvable
  quefrency); the FFT length is rounded up to the next fast length.
  The spectrum of a window of the length ``win_len`` contains fluctuations up
  to the quefrency ``win_len``, but without padding only quefrencies up to
  ``win_len / 2`` are resolved. The stretching then interpolates an
  undersampled spectrum, which pulls the dv/v towards zero (values pinned at
  exactly 0) and increases its scatter. ``mult: 4`` avoids this (a warning
  is issued when the fluctuations are undersampled); alternatively, restrict
  the fluctuations with the ``'bandpass'`` split to quefrencies well below
  ``win_len / 2``.
* ``fmax``: crop the spectrograms above this frequency (in Hz) before they
  are averaged and stored, which saves memory and disk space.
* ``workers``, ``dtype``, ``chunk_size``: performance settings of the FFT
  (number of parallel FFT workers, ``-1`` for all cores; ``'float32'`` or
  ``'float64'`` input; number of windows transformed at once). The FFT
  uses :py:func:`scipy.fft.rfft` on strided views of the data without
  copying the windows. With ``float32`` (default) it is faster than
  with ``float64`` and changes the dv/v by much less than one stretch
  step. For ``combinations: 'same_station'``, the spectra of every channel
  are computed once and all channel pairs are formed from them.

Inter-station cross-spectra
+++++++++++++++++++++++++++

.. warning::

    Inter-station cross-spectra are experimental. So far they have only been
    tested on synthetic data and on the channels of a single station.
    Results for real station pairs have not been validated yet.

With ``combinations: 'between_stations'``, the Spectroscope computes the
cross-spectrogram (eq. 16) of every pair of channels that belong to two
different stations, e.g., for networks with spatially varying velocity
changes (sec. 6.1 in Sens-Schoenfelder, 2026). The pairs can be restricted
with ``xcombinations`` in the ``spec`` block, using the same syntax as
``co.xcombinations`` (``NET0-NET1.STA0-STA1`` or
``NET0-NET1.STA0-STA1.CHA0-CHA1``). The results are stored and processed
like same-station cross-spectra, with combination codes in the file names
(e.g., ``X9-X9.IR1-IR2.-.HHZ-HHZ.h5``), so
:py:meth:`~seismic.spectroscopy.spectroscope.Spectroscope.compute_velocity_change`
and the bulk computation work unchanged.

.. code-block:: yaml

    spec:
        combinations : 'between_stations'
        n_avg : 8
        # optional: only these station pairs
        # xcombinations : ['X9-X9.IR1-IR2', 'X9-X9.IR1-IR3']

* The complex cross-spectra are averaged over ``n_avg`` windows *before*
  the modulus is taken. For ``n_avg: 1``, the modulus is simply the product
  of the two amplitude spectra and the inter-station phase is lost, so
  choose ``n_avg > 1`` (a warning is issued otherwise).
* The short-time windows of all stations lie on one common grid that starts
  at the beginning of each day, so the window spectra of every channel are
  computed once per day and all pairs are formed from them. Only groups of
  ``n_avg`` windows that are complete at both stations are used. A
  sub-sample time offset between two stations only adds a constant phase to
  the cross-spectrum and does not change its modulus.
* The work is distributed over the MPI ranks by day; every rank holds the
  window spectra of all channels for one day (about 14 MB per channel and
  day at 20 Hz with 102.4 s windows and 50 % overlap; less with ``fmax``),
  and rank 0 writes the results (buffered with ``write_buffer_mb``).
* Pairs and days that are already in the database are skipped, as for the
  single-station spectrograms.

The ``normalisation`` option selects how the fluctuating part is normalised
before the stretch measurement: ``'eq12'`` (default, see above) or
``'energy'``, which divides every spectrum by its RMS in the band
``normalisation_band`` (default: [``freq_min``, ``freq_max``]), i.e., one
scalar per time step.

.. note::

    **Preprocessing.** The spectroscopy works on the raw (detrended and
    resampled) data. Unlike for noise correlations, a one-bit normalisation
    is not needed and did not improve the results in our tests (see section
    6 of the :doc:`spectroscopy tutorial <../tutorials/spectroscopy>`): the
    median over many short-time spectra already
    suppresses transients, and the clipping of the one-bit normalisation
    adds broadband noise and partly whitens the spectrum, which weakens the
    spectral fluctuations that the method measures.

Start the Computation
+++++++++++++++++++++

The computation is handled by the
:py:class:`~seismic.spectroscopy.spectroscope.Spectroscope` object in two
steps: first the spectrograms are computed from the raw waveform archive,
then the velocity changes are measured. Both steps can be distributed over
MPI ranks. A driver script could look like this:

.. code-block:: python
    :caption: spectroscopy.py
    :linenos:

    import os
    # This tells numpy to only use one thread
    # As we use MPI this is necessary to avoid oversubscribing threads
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

    from seismic.spectroscopy.spectroscope import Spectroscope

    yaml_f = 'params.yaml'
    s = Spectroscope(yaml_f)
    s.compute_spectra()
    s.compute_velocity_change_bulk()

and can be started with MPI:

.. code-block:: bash

    mpirun -n $number_of_cores python $path_to_file/spectroscopy.py

**Parallelisation.** The spectrograms are computed day by day and station by
station. If there are at least as many stations as MPI ranks, every rank
computes all days of its stations and writes their files itself (one file
per channel or channel pair); the stations are distributed such that every
rank has a similar number of station-days. With fewer stations than ranks,
the station-days are distributed over all ranks and rank 0 collects and
writes them, one station-day per rank at a time. In both cases, the writing
rank buffers the spectrograms and writes them once ``write_buffer_mb``
(default 1024 MB) is reached, so the memory per rank is about this cap plus
one station-day, independent of the number of ranks and stations.

**Extending a database.** As for the correlations, spectrograms that are
already in the output files are not computed again: a database can be
extended (or an interrupted computation be continued) by simply running
:py:meth:`~seismic.spectroscopy.spectroscope.Spectroscope.compute_spectra`
again. This works per channel (or channel pair), so components that are
added later are computed for the days that already exist. If the existing
files were computed with different processing options, a
:py:class:`PermissionError` is raised before the computation starts, unless
``allow_different_params`` is set to ``True``.

The results are stored as :py:class:`~seismic.monitor.dv.DV` objects with
``method='spectral'`` in the folder defined by ``dv_subdir``. They can be
read, plotted, and post-processed exactly like the dv/v objects of the
time-domain method. See also the
:doc:`spectroscopy tutorial <../tutorials/spectroscopy>` (the Jupyter
notebook ``examples/spectroscopy.ipynb``).
