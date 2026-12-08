Ambient Noise Spectroscopy
--------------------------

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
   taken (eq. 16 of the paper); for single channels the power is averaged.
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
   spectrum.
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
        # 'single' or 'same_station' (cross-spectra of channel pairs)
        combinations : 'single'
        remove_response : False
        # Split of the spectrum into the smooth and the fluctuating part
        split :
            method : 'gaussian'
            args :
                smooth : 1.0        # quefrency cut-off in Hz^-1
        # frequency band in Hz used for the dv/v measurement
        freq_min : 1.5
        freq_max : 5.0
        stretch_range : 0.03
        stretch_steps : 1001
        # Reference extraction, same semantics as dv.dt_ref
        dt_ref : {'win_inc' : 0, 'method': 'mean', 'percentile': 50}

The calendar time windows of the dv/v measurements (``start_date``,
``end_date``, ``win_len``, and ``date_inc``) are taken from the ``dv`` block
unless they are defined in the ``spec`` block itself.

The ``split`` method can be ``'gaussian'`` (default; :math:`A_s` is ``A``
smoothed with a Gaussian of the standard deviation ``width`` in Hz),
``'butterworth'`` (zero-phase Butterworth filters; :math:`A_s` is low-passed
at the quefrency ``smooth``, :math:`A_f` is the remainder), or
``'moving_average'`` (:math:`A_s` is the moving average over ``width`` in Hz).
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
    # As we use MPI this is necessary to avoid overascribing threads
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

    from seismic.spectroscopy.spectroscope import Spectroscope

    yaml_f = 'params.yaml'
    s = Spectroscope(yaml_f)
    s.compute_spectra()
    s.compute_velocity_change_bulk()

and can be started with MPI:

.. code-block:: bash

    mpirun -n $number_of_cores python $path_to_file/spectroscopy.py

The results are stored as :py:class:`~seismic.monitor.dv.DV` objects with
``method='spectral'`` in the folder defined by ``dv_subdir``. They can be
read, plotted, and post-processed exactly like the dv/v objects of the
time-domain method. See also the
`spectroscopy tutorial <../tutorials/spectroscopy>`_.
