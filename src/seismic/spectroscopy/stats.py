'''
Header container for ambient noise spectroscopy.

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Friday, 5th December 2026 10:00:00 am
'''
from seismic.correlate.stats import CorrStats


class SpecStats(CorrStats):
    """
    The spectral counterpart of :class:`~seismic.correlate.stats.CorrStats`.

    It inherits all functionality from :class:`CorrStats`, but the lag time
    axis of correlations is replaced by the frequency axis of the spectrum:

    * ``sampling_rate`` is the frequency spacing :math:`\\Delta f` in Hz
    * ``start_lag`` is the lowest frequency of the spectrogram (0 Hz for
      spectra computed with an rFFT)
    * ``end_lag`` is the highest frequency of the spectrogram

    .. note::

        Spectral DV objects are saved and read with the same functions as
        correlation-based DVs (i.e., they are read back as
        :class:`~seismic.correlate.stats.CorrStats` objects). This class
        mainly serves the purpose of documenting the changed meaning of the
        axis-related headers and remains fully backwards compatible.
    """
    pass
