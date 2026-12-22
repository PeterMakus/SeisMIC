'''
Manages the file format and class for correlations.

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
   Peter Makus (makus@gfz-potsdam.de)

Created: Friday, 16th April 2021 03:21:30 pm
Last Modified: Monday, 14th December 2026 09:24:39 am
'''
import fnmatch
import glob
import os
import re
from typing import List
import warnings
from copy import deepcopy

import numpy as np
# from numpy.core.fromnumeric import compress
from obspy.core.utcdatetime import UTCDateTime
from obspy.core import Stats
import h5py

from seismic.correlate.stats import (
    HEADER_CONVENTION_LEGACY_MARKER, HEADER_CONVENTION_MARKER,
    HEADER_CONVENTION_SINCE)
from seismic.correlate.stream import CorrStream, CorrTrace
import seismic.utils.miic_utils as mu
from seismic.utils.availability import rows_to_table

hierarchy = '/{tag}/{network}/{station}/{location}/' \
    + '{channel}/{corr_st}/{corr_et}'
h5_FMTSTR = os.path.join(
    "{dir}", "{network}.{station}.{location}.{channel}.h5")

#: Number of samples read per chunk while the full-trace absolute maximum is
#: accumulated for the lag-windowed read
#: (:func:`~seismic.db.corr_hdf5.DBHandler._get_data_lag_window`). Only one
#: chunk of one trace resides in memory at a time.
_ABSMAX_CHUNK = 1 << 20

#: The lag-windowed read adjusts ``start_lag`` of every trace to the first
#: read sample. Downstream, sample indices are recovered through expressions
#: of the form ``floor(lag * sampling_rate)``, which are ill-conditioned
#: when the true index falls onto an integer. This tiny *relative* safety
#: margin shifts ``start_lag`` by far less than a sample interval
#: (``~1e-6 * lag`` seconds) while keeping those floors reliably on the
#: intended side of the integer sample indices.
_LAG_INDEX_EPS = 1e-6


class DBHandler(h5py.File):
    """
    The actual file handler of the hdf5 correlation files.

    .. warning::

        **Should not be accessed directly. Access
        :class:`~seismic.db.corr_hdf5.CorrelationDataBase` instead.**

    Child object of :class:`h5py.File` and inherits all its attributes and
    functions in addition to functions that are particularly useful for noise
    correlations.
    """
    def __init__(self, path, mode, compression, co, force):
        super(DBHandler, self).__init__(path, mode=mode)
        self._check_header_convention()
        if isinstance(compression, str):
            self.compression = re.findall(r'(\w+?)(\d+)', compression)[0][0]
            if self.compression != 'gzip':
                raise ValueError(
                    'Compression of type %s is not supported.'
                    % self.compression)
            self.compression_opts = int(
                re.findall(r'(\w+?)(\d+)', compression)[0][1])
            if self.compression_opts not in np.arange(1, 10, 1, dtype=int):
                ii = np.argmin(abs(
                    np.arange(1, 10, 1, dtype=int) - self.compression_opts))
                self.compression_opts = np.arange(1, 10, 1, dtype=int)[ii]
                warnings.warn(
                    'Chosen compression level is not available for %s. \
%s Has been chosen instead (closest)' % (
                        self.compression, str(self.compression_opts)))
        else:
            self.compression = None
            self.compression_opts = None

        # check out the processing that was done on the correlations. Different
        # data will not be allowed
        if co is not None:
            try:
                co_old = self.get_corr_options()
                if co_old != co_to_hdf5(co) and not force:
                    try:
                        diff = {k: (v, co_old[k]) for k, v in co_to_hdf5(
                            co).items() if v != co_old[k]}
                    except KeyError as e:
                        raise PermissionError(
                            f'One option is not defined in new dict. {e}'
                        )
                    raise PermissionError(
                        f'The output file {path} already exists and contains'
                        ' data with'
                        ' different processing parameters. Differences are:'
                        '\nFirst: New parameters; Second: Old parameters'
                        f'\n{diff}'
                    )
            except KeyError:
                self.add_corr_options(co)

    def _close(self):
        self.close()

    def _check_header_convention(self):
        """
        Mark files written by SeisMIC >= 0.8.0 and warn when opening a file
        that predates the header convention change.

        Since SeisMIC 0.8.0, the geographical headers ``stla``/``stlo``/
        ``stel`` and ``evla``/``evlo``/``evel`` of correlation traces follow
        the convention that the FIRST station in the combination id
        (``NET0.ST0``) is the virtual event (see
        :class:`~seismic.correlate.stats.CorrStats`).
        Files written by older versions store the inverse definition and are
        not distinguishable by their headers alone. Hence, new files are
        marked with :data:`~seismic.correlate.stats.HEADER_CONVENTION_MARKER`,
        legacy files opened in write mode are marked as ``'<0.8.0'`` (so the
        warning fires only once per file), and opening a legacy file in read
        mode raises a warning.
        """
        # Guard only the initial attribute probe: file handlers that are
        # not fully initialized (e.g., tests that patch
        # h5py.File.__init__) raise here. The warn-and-mark logic below
        # runs unguarded so that genuine attribute errors surface.
        try:
            has_marker = 'header_convention' in self.attrs
        except (AttributeError, KeyError):
            # The check is purely informational and must never prevent
            # opening the database.
            return
        if has_marker:
            return
        if len(self):
            # File contains data, but no marker: it was written by
            # SeisMIC < 0.8.0
            warnings.warn(
                f'The correlation file {self.filename} does not contain '
                f'a header convention marker and was most likely written '
                f'by SeisMIC < {HEADER_CONVENTION_SINCE}. In versions < '
                f'{HEADER_CONVENTION_SINCE}, the geographical headers '
                'stla/stlo/stel and evla/evlo/evel use the INVERSE '
                'definition (the second station of the combination is '
                f'the virtual event). SeisMIC >= '
                f'{HEADER_CONVENTION_SINCE} '
                'interprets them with the new definition. See the '
                'CorrStats docstring for details.',
                UserWarning)
            if self.mode != 'r':
                # Record the legacy convention so that this warning is
                # emitted only once for this file
                self.attrs['header_convention'] = (
                    HEADER_CONVENTION_LEGACY_MARKER)
        elif self.mode != 'r':
            # Fresh file: mark it as following the 0.8.0 convention
            self.attrs['header_convention'] = HEADER_CONVENTION_MARKER

    def add_corr_options(self, co: dict):
        sco = str(co_to_hdf5(co))
        ds = self.create_dataset('co', data=np.empty(1))
        ds.attrs['co'] = sco

    def add_correlation(
            self, data: CorrTrace | CorrStream, tag='subdivision'):
        """
        Add correlation data to the hdf5 file. Can be accessed using the
        :func:`~seismic.db.corr_hdf5.DBHandler.get_data()` method.

        :param data: Data to save. Either a
            :class:`~seismic.correlate.correlate.CorrTrace` object or a
            :class:`~seismic.correlate.correlate.CorrStream` holding one or
            several traces.
        :type data: CorrTrace or CorrStream
        :param tag: The tag that the data should be saved under. By convention,
            unstacked correlations are saved with the tag `'subdivision'`,
            whereas stacks are saved with the tag `stack_$stacklen$`, where
            $stacklen$ is to be replaced by the length of the stack in seconds.
        :raises TypeError: for wrong data type.
        """
        if not isinstance(data, CorrTrace) and\
                not isinstance(data, CorrStream):
            raise TypeError('Data has to be either a \
:class:`~seismic.correlate.correlate.CorrTrace` object or a \
:class:`~seismic.correlate.correlate.CorrStream` object')

        if isinstance(data, CorrTrace):
            data = [data]

        for tr in data:
            st = tr.stats
            path = hierarchy.format(
                tag=tag,
                network=st.network, station=st.station, channel=st.channel,
                location=st.location,
                corr_st=st.corr_start.format_fissures(),
                corr_et=st.corr_end.format_fissures())
            try:
                ds = self.create_dataset(
                    path, data=tr.data, compression=self.compression,
                    compression_opts=self.compression_opts)
                convert_header_to_hdf5(ds, st)
            except ValueError:
                warnings.warn("The dataset %s is already in file and will be \
omitted." % path, category=UserWarning)

    def remove_data(
        self, network: str, station: str, location: str, channel: str,
            tag: str, corr_start: UTCDateTime | str):
        """
        Deletes the correlation from the file.

        :param network: network comb string
        :type network: str
        :param station: station comb string
        :type station: str
        :param location: location combination code
        :type location: str
        :param channel: channel comb string
        :type channel: str
        :param tag: tag
        :type tag: str
        :param corr_start: Correlation Start, may either be a UTCDateTime
            object or a string. String is allowed to contain wildcards.
        :type corr_start: UTCDateTime | str
        :raises TypeError: if corr_start is not string or UTCDateTime
        """
        if '*' in network+station+channel+location:
            raise ValueError(
                'Network, Station, location, and channel '
                'code may not contain wildcards.'
            )
        # Make sure the request is structured correctly
        network, station, location, channel \
            = mu.sort_combinations_alphabetically(
                network, station, location, channel)

        if isinstance(corr_start, UTCDateTime):
            corr_start = corr_start.format_fissures()
        elif not isinstance(corr_start, str):
            raise TypeError(
                'corr_start has to be either a string, in which case it '
                'has to be given in fissures format, or a UTCDateTime object.'
                f' Is {type(corr_start)}.'
            )
        path = hierarchy.format(
            tag=tag, network=network, station=station, channel=channel,
            location=location, corr_st=corr_start, corr_et='*')
        while path[-2:] == '/*':
            path = path[:-2]
        # Extremely ugly way of changing the path
        if '*' not in path and '?' not in path:
            try:
                del self[path]
            except KeyError:
                warnings.warn(f'requested dataset {path} not found')
            return
        # Now, we need to differ between the fnmatch pattern and the actually
        # accessed path
        path = path.replace('?', '*')
        pattern = path.replace('/*', '*')
        for sst in self.get_available_starttimes(
                network, station, tag, location, channel)[channel]:
            subpath = hierarchy.format(
                tag=tag, network=network, station=station, channel=channel,
                location=location,
                corr_st=sst, corr_et='')[:-1]
            if fnmatch.fnmatch(subpath, pattern):
                del self[subpath]

    def get_corr_options(self) -> dict:
        try:
            sco = str(self['co'].attrs['co'])

            # Run once more through co_to_hdf5 to account for
            # correlations that have been computed with older versions
            co = co_to_hdf5(mu.literal_eval_with_numpy_scalars(sco))
        except KeyError:
            raise KeyError('No correlation options in file')
        return co

    def get_data(
        self, network: str, station: str, location: str, channel: str,
        tag: str, corr_start: UTCDateTime = None,
            corr_end: UTCDateTime = None) -> CorrStream:
        """
        Returns a :class:`~seismic.correlate.correlate.CorrStream` holding
        all the requested data.

        .. note::

            Wildcards are allowed for all parameters.

        :param network: network (combination), e.g., IU-YP
        :type network: str
        :param station: station (combination), e.g., HRV-BRK
        :type station: str
        :param channel: channel (combination), e.g., BZ-BR
        :type channel: str
        :param corr_start: starttime of the time windows used to computed this
            correlation, defaults to None
        :type corr_start: UTCDateTime, optional
        :param corr_end: endtime of the time windows used to computed this
            correlation, defaults to None
        :type corr_end: UTCDateTime, optional
        :return: a :class:`~seismic.correlate.correlate.CorrStream` holding
            all the requested data.
        :rtype: CorrStream
        """
        # Make sure the request is structured correctly
        network, station, location, channel =\
            mu.sort_combinations_alphabetically(
                network, station, location, channel)

        if isinstance(corr_start, UTCDateTime):
            corr_start = corr_start.format_fissures()
        else:
            try:
                corr_start = UTCDateTime(corr_start).format_fissures()
            except (ValueError, TypeError):
                warnings.warn(
                    'Correlation start is not a valid UTCDateTime object. '
                    'Set to *')
                corr_start = '*'
        if isinstance(corr_end, UTCDateTime):
            corr_end = corr_end.format_fissures()
        else:
            try:
                corr_end = UTCDateTime(corr_end).format_fissures()
            except (ValueError, TypeError):
                warnings.warn(
                    'Correlation end is not a valid UTCDateTime object. '
                    'Set to *')
                corr_end = '*'
        path = hierarchy.format(
            tag=tag, network=network, station=station, channel=channel,
            location=location,
            corr_st=corr_start, corr_et=corr_end)
        # Extremely ugly way of changing the path
        if '*' not in path and '?' not in path:
            data = np.array(self[path])
            header = read_hdf5_header(self[path])
            return CorrStream(CorrTrace(data, _header=header))
        # Now, we need to differ between the fnmatch pattern and the actually
        # accessed path
        path = path.replace('?', '*')
        pattern = path.replace('/*', '*')
        path = path.split('*')[0]
        return all_traces_recursive(self[path], CorrStream(), pattern)

    def _get_first_header(
        self, network: str, station: str, location: str, channel: str,
            tag: str) -> Stats | None:
        """
        Header of the first correlation of the requested combination
        **without reading any data**.

        This is a cheap way to access metadata (e.g., the inter-station
        distance or the sampling rate) before deciding which parts of the
        data base have to be read. The iteration order matches
        :meth:`~seismic.db.corr_hdf5.DBHandler.get_data`, so the returned
        header corresponds to ``get_data(...)[0].stats``.

        :param network: network (combination), e.g., IU-YP
        :type network: str
        :param station: station (combination), e.g., HRV-BRK
        :type station: str
        :param location: location (combination), e.g., 00-00
        :type location: str
        :param channel: channel (combination), e.g., BZ-BR
        :type channel: str
        :param tag: Tag of the data in the file
        :type tag: str
        :return: The header of the first correlation, or ``None`` if the
            data base contains no data for this combination.
        :rtype: Stats or None
        """
        group = self._get_channel_group(network, station, location, channel,
                                        tag)
        if group is None:
            return None
        for st_group in group.values():
            if not isinstance(st_group, h5py._hl.group.Group):
                continue
            for ds in st_group.values():
                if isinstance(ds, h5py.Dataset):
                    return read_hdf5_header(ds)
        return None

    def _get_channel_group(
        self, network: str, station: str, location: str, channel: str,
            tag: str) -> h5py._hl.group.Group | None:
        """
        Group of all correlations for one channel combination
        (``/{tag}/{network}/{station}/{location}/{channel}``).
        """
        # Make sure the request is structured correctly
        network, station, location, channel =\
            mu.sort_combinations_alphabetically(
                network, station, location, channel)
        path = hierarchy.format(
            tag=tag, network=network, station=station, channel=channel,
            location=location, corr_st='', corr_et='')
        path = path.rstrip('/')
        try:
            return self[path]
        except KeyError:
            return None

    def _get_data_lag_window(
            self, network: str, station: str, location: str, channel: str,
            tag: str, half_len: float,
            normtype: str = 'absmax') -> CorrStream:
        """
        Read only the lags ``|lag| <= half_len`` of all correlations of the
        requested combination and normalise them on the fly.

        This is the memory-efficient reader used by
        :meth:`~seismic.monitor.monitor.Monitor.compute_velocity_change`,
        which only evaluates correlations within a finite lapse time window:
        instead of materialising full traces of ``2 * lengthToSave`` samples,
        only a window of ``2 * half_len`` seconds around the zero lag is
        read (via h5py slicing) and every trace is normalised while reading.

        The normalisation is bitwise identical to
        :func:`~seismic.monitor.post_corr_process.corr_mat_normalize` with
        ``normtype='absmax'`` applied to the **full** traces: the absolute
        maximum is accumulated from streamed chunks of the dataset (the
        maximum operation is exact and order-independent), while only one
        chunk of one trace resides in memory at a time.

        :note:: Wildcards are not supported - pass the exact combination
            codes. Traces are returned with their ``start_lag`` adjusted to
            the first read sample (plus a tiny relative margin, see
            :data:`~seismic.db.corr_hdf5._LAG_INDEX_EPS`), so that the lag
            grid and all downstream sample-index arithmetic stay consistent
            with a full-length read.

        :param network: network (combination), e.g., IU-YP
        :type network: str
        :param station: station (combination), e.g., HRV-BRK
        :type station: str
        :param location: location (combination), e.g., 00-00
        :type location: str
        :param channel: channel (combination), e.g., BZ-BR
        :type channel: str
        :param tag: Tag of the data in the file
        :type tag: str
        :param half_len: Half width of the lag window in seconds. Lags
            ``-half_len <= lag <= half_len`` are read (clamped to the stored
            lag range).
        :type half_len: float
        :param normtype: Normalisation applied while reading. Currently only
            ``'absmax'`` (the norm used by
            :meth:`~seismic.monitor.monitor.Monitor.compute_velocity_change`)
            is implemented.
        :type normtype: str, optional
        :return: a :class:`~seismic.correlate.correlate.CorrStream` holding
            the windowed, normalised correlations.
        :rtype: CorrStream
        """
        group = self._get_channel_group(network, station, location, channel,
                                        tag)
        stream = CorrStream()
        if group is None:
            return stream
        for st_group in group.values():
            if not isinstance(st_group, h5py._hl.group.Group):
                continue
            for ds in st_group.values():
                if not isinstance(ds, h5py.Dataset):
                    continue
                stream.append(
                    _read_lag_window_trace(ds, half_len, normtype))
        return stream

    def get_available_starttimes(
        self, network: str, station: str, tag: str, location: str,
            channel: str | list = '*') -> dict:
        """
        Returns a dictionary with channel codes as keys and available
        correlation starttimes as values.

        ..note::
            Wildcards are only allowed for channel.

        :param network: Network code (combined code, e.g., IU-YP)
        :type network: str
        :param station: Station code (combined)
        :type station: str
        :param tag: Tag
        :type tag: str
        :param location: Combined Location code.
        :type location: str
        :param channel: Channel code (combined), wildcards allowed,
            defaults to '*'
        :type channel: str, optional
        :return: A dictionary holding the available starttimes for each channel
            combination
        :rtype: dict
        """
        path = hierarchy.format(
            tag=tag, network=network, station=station, channel=channel,
            location=location,
            corr_st='*', corr_et='*')
        out = {}
        if isinstance(channel, str):
            if '*' not in channel:
                path = '/'.join(path.split('/')[:-2])
                try:
                    out[channel] = list(self[path].keys())
                except KeyError:
                    pass
                return out
            channel = [channel]
        path = '/'.join(path.split('/')[:-3])
        for ch in channel:
            for match in fnmatch.filter(self[path].keys(), ch):
                out[match] = list(self['/'.join([path, match])].keys())
        return out

    def get_available_channels(
        self, tag: str, network: str, station: str,
            location: str) -> List[str]:
        """
        Returns a list of all available channels (i.e., their combination
        codes) in this file.

        :param tag: The tag that this data was save as.
        :type tag: str
        :param network: Network combination code in the form `net0-net1`
        :type network: str
        :param station: Network combination code in the form `stat0-stat1`
        :type station: str
        :param location: Location combination code
        :type location: str
        :return: A list of all channel combinations.
        :rtype: List[str]
        """
        path = hierarchy.format(
            tag=tag, network=network, station=station, location=location,
            channel='*', corr_st='*', corr_et='*')
        path = path.split('*')[0]
        try:
            return list(self[path].keys())
        except KeyError:
            # No channels available
            return []


class CorrelationDataBase(object):
    """
    Base class to handle the hdf5 files that contain noise correlations.
    """
    def __init__(
        self, path: str, corr_options: dict = None, mode: str = 'a',
            compression: str = 'gzip3', _force: bool = False):
        """
        Access an hdf5 file holding correlations. The resulting file can be
        accessed using all functionalities of
        `h5py <https://www.h5py.org/>`_ (for example as a dict).

        :param path: Full path to the file
        :type path: str
        :param corr_options: The dictionary holding the parameters for the
            correlation. If set to `None`. The mode will be set to read-only
            `= 'r'`. Defaults to None.
        :type corr_options: dict or None
        :param mode: Mode to access the file. Options are: 'a' for all, 'w' for
            write, 'r+' for writing in an already existing file, or 'r' for
            read-only , defaults to 'a'.
        :type mode: str, optional
        :param compression: The compression algorithm and compression level
            that the arrays should be saved with. 'gzip3' tends to perform
            well, else you could choose 'gzipx' where x is a digit between
            1 and 9 (i.e., 9 is the highest compression) or None for fastest
            performance, defaults to 'gzip3'.
        :type compression: str, optional
        :param _force: allow different correlation options, defaults to False
        :type _force: bool, optional

        .. warning::

            **Access only through a context manager (see below):**

            >>> with CorrelationDataBase(myfile.h5) as cdb:
            >>>     type(cdb)  # This is a DBHandler
            <class 'seismic.db.corr_hdf5.DBHandler'>

        Example::

            >>> with CorrelationDataBase(
                        '/path/to/db/XN-XN.NEP06-NEP06.h5') as cdb:
            >>>     # find the available tags for existing db
            >>>     print(list(cdb.keys()))
            ['co', 'recombined', 'stack_86398', 'subdivision']
            >>>     # find available channels with tag subdivision
            >>>     print(cdb.get_available_channels(
            >>>         'subdivision', 'XN-XN', 'NEP06-NEP06'))
            ['HHE-HHN', 'HHE-HHZ', 'HHN-HHZ']
            >>>     # Get Data from all times, specific channel and tag
            >>>     st = cdb.get_data(
            >>>         'XN-XN', 'NEP06-NEP06', 'HHE-HHN', 'subdivision')
            >>> print(st.count())
            250
        """

        if corr_options is None and mode != 'r' and not _force:
            mode = 'r'
            warnings.warn(
                'Opening Correlation Databases without providing a correlation'
                + ' options dictionary is only allowed in read only mode.\n'
                + 'Setting mode read only `r`....')
        # Create / read file
        if not path.split('.')[-1] == 'h5':
            path += '.h5'
        self.path = path
        self.mode = mode
        self.compression = compression
        self.co = corr_options
        self.force = _force

    def __enter__(self) -> DBHandler:
        self.db_handler = DBHandler(
            self.path, self.mode, self.compression, self.co, self.force)
        return self.db_handler

    def __exit__(self, exc_type, exc_value, tb) -> None | bool:
        self.db_handler._close()
        if exc_type is not None:
            return False


def all_traces_recursive(
    group: h5py._hl.group.Group, stream: CorrStream,
        pattern: str) -> CorrStream:
    """
    Recursively, appends all traces in a h5py group to the input stream.
    In addition this will check whether the data matches a certain pattern.

    :param group: group to search through
    :type group: class:`h5py._hl.group.Group`
    :param stream: Stream to append the traces to
    :type stream: CorrStream
    :param pattern: pattern for the path in the hdf5 file, see fnmatch for
        details.
    :type pattern: str
    :return: Stream with appended traces
    :rtype: CorrStream
    """
    for v in group.values():
        if isinstance(v, h5py._hl.group.Group):
            all_traces_recursive(v, stream, pattern)
        elif not fnmatch.fnmatch(v.name, pattern) and v.name not in pattern:
            continue
        else:
            stream.append(
                CorrTrace(np.array(v), _header=read_hdf5_header(v)))
    return stream


def _read_lag_window_trace(ds: h5py.Dataset, half_len: float,
                           normtype: str = 'absmax') -> CorrTrace:
    """
    Read one correlation dataset restricted to ``|lag| <= half_len`` and
    normalise it by the absolute maximum of the **full** trace.

    See :meth:`~seismic.db.corr_hdf5.DBHandler._get_data_lag_window` for
    details.
    """
    if normtype != 'absmax':
        raise ValueError(
            "Only normtype 'absmax' is supported for the lag-windowed read."
            f' Is {normtype}.')
    header = read_hdf5_header(ds)
    n = ds.shape[0]
    fs = float(header.sampling_rate)
    # index of the zero-lag sample in the stored trace
    z = int(round(-float(header.start_lag) * fs))
    z = min(max(z, 0), n - 1)
    m = int(np.ceil(half_len * fs))
    # The negative side is read as a guard even for one-sided evaluations:
    # corr_mat_trim removes it later, but the IIR filter of CorrBulk.filter
    # needs data on both sides of the used lag range to avoid edge
    # transients.
    i0 = max(0, z - m)
    i1 = min(n, z + m + 1)

    # Full-trace absmax, accumulated in chunks so that the full-length
    # trace never sits in memory. max() is exact and order-independent, so
    # the result is bitwise identical to corr_mat_normalize's
    # np.max(np.abs(row), axis=1).astype(np.float64).
    absmax = None
    for c0 in range(0, n, _ABSMAX_CHUNK):
        c1 = min(n, c0 + _ABSMAX_CHUNK)
        cmax = np.max(np.abs(ds[c0:c1]))
        absmax = cmax if absmax is None else max(absmax, cmax)
    # corr_mat_normalize: norm[norm == 0] = 1 (NaN passes through)
    if absmax is None or absmax == 0:
        absmax = 1.
    norm = float(absmax)  # exact conversion, also for np.float32 input

    # Exact float32 -> float64 conversion, then the same division as
    # corr_mat_normalize (data / float64 norm -> float64 result)
    data = ds[i0:i1].astype(np.float64) / norm

    # Adjust the header to the first read sample. The tiny relative margin
    # keeps the downstream floor(lag * fs) index arithmetic on the intended
    # side of integer sample indices (see _LAG_INDEX_EPS). end_lag is
    # recomputed automatically from start_lag, npts and the sampling rate.
    sl_true = float(header.start_lag) + i0 / fs
    # shift downwards (start_lag smaller), never upwards
    header['start_lag'] = sl_true - _LAG_INDEX_EPS * (1. + abs(sl_true))
    return CorrTrace(data, _header=header)


def convert_header_to_hdf5(dataset: h5py.Dataset, header: Stats):
    """
    Convert an :class:`~obspy.core.Stats` object and adds it to the provided
    hdf5 dataset.

    :param dataset: the dataset that the header should be added to
    :type dataset: h5py.Dataset
    :param header: The trace's header
    :type header: Stats
    """
    header = dict(header)
    for key in header:
        try:
            if isinstance(header[key], UTCDateTime):
                # convert time to string
                header[key] = header[key].format_fissures()
            dataset.attrs[key] = header[key]
        except TypeError:
            warnings.warn(
                'The header contains an item of type %s. Information\
            of this type cannot be written to an hdf5 file.'
                % str(type(header[key])), UserWarning)
            continue


def read_hdf5_header(dataset: h5py.Dataset) -> Stats:
    """
    Takes an hdft5 dataset as input and returns the header of the CorrTrace.

    :param dataset: The dataset to be read from
    :type dataset: h5py.Dataset
    :return: The trace's header
    :rtype: Stats
    """
    attrs = dataset.attrs
    time_keys = ['starttime', 'endtime', 'corr_start', 'corr_end']
    header = {}
    for key in attrs:
        if key in time_keys:
            try:
                header[key] = UTCDateTime(attrs[key])
            except ValueError as e:
                # temporary fix of obspy's UTCDateTime issue. SHould be removed
                # as soon as they release version 1.23
                # Actually, I can leave it. Obspy 1.23 fixes this issue, but
                # for users with older obspy it's good to be kepy
                if attrs[key][4:8] == '360T':
                    new = list(attrs[key])
                    new[6] = '1'
                    header[key] = UTCDateTime(''.join(new)) - 86400
                else:
                    raise e
        elif key == 'processing':
            header[key] = list(attrs[key])
        else:
            header[key] = attrs[key]
    return Stats(header)


def co_to_hdf5(co: dict) -> dict:
    assert isinstance(co, dict)
    # Drop the bulky keys before the deep copy: the O(N^2) combinations
    # list dominates the copy cost, and this function runs on every
    # database open during the write cycle.
    coc = {k: v for k, v in co.items()}
    for key in [
            'subdir', 'read_start', 'read_end', 'read_len', 'read_inc',
            'combination_method', 'combinations', 'starttime',
            'xcombinations', 'preprocess_subdiv',
            'allow_different_params', 'gpu', 'gpu_mem_gb']:
        coc.pop(key, None)
    coc = deepcopy(coc)
    coc['corr_args'].pop('combinations', None)
    coc['subdivision'].pop('recombine_subdivision', None)
    coc['subdivision'].pop('delete_subdivision', None)
    try:
        [coc['preProcessing'].remove(step) for step in coc['preProcessing']
            if 'stream_mask_at_utc' in step['function']]
    except KeyError:
        pass
    return coc


def get_correlation_availability(
    path: str, tag: str = '*', network: str = '*', station: str = '*',
    location: str = '*', channel: str = '*',
    starttime: UTCDateTime | None = None, endtime: UTCDateTime | None = None,
        as_dataframe: bool = False):
    """
    Table of the correlations available in one or several correlation
    databases (hdf5 files).

    Only the group names inside the hdf5 files are read (neither the data
    nor the headers), so this is fast even for large databases.

    All codes are combined codes (e.g., ``'XN-XN'`` for network) and may
    contain wildcards.

    :param path: Directory holding the correlation files (i.e., the
        ``subdir`` of the correlation options), a single file, or a glob
        pattern matching several files.
    :type path: str
    :param tag: Tag, e.g. ``'subdivision'`` or ``'stack_86398'``,
        defaults to '*'
    :type tag: str, optional
    :param network: Combined network code, defaults to '*'
    :type network: str, optional
    :param station: Combined station code, defaults to '*'
    :type station: str, optional
    :param location: Combined location code, defaults to '*'
    :type location: str, optional
    :param channel: Combined channel code, defaults to '*'
    :type channel: str, optional
    :param starttime: Ignore correlations ending before this time,
        defaults to None
    :type starttime: UTCDateTime | None, optional
    :param endtime: Ignore correlations starting after this time,
        defaults to None
    :type endtime: UTCDateTime | None, optional
    :param as_dataframe: Return a :class:`pandas.DataFrame` (requires
        pandas) instead of a list of dictionaries. Defaults to False.
    :type as_dataframe: bool, optional
    :return: One row per correlation window with the columns ``file``,
        ``tag``, ``network``, ``station``, ``location``, ``channel``,
        ``starttime`` and ``endtime``.
    :rtype: List[dict] or pandas.DataFrame

    .. seealso::
        :func:`~seismic.plot.plot_availability.plot_correlation_availability`
        and :meth:`DBHandler.get_corr_options` for the processing parameters
        stored in each file.
    """
    if os.path.isdir(path):
        files = glob.glob(h5_FMTSTR.format(
            dir=path, network=network, station=station, location=location,
            channel=channel))
    else:
        files = glob.glob(path)
    rows = []
    for f in sorted(files):
        try:
            h5 = h5py.File(f, 'r')
        except OSError:
            warnings.warn(f'Could not open {f}. Skipping.')
            continue
        with h5:
            for tg in fnmatch.filter(h5.keys(), tag):
                if tg == 'co' or not isinstance(h5[tg], h5py.Group):
                    continue
                for path_, cst, cet in _walk_corr_groups(
                        h5[tg], [network, station, location, channel]):
                    try:
                        cst, cet = UTCDateTime(cst), UTCDateTime(cet)
                    except Exception:
                        continue
                    if (starttime is not None and cet <= starttime) or (
                            endtime is not None and cst >= endtime):
                        continue
                    rows.append(dict(
                        file=f, tag=tg, network=path_[0], station=path_[1],
                        location=path_[2], channel=path_[3],
                        starttime=cst, endtime=cet))
    return rows_to_table(rows, as_dataframe)


def _walk_corr_groups(group: h5py.Group, patterns: List[str], codes=()):
    """
    Yield (codes, corr_st, corr_et) for all correlations below ``group``
    (a tag group), filtering the net/stat/loc/cha levels by ``patterns``.
    """
    if patterns:
        for key in fnmatch.filter(group.keys(), patterns[0]):
            sub = group[key]
            if isinstance(sub, h5py.Group):
                yield from _walk_corr_groups(
                    sub, patterns[1:], codes + (key,))
        return
    # group is the channel group: corr_st/corr_et
    for cst, sub in group.items():
        if isinstance(sub, h5py.Group):
            for cet in sub.keys():
                yield codes, cst, cet
