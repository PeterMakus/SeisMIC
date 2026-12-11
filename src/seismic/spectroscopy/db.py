'''
Manages the file format and class for amplitude and cross-spectrograms.

The layout is modelled after :mod:`seismic.db.corr_hdf5`: One hdf5 file per
channel (or channel pair). Each continuous chunk of data (e.g., one day)
is stored as one dataset containing the spectrogram, its frequency axis,
and the start times of its columns.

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
import re
import warnings

import h5py
import numpy as np

import seismic.utils.miic_utils as mu

spec_hierarchy = '/{tag}/{network}/{station}/{location}/{channel}/{time}'
spec_FMTSTR = os.path.join(
    "{dir}", "{network}.{station}.{location}.{channel}.h5")


class SpecDBHandler(h5py.File):
    """
    The actual file handler of the hdf5 spectrogram files.

    .. warning::

        **Should not be accessed directly. Access
        :class:`~seismic.spectroscopy.db.SpectrogramDataBase` instead.**

    Child object of :class:`h5py.File` and inherits all its attributes and
    functions in addition to functions that are particularly useful for
    ambient noise spectroscopy.
    """
    def __init__(self, path, mode, compression, options, force):
        super().__init__(path, mode=mode)
        if isinstance(compression, str):
            self.compression = re.findall(r'(\w+?)(\d+)', compression)[0][0]
            if self.compression != 'gzip':
                raise ValueError(
                    'Compression of type %s is not supported.'
                    % self.compression)
            self.compression_opts = int(
                re.findall(r'(\w+?)(\d+)', compression)[0][1])
        else:
            self.compression = None
            self.compression_opts = None

        # check out the processing that was done on the spectrograms.
        # Different data will not be allowed
        if options is not None:
            try:
                old = self.get_options()
                if old != options and not force:
                    diff = {k: (v, old[k]) for k, v in options.items()
                            if v != old.get(k)}
                    raise PermissionError(
                        f'The output file {path} already exists and contains'
                        ' data with different processing parameters. '
                        'Differences are:\nFirst: New parameters; '
                        f'Second: Old parameters\n{diff}'
                    )
            except KeyError:
                self.add_options(options)

    def _close(self):
        self.close()

    def add_options(self, options: dict):
        """
        Save the processing options of the spectrogram computation to the
        file.

        :param options: The options dictionary.
        :type options: dict
        """
        ds = self.create_dataset('spec', data=np.empty(1))
        ds.attrs['options'] = str(options)

    def get_options(self) -> dict:
        """
        Returns the processing options that were used to compute the
        spectrograms in this file.

        :raises KeyError: If no options are stored in the file.
        :return: The options dictionary.
        :rtype: dict
        """
        try:
            return mu.literal_eval_with_numpy_scalars(
                self['spec'].attrs['options'])
        except KeyError:
            raise KeyError('No spectrogram options in file')

    def add_spectrogram(
        self, data: np.ndarray, freqs: np.ndarray, times: np.ndarray,
        network: str, station: str, location: str, channel: str,
            tag: str = 'spectrogram'):
        """
        Add a spectrogram to the hdf5 file. It can be accessed using the
        :func:`~seismic.spectroscopy.db.SpecDBHandler.get_spectrogram()`
        method.

        :param data: The spectrogram with the frequency axis as first axis.
            Shape (nf, n_times).
        :type data: np.ndarray
        :param freqs: The frequency axis in Hz.
        :type freqs: np.ndarray
        :param times: The start time of each column of ``data`` in seconds
            as UTC timestamps.
        :type times: np.ndarray
        :param network: Network code (combination code for channel pairs,
            e.g., 'X9-X9')
        :type network: str
        :param station: Station code (combination code)
        :type station: str
        :param location: Location code (combination code)
        :type location: str
        :param channel: Channel code (combination code)
        :type channel: str
        :param tag: The tag that the data should be saved under, defaults
            to 'spectrogram'.
        :type tag: str, optional
        """
        if data.shape[1] != len(times):
            raise ValueError(
                'The number of times does not match the number of columns '
                f'of the spectrogram ({len(times)} != {data.shape[1]}).')
        if not len(times):
            return
        path = spec_hierarchy.format(
            tag=tag, network=network, station=station, location=location,
            channel=channel, time=f'{times[0]:.0f}')
        try:
            ds = self.create_dataset(
                path, data=data.astype('float32'),
                compression=self.compression,
                compression_opts=self.compression_opts)
        except ValueError:
            warnings.warn(
                f"The dataset {path} is already in file and will be "
                "omitted.", category=UserWarning)
            return
        ds.attrs['times'] = np.asarray(times, dtype='float64')
        ds.attrs['freqs'] = np.asarray(freqs, dtype='float64')
        ds.attrs['network'] = network
        ds.attrs['station'] = station
        ds.attrs['location'] = location
        ds.attrs['channel'] = channel

    def get_available_channels(
            self, tag: str, network: str, station: str,
            location: str) -> list:
        """
        Returns a list of all available channels (i.e., their combination
        codes) in this file.

        :param tag: The tag that the data was saved as.
        :type tag: str
        :param network: Network combination code in the form `net0-net1`
        :type network: str
        :param station: Station combination code in the form `stat0-stat1`
        :type station: str
        :param location: Location combination code
        :type location: str
        :return: A list of all channel combinations.
        :rtype: list
        """
        path = spec_hierarchy.format(
            tag=tag, network=network, station=station, location=location,
            channel='*', time='*')
        path = path.split('*')[0]
        try:
            return list(self[path].keys())
        except KeyError:
            # No channels available
            return []

    def get_available_starttimes(
        self, network: str, station: str, location: str, channel: str,
            tag: str = 'spectrogram') -> np.ndarray:
        """
        Returns the start times of all spectrogram chunks (datasets) that
        are stored for the given channel (combination). Only the dataset
        names are read, not the data.

        :param network: Network code (combination code)
        :type network: str
        :param station: Station code (combination code)
        :type station: str
        :param location: Location code (combination code)
        :type location: str
        :param channel: Channel code (combination code)
        :type channel: str
        :param tag: The tag that the data was saved under, defaults to
            'spectrogram'.
        :type tag: str, optional
        :return: Sorted start times of the chunks (UTC timestamps in
            seconds). Empty if there are none.
        :rtype: np.ndarray
        """
        base = spec_hierarchy.format(
            tag=tag, network=network, station=station, location=location,
            channel=channel, time='*').split('*')[0]
        try:
            keys = list(self[base].keys())
        except KeyError:
            return np.array([], dtype=float)
        return np.sort(np.array([float(k) for k in keys], dtype=float))

    def get_spectrogram(
        self, network: str, station: str, location: str, channel: str,
        tag: str = 'spectrogram', starttime: float = None,
            endtime: float = None) -> tuple:
        """
        Reads the spectrogram for the requested channel (combination). All
        datasets whose time span intersects with the requested window are
        concatenated along the time axis.

        :param network: Network code (combination code)
        :type network: str
        :param station: Station code (combination code)
        :type station: str
        :param location: Location code (combination code)
        :type location: str
        :param channel: Channel code (combination code)
        :type channel: str
        :param tag: The tag that the data was saved under, defaults to
            'spectrogram'.
        :type tag: str, optional
        :param starttime: Only return data after this time (UTC timestamp
            in seconds), defaults to None.
        :type starttime: float, optional
        :param endtime: Only return data before this time (UTC timestamp in
            seconds), defaults to None.
        :type endtime: float, optional
        :return: The spectrogram of the shape (nf, n_times), the frequency
            axis in Hz, and the start time of each column in seconds (UTC
            timestamps). Empty arrays if no data is available.
        :rtype: tuple
        """
        base = spec_hierarchy.format(
            tag=tag, network=network, station=station, location=location,
            channel=channel, time='*')
        base = base.split('*')[0]
        datasets = []
        try:
            for key in self[base].keys():
                ds = self['/'.join([base.rstrip('/'), key])]
                if not isinstance(ds, h5py.Dataset):
                    continue
                datasets.append(ds)
        except KeyError:
            pass
        if not datasets:
            raise KeyError(
                f'No spectrogram data found for {network}.{station}.'
                f'{location}.{channel} with tag {tag}.')
        # sort by time
        datasets.sort(key=lambda ds: ds.attrs['times'][0])
        A = []
        times = []
        freqs = None
        for ds in datasets:
            tt = ds.attrs['times']
            if starttime is not None and tt[-1] < starttime:
                continue
            if endtime is not None and tt[0] > endtime:
                continue
            A.append(np.array(ds))
            times.append(tt)
            if freqs is None:
                freqs = ds.attrs['freqs']
            elif not np.array_equal(freqs, ds.attrs['freqs']):
                raise ValueError(
                    'The frequency axes of the datasets in this file do '
                    'not match.')
        if not A:
            raise KeyError(
                f'No spectrogram data found for {network}.{station}.'
                f'{location}.{channel} with tag {tag} in the requested '
                'time range.')
        return np.concatenate(A, axis=1), freqs, np.concatenate(times)


class SpectrogramDataBase(object):
    """
    Base class to handle the hdf5 files that contain spectrograms.
    """
    def __init__(
        self, path: str, options: dict = None, mode: str = 'a',
            compression: str = 'gzip3', _force: bool = False):
        """
        Access an hdf5 file holding spectrograms. The resulting file can be
        accessed using all functionalities of
        `h5py <https://www.h5py.org/>`_ (for example as a dict).

        :param path: Full path to the file
        :type path: str
        :param options: The dictionary holding the parameters for the
            spectrogram computation. If set to `None`, the mode will be set
            to read-only `= 'r'`. Defaults to None.
        :type options: dict or None
        :param mode: Mode to access the file. Options are: 'a' for all, 'w'
            for write, 'r+' for writing in an already existing file, or 'r'
            for read-only, defaults to 'a'.
        :type mode: str, optional
        :param compression: The compression algorithm and compression level
            that the arrays should be saved with. 'gzip3' tends to perform
            well, else you could choose 'gzipx' where x is a digit between 1
            and 9 (i.e., 9 is the highest compression) or None for fastest
            performance, defaults to 'gzip3'.
        :type compression: str, optional
        :param _force: allow different processing options, defaults to
            False
        :type _force: bool, optional

        .. warning::

            **Access only through a context manager (see below):**

            >>> with SpectrogramDataBase(myfile.h5) as sdb:
            >>>     type(sdb)  # This is a SpecDBHandler
            <class 'seismic.spectroscopy.db.SpecDBHandler'>
        """
        if options is None and mode != 'r' and not _force:
            mode = 'r'
            warnings.warn(
                'Opening Spectrogram Databases without providing an options'
                + ' dictionary is only allowed in read only mode.\n'
                + 'Setting mode read only `r`....')
        if not path.split('.')[-1] == 'h5':
            path += '.h5'
        self.path = path
        self.mode = mode
        self.compression = compression
        self.options = options
        self.force = _force

    def __enter__(self) -> SpecDBHandler:
        self.db_handler = SpecDBHandler(
            self.path, self.mode, self.compression, self.options, self.force)
        return self.db_handler

    def __exit__(self, exc_type, exc_value, tb) -> None | bool:
        self.db_handler._close()
        if exc_type is not None:
            return False
