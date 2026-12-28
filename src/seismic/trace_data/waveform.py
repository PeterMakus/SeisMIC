'''
:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `GNU Lesser General Public License, Version 3
    <https://www.gnu.org/copyleft/lesser.html>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Thursday, 18th February 2021 02:30:02 pm
Last Modified: Friday, 13th February 2026 04:05:39 pm
'''

import fnmatch
import logging
import os
import datetime
import glob
from typing import List, Tuple, Iterator
import warnings
import re

import numpy as np
import obspy
from obspy.clients.fdsn import Client as rClient
from obspy.clients.fdsn.header import FDSNNoDataException
from obspy.clients.filesystem import sds
from obspy import read_inventory, UTCDateTime, read, Stream, Inventory
from obspy.clients.fdsn.mass_downloader import RectangularDomain, \
    Restrictions, MassDownloader

from seismic.utils.raw_analysis import spct_series_welch
from seismic.utils.availability import merge_intervals, rows_to_table
from .. import logfactory

DEFAULT_SDS = "mseed"
DEFAULT_INVDIR = "inventory"
LOGDIR = "log"
DEFAULT_LOGPARAMS = dict(loglevel="WARNING", logdir=LOGDIR,
                         filename_fmt=logfactory.FILENAME_FMT)

parentlogger = logfactory.create_logger()
module_logger = logging.getLogger(parentlogger.name+".waveform")


class Store_Client(logfactory.LoggingMPIBaseClass):
    """
    Client for request and local storage of waveform data

    Request client that stores downloaded data for later local retrieval.
    When reading stored data the client reads from the local copy of the data.
    Inventory data is stored in the folder `inventory` and attached to data
    that is read.
    """
    def __init__(self, Client: rClient, path: str, read_only: bool = False,
                 sds_dir: str = DEFAULT_SDS,
                 logparams: dict = DEFAULT_LOGPARAMS):
        """
        Initialize the client

        :type Client: obspy request client that supports the 'get_waveform'
            method
        :param Client: obspy request client that supports the 'get_waveform'
            method
        :type path: str
        :param path: path of the store's sds root directory
        :type read_only: Bool
        :param read_only: If True the local archive is not extended.
        :param logparams: Variables passed to
            :func:`~seismic.logfactory.LoggingMPIBaseClass.set_logger()`.
            Keywords are "loglevel", "logdir" and filename_fmt.
        :type logparams: dict [dict(loglevel="WARNING", logdir=LOGDIR,
            filename_fmt=logfactory.FILENAME_FMT)]
        """
        super().__init__()
        assert os.path.isdir(path), "{} is not a directory".format(path)
        self.fileborder_seconds = 30
        self.fileborder_samples = 5000
        self.sds_root = get_abs_sds_path(path, sds_dir)
        if not read_only:
            os.makedirs(self.sds_root, exist_ok=True)
        assert os.path.isdir(self.sds_root), ("{} is not a directory").format(
            self.sds_root)
        self.inv_dir = os.path.join(path, DEFAULT_INVDIR)
        if os.path.isdir(self.inv_dir) and os.listdir(self.inv_dir):
            self.inventory = self.read_inventory()
        else:
            self.inventory = Inventory()
        if not read_only:
            os.makedirs(self.inv_dir, exist_ok=True)
        self.sds_type = "D"
        self.lclient = sds.Client(
            self.sds_root, sds_type=self.sds_type, format="MSEED",
            fileborder_seconds=self.fileborder_seconds,
            fileborder_samples=self.fileborder_samples)
        self.rclient = Client
        self.read_only = read_only
        self.sds_fmtstr = self.lclient.FMTSTR
        self.set_logger(**logparams)

    def download_waveforms_mdl(
        self, starttime: UTCDateTime, endtime: UTCDateTime,
        clients: list | None = None, minlat: float | None = None,
        maxlat: float | None = None, minlon: float | None = None,
        maxlon: float | None = None, network: str | None = None,
        station: str | None = None, location: str | None = None,
        channel: str | None = None, channel_priorities: List[str] = None,
            location_priorities: List[str] = None):
        """
        Download data using the obspy's MassDownloader.

        For all args
        except starttime and endtime, None is interpreted as a wildcard.
        Wildcards are generally allowed for all arguments except starttime
        and endtime. Channel and location priorities are given in the form
        of for example ['BH[ZNE]', 'HH[ZNE]'].
        Priority list are not used if the channel or location is specified.

        :param starttime: Starttime of the requested data
        :type starttime: UTCDateTime
        :param endtime: Endtime of the requested data
        :type endtime: UTCDateTime
        :param clients: List of clients to use for downloading data
        :type clients: list or None, optional
        :param minlat: Minimum latitude of the requested data
        :type minlat: float or None, optional
        :param maxlat: Maximum latitude of the requested data
        :type maxlat: float or None, optional
        :param minlon: Minimum longitude of the requested data
        :type minlon: float or None, optional
        :param maxlon: Maximum longitude of the requested data
        :type maxlon: float or None, optional
        :param network: Network code of the requested data
        :type network: str or None, optional
        :param station: Station code of the requested data
        :type station: str or None, optional
        :param location: Location code of the requested data
        :type location: str or None, optional
        :param channel: Channel code of the requested data
        :type channel: str or None, optional
        :param channel_priorities: List of channel priorities
        :type channel_priorities: List[str], optional
        :param location_priorities: List of location priorities
        :type location_priorities: List[str], optional

        ... seealso::
            :func:`~obspy.clients.fdsn.mass_downloader.MassDownloader`
        """
        # Initialise MassDownloader

        domain = RectangularDomain(
            minlatitude=minlat, maxlatitude=maxlat, minlongitude=minlon,
            maxlongitude=maxlon)

        restrictions = Restrictions(
            starttime=starttime,
            endtime=endtime,
            # Chunk it to have one file per day.
            chunklength_in_sec=86400,
            # Considering the enormous amount of data associated with
            # continuous requests, you might want to limit the data based on
            # SEED identifiers. If the location code is specified, the location
            # priority list is not used; the same is true for the channel
            # argument and priority list.
            network=network, station=station, location=location,
            channel=channel,
            # The typical use case for such a data set are noise correlations
            # where gaps are dealt with at a later stage.
            reject_channels_with_gaps=False,
            # Same is true with the minimum length. All data might be useful.
            minimum_length=0.0,
            # Guard against the same station having different names.
            minimum_interstation_distance_in_m=100.0,
            sanitize=False)

        mdl = MassDownloader(providers=clients)

        mdl.download(
            domain, restrictions, mseed_storage=self._get_mseed_storage,
            stationxml_storage=self.inv_dir)
        # update inventory
        try:
            self.read_inventory()
        except Exception:
            warnings.warn('No Inventory files found.')

    def get_waveforms(
        self, network: str, station: str, location: str, channel: str,
        starttime: UTCDateTime, endtime: UTCDateTime,
            attach_response: bool = True, _check_times: bool = True) -> Stream:
        """
        Retrieve one channel from the local archive or remote client.

        :raises ValueError: If any SEED code contains '*' or '?'.
        """
        codes = (network, station, location, channel)
        if any('?' in code or '*' in code for code in codes):
            raise ValueError("Only single channel requests supported.")
        # try to load from local disk
        st = self._load_local(network, station, location, channel, starttime,
                              endtime, attach_response, _check_times)
        if st is None:
            st = self._load_remote(
                network, station, location, channel, starttime, endtime,
                attach_response)
        return st

    def get_available_stations(
            self, network: str = None) -> List[Tuple[str, str]]:
        """
        Returns a list of stations for which raw data is available.
        Very similar to the
        :func:`~obspy.clients.filesystem.sds.get_all_stations()` method with
        the difference that this one allows to filter for particular networks.

        :param network: Only return stations from this network.
            ``network==None`` is same as a wildcard. Defaults to None.
        :type network: str or None, optional

        :return: List of network and station codes in the form:
            `[[net0,stat0], [net1,stat1]]`.
        :rtype: list
        """
        # If no network is defined use all
        network = network or '*'
        oslist = glob.glob(
            os.path.join(self.sds_root, '????', network, '*'))
        statlist = []
        for path in oslist:
            # Check whether folder has the format of a year
            if not isinstance(eval(path.split(os.path.sep)[-3]), int):
                continue
            # Add all network and station combinations to list
            code = path.split(os.path.sep)[-2:]
            if code not in statlist:
                statlist.append(code)
        if not statlist:
            raise FileNotFoundError('No Data Available.')
        return statlist

    def get_data_availability(
        self, network: str = '*', station: str = '*', location: str = '*',
        channel: str = '*', starttime: UTCDateTime | None = None,
        endtime: UTCDateTime | None = None, check_coverage: bool = False,
            as_dataframe: bool = False):
        """
        Table of the raw waveform data available in the local SDS archive.

        The table is built from the file names alone (one file per channel
        and day), so it is fast even for large archives. With
        ``check_coverage=True``, the miniseed headers (not the waveforms) are
        read to determine what fraction of each day is actually covered.

        Wildcards (``*``, ``?``, ``[..]``) are allowed for all codes.

        :param network: Network code, defaults to '*'
        :type network: str, optional
        :param station: Station code, defaults to '*'
        :type station: str, optional
        :param location: Location code, defaults to '*'
        :type location: str, optional
        :param channel: Channel code, defaults to '*'
        :type channel: str, optional
        :param starttime: Ignore days ending before this time,
            defaults to None (no limit)
        :type starttime: UTCDateTime | None, optional
        :param endtime: Ignore days starting after this time,
            defaults to None (no limit)
        :type endtime: UTCDateTime | None, optional
        :param check_coverage: Read the miniseed headers to compute the
            fraction of each day that holds data. Otherwise, the coverage
            is set to 1 for every existing file. Defaults to False.
        :type check_coverage: bool, optional
        :param as_dataframe: Return a :class:`pandas.DataFrame` (requires
            pandas) instead of a list of dictionaries. Defaults to False.
        :type as_dataframe: bool, optional
        :return: One row per channel and day with the columns ``network``,
            ``station``, ``location``, ``channel``, ``starttime``,
            ``endtime`` and ``coverage`` (0 to 1).
        :rtype: List[dict] or pandas.DataFrame

        .. seealso::
            :func:`~seismic.plot.plot_availability.plot_data_availability`
        """
        pattern, regex = _sds_glob_and_regex(
            self.sds_fmtstr, self.sds_type, network, station, location,
            channel)
        rows = []
        for f in glob.glob(os.path.join(self.sds_root, pattern)):
            rel = os.path.relpath(f, self.sds_root).replace(os.path.sep, '/')
            m = regex.fullmatch(rel)
            if m is None or not os.path.isfile(f):
                continue
            codes = m.groupdict()
            try:
                day = UTCDateTime(
                    year=int(codes['year']), julday=int(codes['doy']))
            except (KeyError, ValueError):
                continue
            dayend = day + 86400
            if (starttime is not None and dayend <= starttime) or (
                    endtime is not None and day >= endtime):
                continue
            coverage = 1.
            if check_coverage:
                coverage = _day_coverage(f, day)
            rows.append(dict(
                network=codes.get('network', network),
                station=codes.get('station', station),
                location=codes.get('location', location),
                channel=codes.get('channel', channel),
                starttime=day, endtime=dayend, coverage=coverage))
        rows.sort(key=lambda r: (
            r['network'], r['station'], r['location'], r['channel'],
            r['starttime']))
        return rows_to_table(rows, as_dataframe)

    def get_response_availability(
        self, network: str = '*', station: str = '*', location: str = '*',
            channel: str = '*', as_dataframe: bool = False):
        """
        Table of the channel epochs in the local station inventory
        (``self.inventory``) and whether they carry an instrument response.

        Wildcards are allowed for all codes.

        :param network: Network code, defaults to '*'
        :type network: str, optional
        :param station: Station code, defaults to '*'
        :type station: str, optional
        :param location: Location code, defaults to '*'
        :type location: str, optional
        :param channel: Channel code, defaults to '*'
        :type channel: str, optional
        :param as_dataframe: Return a :class:`pandas.DataFrame` (requires
            pandas) instead of a list of dictionaries. Defaults to False.
        :type as_dataframe: bool, optional
        :return: One row per channel epoch with the columns ``network``,
            ``station``, ``location``, ``channel``, ``starttime``,
            ``endtime`` (None if open-ended) and ``has_response``.
        :rtype: List[dict] or pandas.DataFrame
        """
        inv = self.inventory or Inventory()
        inv = inv.select(
            network=network, station=station, location=location,
            channel=channel)
        rows = []
        for net in inv:
            for stat in net:
                for cha in stat:
                    resp = cha.response
                    has_resp = resp is not None and bool(
                        resp.response_stages
                        or resp.instrument_sensitivity is not None)
                    rows.append(dict(
                        network=net.code, station=stat.code,
                        location=cha.location_code, channel=cha.code,
                        starttime=cha.start_date or stat.start_date,
                        endtime=cha.end_date or stat.end_date,
                        has_response=has_resp))
        rows.sort(key=lambda r: (
            r['network'], r['station'], r['location'], r['channel'],
            r['starttime'] or UTCDateTime(0)))
        return rows_to_table(rows, as_dataframe)

    def _get_mseed_storage(
        self, network: str, station: str, location: str,
        channel: str, starttime: UTCDateTime,
            endtime: UTCDateTime) -> bool | str:

        # Returning True means that neither the data nor the StationXML file

        # will be downloaded.

        filename = self.sds_fmtstr.format(
            network=network, station=station, location=location,
            channel=channel, year=starttime.year, doy=starttime.julday,
            sds_type=self.sds_type)
        outf = os.path.join(self.sds_root, filename)

        if os.path.isfile(outf):
            return True

        # If a string is returned the file will be saved in that location.

        return outf

    def _get_times(self, network: str, station: str) -> Tuple[
            UTCDateTime, UTCDateTime]:
        """
        Return earliest and latest available time for a certain station.

        :param network: network code
        :type network: str
        :param station: station code
        :type station: str

        :return: (UTCDateTime, UTCDateTime)
        :rtype: tuple
        """
        dirlist = glob.glob(os.path.join(self.sds_root, '*', network, station))
        dirlist2 = [
            os.path.basename(
                os.path.dirname(os.path.dirname(i))) for i in dirlist]
        # We only want the folders with years
        l0 = fnmatch.filter(dirlist2, '1???')
        l1 = fnmatch.filter(dirlist2, '2???')
        del dirlist2
        dirlist = l0 + l1
        if not dirlist:
            warnings.warn(
                'Station %s.%s not in database' % (network, station),
                UserWarning)
            return (None, None)
        dirlist.sort()  # sort by time

        try:
            starttime = get_day_in_folder(
                self.sds_root, dirlist, network, station, '*', 'start')
            endtime = get_day_in_folder(
                self.sds_root, dirlist, network, station, '*', 'end')
        except FileNotFoundError as e:
            warnings.warn(e, UserWarning)
            return (None, None)
        return (starttime, endtime)

    def _translate_wildcards(
        self, network: str, station: str,
            component: str = '?', location: str = '*') -> List[List[str]]:
        """
        Look up network and station names in database, so that wildcards
        can be estimated into number of stations.

        :param network: network string, may contain wildcards
        :type network: str
        :param station: station string, may contain wildcards
        :type station: str
        :param component: component, i.e. Z, N, E or ? as wildcard
        :type component: str
        :param location: location code
        :type location: str, optional
        :return: nested list with non-unique network, station, location,
            and channel codes
        :rtype: list
        """
        # Create one nested list
        path = os.path.join(self.sds_root,
                            get_sdsfmtst_with_doy_as_wildcard(
                                self.sds_fmtstr).format(
                                network=network, station=station,
                                location=location, channel=f'*{component}',
                                year='*', sds_type=self.sds_type))
        return [os.path.basename(i).split('.')[:4] for i in glob.iglob(path)]

    def _load_remote(
        self, network: str, station: str, location: str, channel: str,
        starttime: UTCDateTime, endtime: UTCDateTime,
            attach_response: bool) -> Stream:
        """
        Load data from remote resource
        """
        self.logger.info("Loading remotely.")
        try:
            st = self.rclient.get_waveforms(
                network, station, location, channel, starttime, endtime)
        except FDSNNoDataException as e:
            self.logger.warning(e)
            return Stream()
        with warnings.catch_warnings():
            warnings.filterwarnings('error')
            try:
                st.attach_response(self.inventory)
            except Warning:
                self.logger.warning("Updating inventory.")
                ninv = self.rclient.get_stations(
                    network=network, station=station, channel=channel,
                    starttime=starttime, endtime=endtime, level='response')
                if attach_response:
                    st.attach_response(ninv)
                self._write_inventory(ninv)
        if ((len(st) > 0) and not self.read_only):
            self._write_local_data(st)
        return st

    def _load_local(
        self, network: str, station: str, location: str, channel: str,
        starttime: UTCDateTime, endtime: UTCDateTime, attach_response: bool,
            _check_times: bool) -> Stream | None:
        """
        Read data from local SDS structure.
        """
        # print("Loading locally ... ", end='')
        try:
            st = self.lclient.get_waveforms(
                network, station, location, channel, starttime, endtime)
        except OSError:
            return None
        except obspy.io.mseed.InternalMSEEDError as e:
            logging.warning(str(e))
            return None
        # Making sure that the order is correct for the next bit to work
        st.sort(['starttime'])
        if _check_times and (
            len(st) == 0 or (
                starttime < (st[0].stats.starttime-st[0].stats.delta) or (
                    endtime > st[-1].stats.endtime+st[-1].stats.delta))):
            return None
        if attach_response:
            try:
                st.attach_response(self.inventory)
            except Exception:
                pass
        return st

    def read_inventory(self) -> Inventory:
        """
        Reads an up-to-date version of the corresponding Station Inventory.

        :return: Station Inventory
        :rtype: Inventory
        """
        self.inventory = read_inventory(os.path.join(self.inv_dir, '*.xml'))
        return self.inventory

    def select_inventory_or_load_remote(
            self, network: str, station: str) -> Inventory:
        """
        Checks whether the response for the provided station is in
        self.inventory if not the response will be fetched from remote.

        :param network: Network code
        :type network: str
        :param station: Station Code
        :type station: str
        :return: An Obspy Inventory object holding the response for the
            requested station.
        :rtype: Inventory
        """
        inv = self.inventory.select(network=network, station=station)
        if not len(inv):
            self.logger.info(
                'Station response not found ... loading from remote.')
            inv = self.rclient.get_stations(
                network=network, station=station,
                channel='*', level='response')
            self._write_inventory(inv)
        return inv

    def _write_local_data(self, st):
        """
        Write stream to local SDS structure.
        """
        # write the data
        for tr in st:
            starttime = tr.stats.starttime
            while starttime < tr.stats.endtime:
                endtime = UTCDateTime(
                    starttime.year, starttime.month, starttime.day) + 86400*1.5
                endtime = UTCDateTime(endtime.year, endtime.month, endtime.day)
                ttr = tr.copy().trim(starttime, endtime, nearest_sample=False)
                self._sds_write(ttr, starttime.year, starttime.julday)
                starttime = endtime

    def _sds_write(self, tr, year, julday):
        """
        Write max 1 day long trace to SDS structure.
        """
        filename = self.sds_fmtstr.format(
            network=tr.stats.network, station=tr.stats.station,
            location=tr.stats.location, channel=tr.stats.channel,
            year=year, doy=julday, sds_type=self.sds_type)
        filename = os.path.join(self.sds_root, filename)
        if os.path.exists(filename):
            rst = read(filename)
            rst.append(tr)
            rst.merge()
        else:
            if not os.path.exists(os.path.dirname(filename)):
                os.makedirs(os.path.dirname(filename))
            rst = tr
        rst.write(filename, format='MSEED')

    def _write_inventory(self, ninv: Inventory):
        """write the inventory information"""
        # Save inventory by station name, like this no old information
        # can be deleted
        if self.inventory is not None:
            self.inventory += ninv
        else:
            self.inventory = ninv
        fname = os.path.join(
            self.inv_dir, f'{ninv[0].code}.{ninv[0][0].code}.xml')
        ninv.write(fname, format="STATIONXML", validate=True)

    def _generate_time_windows(
        self, network: str, station: str, channel: str, starttime: UTCDateTime,
            endtime: UTCDateTime, increment: int = 86400) -> Iterator[Stream]:
        """
        Generates time windows with the requested increment from the requested
        station.

        :param network: network code
        :type network: str
        :param station: station code
        :type station: str
        :param channel: Channel Code
        :type channel: str
        :param starttime: Starttime of the first window
        :type starttime: UTCDateTime
        :param endtime: Endtime of the last window
        :type endtime: UTCDateTime
        :param increment: increment and window length between the windows,
            defaults to 86400
        :type increment: int, optional
        :yield: Stream with every window
        :rtype: Iterator[Stream]
        """
        starttimes = starttime.timestamp + np.arange(
            0, endtime.timestamp-starttime.timestamp, increment)
        for start in starttimes:
            end = UTCDateTime(start + increment)
            st = self._load_local(
                network, station, '*', channel, UTCDateTime(start), end,
                attach_response=True, _check_times=False)
            yield st

    def compute_spectrogram(
        self, network: str, station: str, channel: str, starttime: UTCDateTime,
        endtime: UTCDateTime, win_len: int, freq_max: float = 25,
        read_increment: int = 86400,
        remove_response: bool = True) -> Tuple[
            np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes a time series of spectrograms for the requested station and
        channel.

        # Enter plotting function here later
        .. seealso:: Use function :func:`~seismic.plot` to generate

        .. note::
            MPI support since version 0.4.2. Then the result is only
            available on rank 0. All other ranks return None. (to save RAM)

        :param network: network code
        :type network: str
        :param station: station code
        :type station: str
        :param channel: channel code
        :type channel: str
        :param starttime: starttime of the first window
        :type starttime: UTCDateTime
        :param endtime: endtime of the last window
        :type endtime: UTCDateTime
        :param win_len: Length of each time window in seconds
        :type win_len: int
        :param freq_max: Maximum frequency to compute, defaults to 25.
            Also determines the Nyquist frequency.
        :type freq_max: float, optional
        :param read_increment: Increment to read data in - does not
            influence the final result but has to be >= win_len,
            defaults to 86400
        :type read_increment: int, optional
        :return: Frequency vector, time vector and spectrogram matrix
        :rtype: Tuple[np.ndarray, np.ndarray, np.ndarray]
        """
        if read_increment < win_len:
            raise ValueError(
                'read_increment must be >= win_len, got {} and {}'.format(
                    read_increment, win_len))
        data_gen = self._generate_time_windows(
            network, station, channel, starttime, endtime, read_increment)
        return spct_series_welch(
            data_gen, win_len, freq_max, remove_response=remove_response)


class Local_Store_Client(Store_Client):
    """
    Client to manage access to local data stored in an SDS-like structure.

    In contrast to the regular Store_Client non-default names can be set for
    paths to stationxml-files and sds-root directory. It does not provide
    access to online data archives.

    The client is initialized from a configuration dictionary that must contain
    the following keys:

    * proj_dir: path to the project directory
    * co: dictionary with keys 'read_start' and 'read_end' for the time range
    * net: dictionary with keys 'network' and 'station' for the selection

    The following keys are accessed, if present:

    * sds_dir: path to the sds root directory, defaults to 'mseed'
    * stationxml_file: path to stationxml file, defaults to `inventory/*.xml`
    * sds_fmtstr: format string for the sds structure, defaults to the sds

    If not present, the default values are used.

    Other keys are ignored. Thus, the configuration file for the entire
    correlation setup can be used to initialize the client.
    """
    def __init__(self, config: dict, logparams: dict = DEFAULT_LOGPARAMS):
        """
        param config: Configuration dictionary.
        :type config: dict
        """
        # Create project dir
        root = config["proj_dir"]
        os.makedirs(root, exist_ok=True)

        # Set default values if params not set in config
        if "sds_dir" not in config:
            config["sds_dir"] = DEFAULT_SDS
        if "stationxml_file" not in config:
            config["stationxml_file"] = os.path.join(DEFAULT_INVDIR,  "*.xml")
        config["stationxml_file"] = get_abs_sds_path(
            root, config["stationxml_file"])
        if "sds_fmtstr" not in config:
            config["sds_fmtstr"] = None
        sds_root = get_abs_sds_path(root, config["sds_dir"])
        assert os.path.isdir(sds_root), "{} is not a directory".format(
            sds_root)
        sdscl = sds.Client(sds_root=sds_root)

        fmt_str = config["sds_fmtstr"]
        if fmt_str is None or fmt_str.lower() == "default":
            fmt_str = sdscl.FMTSTR
        # Could check if fmt_str has correct format
        sdscl.FMTSTR = fmt_str

        self.sds_fmtstr = fmt_str
        self.sds_root = sds_root

        super().__init__(sdscl, root, True, sds_root, logparams)
        self.lclient = self.rclient

        self._set_inventory(config)

    def _set_inventory(self, config: dict):
        """
        Read inventory from file system based on parameters in config.
        """
        inv_all = read_inventory(config["stationxml_file"])

        inv_all = inv_all.select(
            starttime=UTCDateTime(config["co"]["read_start"]),
            endtime=UTCDateTime(config["co"]["read_end"]))

        inv = Inventory()
        networks = config["net"]["network"]
        if isinstance(networks, str):
            networks = [networks]
        stations = config["net"]["station"]
        if isinstance(stations, str):
            stations = [stations]

        for n in networks:
            inv_all_ = inv_all.select(network=n)
            for s in stations:
                inv += inv_all_.select(station=s)

        self.inventory = inv

    def read_inventory(self):
        """
        Returns the inventory attribute if set, otherwise an empty inventory.

        It replaces the method of the parent class to mimic its behavior. The
        method here does not actually read the inventory from the file system,
        but returns the inventory object that was set during initialization
        (or by calling :func:`~_set_inventory`).

        :return: Inventory object
        :rtype: Inventory
        """
        try:
            return self.inventory
        except AttributeError:
            # Happens during super() and if default invdir is present but empty
            return Inventory()
        # return self.inventory

    def download_waveforms_mdl(self, *args, **kwargs):
        """Raises UserWarning that method is not implemented."""
        raise UserWarning("Method not implemented for Local_Store_Client."
                          + "Use Store_Client instead.")


class FS_Client(object):
    """
    Request Client for reading MSEED files from file system
    """
    def __init__(self, fs='SDS_archive'):
        """
        Initialize the client

        Refer to :class:`read_from_filesystem` for documentation
        """
        self.fs = fs

    def get_waveforms(
        self, network: str, station: str, location: str, channel: str,
        starttime: UTCDateTime, endtime: UTCDateTime, trim: bool = True,
            debug: bool = False, **kwargs) -> Stream:
        """
        Read data from the local file system.
        """
        ID = network+'.'+station+'.'+location+'.'+channel
        if isinstance(starttime, UTCDateTime):
            starttime = starttime.datetime
        if isinstance(endtime, UTCDateTime):
            endtime = endtime.datetime
        st = read_from_filesystem(
            ID, starttime, endtime, self.fs, trim=trim, debug=debug)
        return st


IDformat = ['%NET', '%net', '%STA', '%sta', '%LOC', '%loc', '%CHA', '%cha']


def read_from_filesystem(
    ID: str, starttime: datetime.datetime, endtime: datetime.datetime,
    fs: str = 'SDS_archive', trim: bool = True,
        debug: bool = False) -> Stream:
    """
    Read data from a filesystem

    Function to read miniSEED data from a given file structure by specifying
    ID and time interval plus a description of the file system structure.

    :param ID: seedID of the channel to read (NET.STA.LOC.CHA)
    :type ID: string
    :param starttime: start time
    :type starttime: datetime.datetime
    :param endtime: end time
    :type endtime: datetime.datetime
    :param fs: file structure descriptor
    :type fs: list
    :param trim: switch for trimming of the stream
    :type trim: bool
    :param debug: print debugging information
    :type debug: bool

    :rtype: :class:`obspy.Stream`
    :return: data stream of requested data

    If the switch for trimming is False the whole stream in the files is
    returned.

    **File structure descriptor**
    fs is a list of strings or other lists indicating the elements in the
    file structure. Each item of this list is translated in one level of the
    directory structure. The first element is a string indicating the
    base_directory. The following elements can be strings to indicate
    one of the following:

    - %X as defined by datetime.strftime indicating an element of t
      the time. e.g. %H
    - %NET: network name or %net for lower case network name
    - %STA: station name or %sta for lower case
    - %CHA: channel name or %cha for lower case
    - %LOC: location or %loc for lower case location code
    - string with out %

    The format strings are replaced either with an element of the starttime
    if they correspond to a datetime specifyer or with the respective part
    of the seedID. A string withouta % sign is not changed. If more than one
    format string is required in one directory level the need to be
    separated within a sublist.

    A format string for the ID can be followed by a pair of braces including
    two strings that will be used to replace the first string with the
    second. This can be used if the filename contains part of the ID in a
    different form.

    If fs is a single string it is interpreted as the base directory
    'SDSdir' of a SeisComP Data Structure (SDS) with TYPE fixed to D
    `<SDSdir>/Year/NET/STA/CHAN.TYPE/NET.STA.LOC.CHAN.TYPE.YEAR.DAY`
    This usage should be equivalent to `obspy.clients.filesystem.sds` client.


    :Example:

        Example for a station 'GJE' in network 'HEJSL' with channel 'BHZ' and
        location '00' with the start time 2010-12-24_11:36:30 and
        ``fs = ['base_dir','%Y','%b','%NET,['%j','_','%STA'','_T_',\
            "%CHA('BH','')", '.mseed']]``
        will be translated in a linux filename
        ``base_dir/2010/Nov/HEJSL/317_GJE_T_Z.mseed``

    .. note::

        If the data contain traces of different channels in the same file with
        different start and endtimes the routine will not work properly when a
        period spans multiple files.

    """

    # check input
    assert type(starttime) is datetime.datetime, \
        'starttime is not a datetime.datetime object: %s is type %s' % \
        (starttime, type(starttime))
    assert type(endtime) is datetime.datetime, \
        'endtime is not a datetime.datetime object: %s is type %s' % \
        (endtime, type(endtime))
    # check if fs is a string and set fs to SDS structure
    if isinstance(fs, str):
        fs = [fs, '%Y', '%NET', '%STA', ['%CHA', '.D'], [
            '%NET', '.', '%STA', '.', '%LOC', '.', '%CHA', '.D.', '%Y', '.',
            '%j']]
    # translate file structure string
    fpattern = _current_filepattern(ID, starttime, fs)
    if debug:
        module_logger.debug('Searching for files matching: %s\n at time %s\n' %
                            (fpattern, starttime))
    st = _read_filepattern(fpattern, starttime, endtime, trim, debug)

    # if trace starts too late have a look in the previous section
    if (len(st) == 0) or (
            (st[0].stats.starttime-st[0].stats.delta).datetime > starttime):
        fpattern, _ = _adjacent_filepattern(ID, starttime, fs, -1)
        if debug:
            module_logger.debug('Searching for files matching: '
                                + '%s\n at time %s\n' % (fpattern, starttime))
        st += _read_filepattern(fpattern, starttime, endtime, trim, debug)
        st.merge()
    thistime = starttime
    while ((len(st) == 0) or (st[0].stats.endtime.datetime < endtime)) & (
            thistime < endtime):
        fpattern, thistime = _adjacent_filepattern(ID, thistime, fs, 1)
        if debug:
            module_logger.debug('Searching for files matching: '
                                + '%s\n at time %s\n' % (fpattern, thistime))
        if thistime == starttime:
            break
        st += _read_filepattern(fpattern, starttime, endtime, trim, debug)
        st.merge()
    if trim:
        st.trim(starttime=UTCDateTime(starttime), endtime=UTCDateTime(endtime))
    if debug:
        module_logger.debug('Following IDs are in the stream: ')
        for tr in st:
            module_logger.debug(tr.id)
        module_logger.debug('Selecting %s' % ID)
    st = st.select(id=ID)
    return st


def _read_filepattern(
    fpattern: str, starttime: datetime.datetime, endtime: datetime.datetime,
        trim: bool, debug: bool) -> Stream:
    """Read a stream from files whose names match a given pattern.
    """
    flist = glob.glob(fpattern)
    starttimes = []
    endtimes = []
    # first only read the header information
    for fname in flist:
        st = read(fname, headonly=True)
        starttimes.append(st[0].stats.starttime.datetime)
        endtimes.append(st[-1].stats.endtime.datetime)
    # now read the stream from the files that contain the period
    if debug:
        module_logger.debug('Matching files:\n')
        for (f, start, end) in zip(flist, starttimes, endtimes):
            module_logger.debug('%s from %s to %s\n' % (f, start, end))
    st = Stream()
    for ind, fname in enumerate(flist):
        if (starttimes[ind] < endtime) and (endtimes[ind] > starttime):
            if trim:
                st += read(
                    fname, starttime=UTCDateTime(starttime),
                    endtime=UTCDateTime(endtime))
            else:
                st += read(fname)
    try:
        st.merge()
    except Exception:
        module_logger.warning("Error merging traces for requested period!")
        st = Stream()
    return st


def _adjacent_filepattern(
    ID: str, starttime: datetime.datetime, fs: str,
        inc: int) -> Tuple[str, datetime.datetime]:
    """Return the file name that contains the data sequence prior to the one
    that contains the given time for a given file structure and ID.

    :param inc: either 1 for following of -1 for previous period
    :type inc: int
    """
    assert ((inc == 1) or (inc == -1)), " inc must either be 1 or -1"
    fname = ''
    flag = 0
    # find earlier time by turning back the time by one increment of the
    # last time indicator in the fs
    for part in fs[-1::-1]:
        if not isinstance(part, list):
            part = [part]
        for tpart in part[-1::-1]:
            if (not ((('(' in tpart) and (')' in tpart))
                or (tpart in IDformat))
                    and ('%' in tpart) and (flag == 0)):
                flag = 1
                if tpart in ['%H', '%I']:
                    thistime = starttime + inc * datetime.timedelta(hours=1)
                elif tpart == '%p':
                    thistime = starttime + inc * datetime.timedelta(hours=12)
                elif tpart in ['%a', '%A', '%w', '%d', '%j', '%-j']:
                    thistime = starttime + inc * datetime.timedelta(days=1)
                elif tpart in ['%U', '%W']:
                    thistime = starttime + inc * datetime.timedelta(days=7)
                elif tpart in ['%b', '%B', '%m']:
                    if starttime.month + inc == 0:
                        thistime = datetime.datetime(starttime.year-1,
                                                     12,
                                                     starttime.day,
                                                     starttime.hour,
                                                     starttime.minute,
                                                     starttime.second,
                                                     starttime.microsecond)
                    elif starttime.month + inc == 13:
                        thistime = datetime.datetime(starttime.year+1,
                                                     1,
                                                     starttime.day,
                                                     starttime.hour,
                                                     starttime.minute,
                                                     starttime.second,
                                                     starttime.microsecond)
                    else:
                        thistime = datetime.datetime(starttime.year,
                                                     starttime.month + inc,
                                                     starttime.day,
                                                     starttime.hour,
                                                     starttime.minute,
                                                     starttime.second,
                                                     starttime.microsecond)
                elif tpart in ['%y', '%Y']:
                    thistime = datetime.datetime(
                        starttime.year + inc, starttime.month, starttime.day,
                        starttime.hour, starttime.minute, starttime.second,
                        starttime.microsecond)
    fname = _current_filepattern(ID, thistime, fs)
    return fname, thistime


def _current_filepattern(
        ID: str, starttime: datetime.datetime, fs: str) -> str:
    """Return the file name that contains the data sequence that contains
    the given time for a given file structure and ID.
    """
    fname = ''
    for part in fs:
        if not isinstance(part, list):
            part = [part]
        fpartname = ''
        for tpart in part:
            fpartname += _fs_translate(tpart, ID, starttime)
        fname = os.path.join(fname, fpartname)
    return fname


def _fs_translate(part: str, ID: str, starttime: datetime.datetime) -> str:
    """Translate part of the file structure descriptor.
    """
    IDlist = ID.split('.')
    if ('(' in part) and (')' in part):
        trans = re.search(r'\(.*?\)', part).group(0)
    else:
        trans = None
    # in case there is something to translate remove from the filepart
    if trans:
        part = part.replace(trans, '')
    # if there is no %-sign it is a fixed string
    if '%' not in part:
        res = part
    # in case it belongs to the ID replace it with the respective ID-part
    if part in IDformat:
        idx = IDformat.index(part)
        res = IDlist[int(idx/2)]
        if idx % 2 != 0:  # idx is odd and IDformat is lowercase
            res = res.lower()
    # otherwise it must be part of the date string
    else:
        res = starttime.strftime(part)
    # replace if necessary
    if trans:
        transl = trans[1:-1].split(',')
        assert len(transl) == 2, "%s is not valid for replacement" % trans
        res = res.replace(
            transl[0].replace("'", ""), transl[1].replace("'", ""))
    return res


def get_day_in_folder(
    root: str, dirlist: List[str], network: str, station: str,
        channel: str, type: str) -> UTCDateTime:
    """
    Assuming that mseed files are by day (i.e., one file per day), this
    function will return the earliest or the latest day available (depending
    upon the argument passed as ``type``).

    :param root: The path to the sds root folder
    :type root: str
    :param dirlist: alphabetically sorted list of available years
    :type dirlist: List[str]
    :param network: The queried network code
    :type network: str
    :param station: The queried station code
    :type station: str
    :param channel: The queried channel code (wildcards allowed)
    :type channel: str
    :param type: either ``start`` or ``end``
    :type type: str

    :return: The earliest starttime or latest endtime in utc
    :rtype: UTCDateTime

    :raises NotImplementedError: Unknown argument for type
    :raises FileNotFoundError: No files in db
    """
    if type == 'start':
        i0 = 0
        ii = 1
    elif type == 'end':
        i0 = -1
        ii = -1
    else:
        raise NotImplementedError('Type has to be either start or end.')
    julday = None
    while not julday:
        # if the folder is empty julday will stay False
        year = dirlist[i0]
        julday = [i.split('.')[-1] for i in glob.glob(
            os.path.join(root, year, network, station, channel, '*'))]
        i0 += ii
    if not julday:
        raise FileNotFoundError(
            'Station %s.%s not in database' % (network, station))
    # make sure that 200 comes after 3, but before 300
    julday.sort(key=lambda li: (len(li), li))
    if type == 'start':
        return UTCDateTime(year=int(year), julday=julday[0])
    if type == 'end':
        # +24*3600 because else it's the starttime of latest day
        return UTCDateTime(year=int(year), julday=int(julday[-1])) + 24*3600


def _sds_glob_and_regex(
    sds_fmtstr: str, sds_type: str, network: str, station: str,
        location: str, channel: str) -> Tuple[str, re.Pattern]:
    """
    Turn an SDS format string into a glob pattern (restricted to the given
    codes, wildcards allowed) and into a regular expression that recovers
    the codes, year and day of year from a path relative to the sds root.
    """
    codes = dict(
        network=network, station=station, location=location,
        channel=channel, sds_type=sds_type, year='*', doy='*')
    fields = re.compile(r'\{(\w+)[^}]*\}')
    pattern = fields.sub(lambda m: codes.get(m.group(1), '*'), sds_fmtstr)

    seen = set()
    regex = ''
    pos = 0
    for m in fields.finditer(sds_fmtstr):
        regex += re.escape(sds_fmtstr[pos:m.start()])
        name = m.group(1)
        if name in seen:
            regex += '(?P=%s)' % name
        elif name == 'sds_type':
            regex += '(?P<sds_type>%s)' % re.escape(sds_type)
        elif name in ('year', 'doy'):
            regex += r'(?P<%s>\d+)' % name
        else:
            regex += r'(?P<%s>[^/.]*)' % name
        seen.add(name)
        pos = m.end()
    regex += re.escape(sds_fmtstr[pos:])
    return pattern.replace('/', os.path.sep), re.compile(regex)


def _day_coverage(filename: str, day: UTCDateTime) -> float:
    """
    Fraction of the day starting at ``day`` that is covered by the traces in
    ``filename``. Only the miniseed headers are read.
    """
    try:
        st = read(filename, headonly=True)
    except Exception:
        return 0.
    dayend = day + 86400
    intervals = []
    for tr in st:
        start = max(tr.stats.starttime, day)
        # endtime is the time of the last sample, add one sample
        end = min(tr.stats.endtime + tr.stats.delta, dayend)
        if end > start:
            intervals.append((start - day, end - day))
    covered = sum(
        e - s for s, e in merge_intervals(intervals))
    return min(covered / 86400, 1.)


def get_sdsfmtst_with_doy_as_wildcard(
        sds_fmtstr: str = sds.Client.FMTSTR) -> str:
    """Replace doy placeholder in fmtstr by wildcard"""
    return re.sub(r"\{doy.*\}", "*", sds_fmtstr)


def get_abs_sds_path(proj_dir, sds_dir):
    """
    Get absolute path from two joined directories.

    param proj_dir: Project root directory
    type proj_dir: str
    param sds_dir: path to sds root directory
    type sds_dir: str

    :return: absolute path with expanded user variables from
        `os.path.join(proj_dir, sds_dir)`
    :rtype: str

    Examples
    ----------
    SDS outside project directory

    .. code-block:: python

        proj_dir = "output"
        sds_dir = "~/mysds"
        print(get_abs_sds_path(proj_dir, sds_dir))
        >>>> "/home/username/mysds"

    SDS relative to project directory

    .. code-block:: python

        proj_dir = "output"
        sds_dir = "./mseed"
        print(get_abs_sds_path(proj_dir, sds_dir))
        >>>> "/home/username/path/to/output/mseed"
    """
    return os.path.abspath(
        os.path.join(os.path.expanduser(os.fspath(proj_dir)),
                     os.path.expanduser(os.fspath(sds_dir))))
