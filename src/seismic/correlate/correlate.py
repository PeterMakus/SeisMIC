"""
:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
   Peter Makus (makus@gfz-potsdam.de)

Created: Monday, 29th March 2021 07:58:18 am
Last Modified: 2026-02-13 14:12:33 (J. Lehr)
"""

from typing import Dict, Iterator, List, Tuple, Optional
from warnings import warn
import hashlib
import os
import logging
import json
import warnings
from datetime import datetime
import yaml
import glob
import fnmatch
import time

from mpi4py import MPI
import numpy as np
import scipy.fft
from obspy import Stream, UTCDateTime, Inventory, Trace
from tqdm import tqdm

from seismic.correlate.stream import CorrTrace, CorrStream
from seismic.correlate import preprocessing_td as pptd
from seismic.correlate import preprocessing_fd as ppfd
from seismic.correlate import preprocessing_stream as ppst
from seismic.db.corr_hdf5 import CorrelationDataBase, h5_FMTSTR
from seismic.trace_data.waveform import Store_Client, Local_Store_Client
from seismic.utils.fetch_func_from_str import func_from_str
from seismic.utils import miic_utils as mu
from seismic.utils.raw_analysis import _remove_response_mem_safe
from .. import logfactory

LOGDIR = "log"
DEFAULT_LOGPARAMS = dict(
    loglevel="WARNING", logdir=LOGDIR, filename_fmt=logfactory.FILENAME_FMT
)
TSTR_FMT = "%Y-%m-%d-%H:%M:%S"

#: Minimum number of combinations per rank for which the file-hash split of
#: the correlation stage (each rank correlates only the combinations of the
#: files it writes) stays well balanced. With few combinations per rank the
#: hash puts 2-3 files on some ranks and none on others, and the correlation
#: stage runs up to ~3x slower than the even split; below this threshold we
#: therefore fall back to the even split and pay for it with an Allgatherv
#: of the full correlation matrix. The factor is deliberately large: the
#: Allgatherv only becomes expensive relative to the correlation itself once
#: there are many combinations per rank, where the hash split is balanced
#: and avoids the gather entirely.
MIN_COMBS_PER_RANK_FOR_HASH_SPLIT = 8

parentlogger = logfactory.create_logger()
module_logger = logging.getLogger(parentlogger.name + ".waveform")

# This is probably the most ugly way to check if the function accepts the
# joint_norm argument. But it works.
functions_accepting_joint_norm = [
    ".".join([m.__name__, f.__name__])
    for m in [pptd, ppfd]
    for f in m.functions_accepting_jointnorm
]
fsdn_component_ids = set(list("ENZ123ABCUVW"))


class Correlator(logfactory.LoggingMPIBaseClass):
    """
    Object to manage the actual Correlation (i.e., Green's function retrieval)
    for the database.
    """

    def __init__(self, options: dict | str, store_client: Store_Client = None):
        """
        Initiates the Correlator object. When executing
        :func:`~seismic.correlate.correlate.Correlator.pxcorr()`, it will
        actually compute the correlations and save them in an hdf5 file that
        can be handled using
        :class:`~seismic.db.corr_hdf5.CorrelationDataBase`.

        :param options: Dictionary containing all options for the correlation.
            Can also be a path to a yaml file containing all the keys required
            in options.
        :type options: dict or str
        :param store_client: Object that handles the data retrieval. If None,
            a :class:`~seismic.trace_data.waveform.Local_Store_Client` will be
            initiated. In this case all data has to be available locally.
        """
        if isinstance(options, str):
            with open(file=options) as file:
                options = yaml.load(file, Loader=yaml.FullLoader)
        elif isinstance(options, Store_Client):
            raise DeprecationWarning(
                "Order of arguments in Correlator has changed. "
                + "The Store_Client has to be passed as the second argument. "
                + "Can be None to init Local_Store_Client from options."
            )

        # init MPI, logging
        super().__init__()

        # directories
        self.proj_dir = options["proj_dir"]
        self.corr_dir = os.path.join(self.proj_dir, options["co"]["subdir"])
        try:
            self.save_comps_separately = options["save_comps_separately"]
        except KeyError:
            self.save_comps_separately = False

        logdir = os.path.join(self.proj_dir, options["log_subdir"])
        self.set_logger(options["log_level"], logdir)
        warnlog = logging.getLogger("py.warnings")
        # Do not keep a stale (potentially closed) default file handler from
        # a previously configured class around
        for h in list(warnlog.handlers):
            if isinstance(h, logging.FileHandler) \
                    and h.name == logfactory.HANDLERNAME_FILE:
                warnlog.removeHandler(h)
        warnlog.addHandler(
            [
                h
                for h in self.logger.parent.handlers
                if isinstance(h, logging.FileHandler)
            ][0]
        )
        self.logger.debug(
            "Warn logger has handler: {}".format(warnlog.hasHandlers())
        )

        # DEPRECATION: preprocess_subdiv option
        # Phase 1 (current): Warn when True, override to False
        # Phase 2 (v0.6.0): Warn always, option ignored
        # Phase 3 (v1.0.0): Remove option and code branches entirely
        if "preprocess_subdiv" in options["co"]:
            if options["co"]["preprocess_subdiv"]:
                warn(
                    "The parameter 'preprocess_subdiv' is deprecated and "
                    "will be removed in version 1.0.0. It is now always "
                    "treated as False. Using preprocess_subdiv=True may "
                    "lead to unexpected behavior or deadlocks in MPI "
                    "execution. Please remove this option from your "
                    "configuration.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            # Always set to False for safety
            options["co"]["preprocess_subdiv"] = False
        else:
            # Default to False if not specified
            options["co"]["preprocess_subdiv"] = False

        if self.rank == 0:
            os.makedirs(self.corr_dir, exist_ok=True)

        # Write the options dictionary to the log file
        if self.rank == 0:
            tstr = UTCDateTime.now().strftime('%Y-%m-%d-%H-%M')
            with open(os.path.join(
                    logdir, 'params%s.txt' % tstr), 'w') as file:
                file.write(
                    json.dumps(options, indent=1, default=mu.json_default))

        self.options = options["co"]
        self._set_joint_norm_arg()

        # requested combis?
        if "xcombinations" in self.options:
            self.rcombis = self.options["xcombinations"]
            if self.rcombis == "None":
                # cumbersome, but someone used it wrong so let's hardcode
                self.rcombis = None
        else:
            self.rcombis = None

        # Store_Client
        if store_client is None:
            store_client = Local_Store_Client(
                options,
                logparams=dict(
                    loglevel=options["log_level"],
                    logdir=logdir,
                    filename_fmt=logfactory.FILENAME_FMT,
                ),
            )
        self.store_client = store_client

        self._find_available_data(options)

        self.sampling_rate = self.options["sampling_rate"]
        if "allow_different_params" in self.options:
            self._allow_different_params = self.options[
                "allow_different_params"
            ]
        else:
            self._allow_different_params = False

        self._check_joint_norm()

    def _find_available_data(self, options):
        """
        Find the available data for the requested stations and networks.

        Will also filter the stations by the requested cross-correlations.
        It is mostly a wrapper to expand the wildcards in the station list.

        :param options: The options dictionary
        :type options: dict
        """
        assert hasattr(self, "store_client"), (
            "Store_Client has to be set before calling _find_available_data."
        )
        network = options["net"]["network"]
        station = options["net"]["station"]
        component = options["net"]["component"]
        self.req_comps = component
        # location = options['net']['location']

        if isinstance(station, list) and len(station) == 1:
            station = station[0]
        if isinstance(network, list) and len(network) == 1:
            network = network[0]

        if network == "*" and isinstance(station, str) and "*" not in station:
            raise ValueError(
                "Stations has to be either: \n"
                + "1. A list of the same length as the list of networks.\n"
                + "2. '*' That is, a wildcard (string).\n"
                + "3. A list and network is a string describing one "
                + "station code."
            )
        elif isinstance(station, str) and isinstance(network, str):
            station = [[network, station]]
        elif station == "*" and isinstance(network, list):
            # This is most likely not thread-safe
            if self.rank == 0:
                station = []
                for net in network:
                    station.extend(
                        self.store_client.get_available_stations(net)
                    )
            else:
                station = None
            station = self.comm.bcast(station, root=0)
        elif isinstance(network, list) and isinstance(station, list):
            if len(network) != len(station):
                raise ValueError(
                    "Stations has to be either: \n"
                    + "1. A list of the same length as the list of networks.\n"
                    + "2. '*' That is, a wildcard (string).\n"
                    + "3. A list and network is a string describing one "
                    + "station code."
                )
            station = list([n, s] for n, s in zip(network, station))
        elif isinstance(station, list) and isinstance(network, str):
            for ii, stat in enumerate(station):
                station[ii] = [network, stat]
        else:
            raise ValueError(
                "Stations has to be either: \n"
                + "1. A list of the same length as the list of networks.\n"
                + "2. '*' That is, a wildcard (string).\n"
                + "3. A list and network is a string describing one "
                + "station code."
            )
        if self.rank == 0:
            self.avail_raw_data = []
            for net, stat in station:
                self.avail_raw_data.extend(
                    self.store_client._translate_wildcards(
                        net, stat, component, location="*"
                    )
                )
            # make sure this only contains unique combinations
            # with several cores it added entries several times, don't know
            # why?
            # In contrast to self.station, self.avail_raw_data also contains
            # information about the available channels, so they can be
            # read and processed on different cores
            self.avail_raw_data = np.unique(
                self.avail_raw_data, axis=0
            ).tolist()
        else:
            self.avail_raw_data = None
        self.avail_raw_data = self.comm.bcast(
            self.avail_raw_data, root=0)
        self.station = np.unique(np.array([
            [d[0], d[1]] for d in self.avail_raw_data]), axis=0).tolist()
        # if no data is available, raise an error
        if not len(self.station):
            raise FileNotFoundError(
                f'No data available in {self.store_client.sds_root}.\n'
                f'I was looking for network and station {station} and '
                f'the component {component}.\nAll these parameters can be '
                'adjusted in your params.yaml.')
        # if only certain combis are requested, remove stations not within
        # these
        self._filter_by_rcombis()
        self.logger.debug(
            "Fetching data from the following stations:\n%a"
            % [f"{n}.{s}" for n, s in self.station]
        )

    def _set_joint_norm_arg(self):
        """
        Set the joint_norm argument in processing functions.
        """
        if self.rank == 0:
            assert hasattr(self, "options"), (
                "Options have to be set before calling"
                + " `_set_joint_norm_arg`."
            )
            self.logger.debug("Setting joint_norm argument.")

            try:
                joint_norm = self.options["joint_norm"]
            except KeyError:
                warn(
                    "Keyword joint_norm not found in options['co']. "
                    + "Assuming False.",
                    UserWarning,
                )
                joint_norm = False
                self.options["joint_norm"] = joint_norm

            # Check if user input is valid
            err_msg = "joint_norm has to be either True or False."
            if not isinstance(joint_norm, (bool)):
                raise ValueError(err_msg)

            for proc, funcs in self.options["corr_args"].items():
                if proc not in ["TDpreProcessing", "FDpreProcessing"]:
                    continue
                for func in funcs:
                    if func["function"] in functions_accepting_joint_norm:
                        func["args"]["joint_norm"] = joint_norm

        self.options = self.comm.bcast(self.options, root=0)
        self.logger.info(
            "joint_norm set to %s" % str(self.options["joint_norm"])
        )

    def _check_joint_norm(self):
        """
        Run sanity checks if `joint_norm` is True.

        The following checks are performed:
        - at least 3 unique components are available
        - only components from the set `fsdn_component_ids` are available
        - each station must in principle have 3 components

        Checks are performed on `self.avail_raw_data`. Thus information
        is based on structure of sds and not on the actual data. If single
        days or time gaps are missing, this will not be detected here, but
        is handled later in `pxcorr` and its submethods.
        """
        assert hasattr(self, "options"), (
            "Options have to be set before calling" + " `_check_joint_norm`."
        )
        assert hasattr(self, "avail_raw_data"), (
            "avail_raw_data has to be set before calling"
            + " `_check_joint_norm`."
        )

        # Sanity checks if joint_norm makes sense to use given codes.
        # We do not check if there are actually 3 traces always available
        # for each station.
        if not self.options["joint_norm"]:
            return
        self.logger.debug("Checking if data is fit for joint_norm.")
        if self.rank == 0:
            unique_components = set(
                [item[-1][-1] for item in self.avail_raw_data]
            )
            if len(unique_components) < 3:
                raise ValueError(
                    "Expecting at least 3 unique components if "
                    + "joint_norm is True. Only the following "
                    + "components are available: %s" % str(unique_components)
                )
            elif not unique_components.issubset(fsdn_component_ids):
                raise ValueError(
                    "Expecting only components from the set %s. "
                    % (str(fsdn_component_ids))
                    + "The following components are available: %s"
                    % (str(unique_components))
                )

            # Check if the first two subitems in the items of avail_raw_data
            # are the same for every three items
            i = 0
            popped = []
            while i < len(self.avail_raw_data) - 2:
                if (
                    self.avail_raw_data[i][:-1]
                    == self.avail_raw_data[i + 1][:-1]
                    == self.avail_raw_data[i + 2][:-1]
                ):
                    i = i + 3
                else:
                    popped.append(self.avail_raw_data.pop(i))

            # Pop remaining items if less than 3
            while len(self.avail_raw_data) > i:
                popped.append(self.avail_raw_data.pop(-1))

            if popped:
                raise ValueError(
                    "Expecting 3-component stations if `joint_norm` is True. "
                    + "The following stations have less than 3 components: %s"
                    % str(popped)
                )

            self.station = np.unique(
                np.array([[d[0], d[1]] for d in self.avail_raw_data]), axis=0
            ).tolist()

        self.avail_raw_data = self.comm.bcast(self.avail_raw_data, root=0)
        self.station = self.comm.bcast(self.station, root=0)

    def _filter_by_rcombis(self):
        """
        Removes stations from the list of available stations that are not
        requested in the cross-combinations.
        """
        if (
            self.rcombis is None
            or self.options["combination_method"] != "betweenStations"
        ):
            return
        self.station = [
            [n, s]
            for n, s in self.station
            if fnmatch.filter(self.rcombis, f"{n}-*.{s}-*")
            or fnmatch.filter(self.rcombis, f"*-{n}.*-{s}")
        ]
        # same check for avail_raw_data
        self.avail_raw_data = [
            [n, s, loc, c]
            for n, s, loc, c in self.avail_raw_data
            if fnmatch.filter(self.rcombis, f"{n}-*.{s}-*")
            or fnmatch.filter(self.rcombis, f"*-{n}.*-{s}")
        ]

    def find_interstat_dist(self, dis: float):
        """
        Find stations in database with interstation distance smaller than
        dis.

        If no station inventories are available, they will be downloaded.

        :param dis: Find all Stations with distance less than `dis` [in m]
        :type dis: float

        .. note:: only the subset of the in ``params.yaml`` defined
            networks and stations will be queried.
        """
        if not self.options["combination_method"] == "betweenStations":
            raise ValueError(
                "This function is only available if combination method "
                + 'is set to "betweenStations".'
            )
        # Update the store clients inventory
        self.store_client.read_inventory()
        # list of requested combinations
        if self.rcombis is None:
            self.rcombis = []
            for ii, (n0, s0) in enumerate(self.station):
                inv0 = self.store_client.select_inventory_or_load_remote(
                    n0, s0)
                for n1, s1 in self.station[ii:]:
                    inv1 = self.store_client.select_inventory_or_load_remote(
                        n1, s1
                    )
                    if mu.filter_stat_dist(inv0, inv1, dis):
                        self.rcombis.append("%s-%s.%s-%s" % (n0, n1, s0, s1))
        else:
            raise ValueError(
                "Either filter for specific cross correlations or a maximum "
                + "distance."
            )

    def find_existing_times(self, tag: str, channel: str = "*") -> dict:
        """
        Returns the already existing starttimes in form of a dictionary (see
        below)

        :param tag: The tag that the waveforms are saved under
        :type tag: str
        :param channel: Channel Combination Code (e.g., CH0-CH1),
            wildcards accepted. Defaults to '*'
        :type channel: str, optional
        :return: Dictionary that is structured as in the example below
        :rtype: dict

        Examples
        --------
        >>> out_dict = my_correlator.find_existing_times('mytag', 'BHZ-BHH')
        >>> print(out_dict)
        {'NET0.STAT0': {
            'NET1.STAT1': {'LOC0-LOC1': {'BHZ-BHH': [%list of starttimes]}} ,
            'NET2.STAT2': {'LOC0-LOC0': {'BHZ-BHH':[%list of starttimes]}}}
        """
        netlist, statlist = list(zip(*self.station))
        # channel combinations are ignored here but taken into account
        # later
        netcombs, statcombs = compute_network_station_combinations(
            netlist,
            statlist,
            method=self.options["combination_method"],
            combis=self.rcombis,
        )
        ex_dict = {}
        for nc, sc in zip(netcombs, statcombs):
            outfs = glob.glob(h5_FMTSTR.format(
                dir=self.corr_dir, network=nc, station=sc, location='*',
                channel=channel))
            if not len(outfs):
                continue
            d = {}
            for outf in outfs:
                # retrieve location codes
                l0, l1 = os.path.basename(outf).split('.')[2].split('-')
                cha0, cha1 = os.path.basename(outf).split('.')[3].split('-')
                if self.options['combination_method'] in (
                        'autoComponents', 'betweenComponents') and l0 != l1:
                    # skip this file, as it is not an autocorrelation
                    continue
                if self.options['combination_method'] == 'betweenComponents' \
                        and cha0 == cha1:
                    continue
                if self.options['combination_method'] == 'autoComponents' \
                        and cha0 != cha1:
                    continue
                with CorrelationDataBase(
                    outf,
                    corr_options=self.options,
                    mode="r",
                    _force=self._allow_different_params,
                ) as cdb:
                    d.setdefault("%s-%s" % (l0, l1), {})
                    d[f"{l0}-{l1}"].update(
                        cdb.get_available_starttimes(
                            nc, sc, tag, f"{l0}-{l1}", channel
                        )
                    )
            s0, s1 = sc.split("-")
            n0, n1 = nc.split("-")
            # obtain location codes

            ex_dict.setdefault("%s.%s" % (n0, s0), {})
            ex_dict["%s.%s" % (n0, s0)]["%s.%s" % (n1, s1)] = d
        return ex_dict

    def pxcorr(self):
        """
        Start the correlation with the parameters that were defined when
        initiating the object.
        """
        cst = CorrStream()
        if self.rank == 0:
            self.logger.debug("Reading Inventory files.")
        # Fetch station coordinates
        if self.rank == 0:
            try:
                inv = self.store_client.read_inventory()
            except Exception as e:
                if self.options["remove_response"]:
                    raise FileNotFoundError(
                        "No response information could be found."
                        + "If you set remove_response to True, you will need"
                        + "a station inventory."
                    )
                logging.warning(e)
                warnings.warn(
                    "No Station Inventory found. Proceeding without.",
                    UserWarning,
                )
                inv = None
        else:
            inv = None
        if self.rank == 0 and inv is not None \
                and not self.options["remove_response"]:
            # Only the station coordinates are used downstream
            # (combine_stats, correct_polarity). Drop the response objects
            # on a copy so the bcast and every rank's inventory stay small.
            inv = inv.copy()
            for net in inv.networks:
                for sta in net.stations:
                    for cha in sta.channels:
                        cha.response = None
        inv = self.comm.bcast(inv, root=0)

        # Optional: write the correlations every ``write_every``
        # correlation windows instead of batching one read_len period
        # (the default, which writes when the next period's first window
        # arrives). The default preserves today's cadence exactly.
        write_every = self.options["corr_args"].get("write_every")
        if write_every is not None and (
                not isinstance(write_every, int) or isinstance(
                    write_every, bool) or write_every < 1):
            raise ValueError(
                "corr_arg 'write_every' must be a positive integer "
                + "or None/absent for the default cadence.")
        nwin = 0
        # iter() so that mocked _generate_data returning a plain list of
        # windows keeps working
        window_gen = iter(self._generate_data())
        while True:
            # measure the time _generate_data spends producing the window
            # (reading, resampling, preprocessing, allgather)
            t0 = time.perf_counter()
            try:
                st, write_flag = next(window_gen)
            except StopIteration:
                break
            window_time = time.perf_counter() - t0
            cst.extend(self._pxcorr_inner(st, inv, window_time=window_time))
            nwin += 1
            if ((write_every is not None and nwin >= write_every)
                    or (write_every is None and write_flag)):
                self.logger.info("Writing %d correlations." % cst.count())
                # Here, we can recombine the correlations for the read_len
                # size (i.e., stack)
                # Write correlations to HDF5
                if cst.count():
                    self._write(cst)
                    cst.clear()
                nwin = 0

        # write the remaining data
        if cst.count():
            self.logger.info(
                "Writing %d remaining correlations." % cst.count())
            self._write(cst)
            cst.clear()

    def _pxcorr_inner(
            self, st: Stream, inv: Inventory,
            window_time: float = 0.0) -> CorrStream:
        """
        Inner loop of pxcorr. Don't call this function!

        :param st: Stream holding the time window to correlate.
        :param inv: Inventory with the station coordinates (may be None).
        :param window_time: Time in seconds that
            :meth:`_generate_data` spent producing this window (only used
            for the stage-timing log line), defaults to 0.0.
        """

        # We start out by moving the stream into a matrix

        # put all the data into a single stream
        starttime = []
        npts = []
        for tr in st:
            starttime.append(tr.stats["starttime"])
            npts.append(tr.stats["npts"])
        npts = np.max(np.array(npts))

        self.logger.info(
            "Processing & correlating %d traces" % len(st)
            + " in time window %s-%s"
            % (
                min(starttime).strftime(TSTR_FMT),
                (
                    min(starttime) + self.options["subdivision"]["corr_len"]
                ).strftime(TSTR_FMT),
            )
        )
        self.logger.debug("Converting Stream to Matrix")
        A, st = st_to_np_array(st, npts)
        self.options.update(
            {"starttime": starttime, "sampling_rate": self.sampling_rate}
        )
        # Each rank correlates only the combinations of the files it will
        # write. File ownership is a stable function of the file path alone
        # (see _file_owner), so every rank derives the same partition
        # locally and a file cannot migrate between ranks when the data
        # availability changes between windows -- no broadcast of a full
        # CorrStream is needed (the former rank-0 construction + bcast
        # materialized every correlation on every rank).
        filelist = []
        pairfiles = []
        for comb in self.options["combinations"]:
            net, stat, loc, cha = _combined_net_stat_loc_cha(st, comb)
            outf = h5_FMTSTR.format(
                dir=self.corr_dir, network=net, station=stat,
                location=loc, channel=cha,
            )
            pairfiles.append(outf)
            filelist.append(outf)
        # Ownership must not depend on which files exist in *this* window
        # (see _file_owner): assign every candidate file by its stable
        # hash and keep the ones owned by this rank.
        own_files = {
            outf for outf in set(filelist)
            if _file_owner(outf, self.psize) == self.rank
        }
        # Choose the split of the correlation stage per window. Both branches
        # agree on (combination index, row of the returned matrix) pairs, so
        # the CorrTrace construction below is shared and yields the same
        # CorrTraces in the same order either way.
        if len(self.options["combinations"]) >= (
                MIN_COMBS_PER_RANK_FOR_HASH_SPLIT * self.psize):
            # Many combinations per rank: the hash partition is balanced and
            # the Allgatherv of the full correlation matrix would be
            # expensive, so correlate only the owned combinations.
            rows = [
                ii for ii, outf in enumerate(pairfiles) if outf in own_files
            ]
            # The returned matrix holds one row per entry of rows, in order
            pairs = [(ii, k) for k, ii in enumerate(rows)]
        else:
            # Few combinations per rank: the hash partition is unbalanced
            # (see MIN_COMBS_PER_RANK_FOR_HASH_SPLIT). Fall back to the even
            # split (rows=None): every rank correlates 1/psize of all
            # combinations and an Allgatherv assembles the full matrix,
            # which is cheap at this size. Row ii of the gathered matrix is
            # combinations[ii].
            rows = None
            pairs = [
                (ii, ii) for ii, outf in enumerate(pairfiles)
                if outf in own_files
            ]
        self.logger.debug("Processing matrix...")
        t_mat = time.perf_counter()
        A, startlags = self._pxcorr_matrix(A, rows=rows)
        matrix_time = time.perf_counter() - t_mat
        self.logger.debug("Converting Matrix to CorrStream.")
        # put trace into a stream
        cst = CorrStream()
        if A is None:
            # No new data
            self.logger.info(
                "Core %d timing: window %.2f s, matrix %.2f s, traces %.2f s"
                % (self.rank, window_time, matrix_time, 0.0)
            )
            return cst
        t_trc = time.perf_counter()
        # startlags and the rows of A hold one entry per pair
        # (comb_index, row_of_A), in that order
        n_nonfinite = 0
        for ii, k in pairs:
            # Windows where a trace is all zeros after gap filling produce
            # normalisations that divide by 0, i.e. correlations that are
            # NaN/inf throughout. They must neither be written nor stacked.
            if not np.isfinite(A[k]).all():
                n_nonfinite += 1
                continue
            comb = self.options["combinations"][ii]
            startlag = startlags[k]
            endlag = (
                startlag + A.shape[1] / self.options["sampling_rate"]
            )
            cst.append(
                CorrTrace(
                    # copy the row: CorrTraces accumulate in memory until
                    # the batched write, and views would pin the whole
                    # correlation matrix
                    A[k].copy(),
                    header1=st[comb[0]].stats,
                    header2=st[comb[1]].stats,
                    inv=inv,
                    start_lag=startlag,
                    end_lag=endlag,
                )
            )
        traces_time = time.perf_counter() - t_trc
        if n_nonfinite:
            # One warning per window and rank
            self.logger.warning(
                "Core %d skipped %d non-finite correlations in window %s"
                % (
                    self.rank,
                    n_nonfinite,
                    "%s-%s"
                    % (
                        min(starttime).strftime(TSTR_FMT),
                        (
                            min(starttime)
                            + self.options["subdivision"]["corr_len"]
                        ).strftime(TSTR_FMT),
                    ),
                )
            )
        self.logger.info(
            "Core %d timing: window %.2f s, matrix %.2f s, traces %.2f s"
            % (self.rank, window_time, matrix_time, traces_time)
        )
        self.logger.info(
            "Core %d finished processing %d correlations."
            % (self.rank, cst.count())
        )
        return cst

    def _write(self, cst):
        """
        Write correlation stream to files.

        The stream is expected to hold only the correlations of the files
        assigned to this rank (the partitioning happens when the
        CorrTraces are built in :meth:`_pxcorr_inner`), so every file
        present in ``cst`` is written by this rank.

        :param cst: CorrStream containing the correlations
        :type cst: :class:`~seismic.correlate.stream.CorrStream`
        """
        if not cst.count():
            self.logger.debug("No new data written.")
            return

        t0 = time.perf_counter()
        # Single pass over cst that groups the traces by output file. The
        # former per-file cst.select(...) costs O(nfiles * ntraces) fnmatch
        # calls, which dominated the runtime for small rank counts. The
        # trace order inside every group is the original cst order, so the
        # written HDF5 content is identical.
        groups: Dict[str, list] = {}
        for tr in cst:
            outf = h5_FMTSTR.format(
                dir=self.corr_dir,
                network=tr.stats.network,
                station=tr.stats.station,
                location=tr.stats.location,
                channel=tr.stats.channel,
            )
            groups.setdefault(outf, []).append(tr)
        # Better if the same cores keep writing to the same files
        # (ensured by the deterministic file partitioning upstream)
        filelist = sorted(groups)
        self.logger.info(
            "Core %d writing to %d files." % (self.rank, len(filelist)))

        for outf in filelist:
            cstselect = CorrStream(groups[outf])
            if self.options["subdivision"]["recombine_subdivision"]:
                stack = cstselect.stack()
                stacktag = "stack_%s" % str(self.options["read_len"])
            else:
                stack = None
            with CorrelationDataBase(
                outf,
                corr_options=self.options,
                _force=self._allow_different_params,
            ) as cdb:
                if cstselect.count():
                    self.logger.debug(
                        "Writing %d correlations to %s",
                        cstselect.count(),
                        outf,
                    )
                    cdb.add_correlation(cstselect, "subdivision")
                if stack is not None:
                    self.logger.debug(
                        "Writing %d stacked correlations to %s",
                        stack.count(),
                        outf,
                    )
                    cdb.add_correlation(stack, stacktag)
        self.logger.info(
            "Core %d wrote %d files in %.2f s."
            % (self.rank, len(filelist), time.perf_counter() - t0)
        )

    def _recalulate_combinations(self, win):
        """
        Recalculate the combinations for the given time window.

        :param win: The time window to calculate the combinations for
        :type win: :class:`~obspy.Stream`
        """
        if self.rank == 0:
            self.logger.info("Calculating combinations...")
            self.options["combinations"] = calc_cross_combis(
                win,
                self.ex_dict,
                self.options["combination_method"],
                rcombis=self.rcombis,
            )
        else:
            self.logger.info("Core %d waiting for combinations..." % self.rank)
            self.options["combinations"] = None
        self.options["combinations"] = self.comm.bcast(
            self.options["combinations"], root=0
        )

    def _generate_data(self) -> Iterator[Tuple[Stream, bool]]:
        """
        Returns an Iterator that loops over each start and end time with the
        requested window length.


        :yield: An obspy stream containing the time window x for all stations
        that were active during this time.
        :rtype: Iterator[Stream]
        """
        if self.rank == 0:
            # find already available times
            self.ex_dict = self.find_existing_times(
                'subdivision', channel=f'*{self.req_comps}-*{self.req_comps}')
            self.logger.info('Already existing data: %s' % str(self.ex_dict))
        else:
            self.ex_dict = None

        self.ex_dict = self.comm.bcast(self.ex_dict, root=0)

        # the time window that the loop will go over
        t0 = UTCDateTime(self.options["read_start"]).timestamp
        t1 = UTCDateTime(self.options["read_end"]).timestamp
        loop_window = np.arange(t0, t1, self.options["read_inc"])

        # Taper ends for the deconvolution and filtering
        tl = 20

        # Decide which process reads data from which station
        # Better than just letting one core read as this avoids having to
        # send very big chunks of data using MPI (MPI communication does
        # not support more than 2GB/comm operation)
        pmap = (
            np.arange(len(self.avail_raw_data))
            * self.psize
            / len(self.avail_raw_data)
        )
        pmap = pmap.astype(np.int32)
        ind = pmap == self.rank
        ind = np.arange(len(self.avail_raw_data))[ind]
        self.logger.debug(
            "Core %d reading %s"
            % (self.rank, str(np.array(self.avail_raw_data)[ind]))
        )
        # Loop over read increments
        for t in tqdm(loop_window):
            write_flag = True  # Write length is same as read length
            startt = UTCDateTime(t)
            endt = startt + self.options["read_len"]
            self.logger.info(
                "Core %d reading data for time %s - %s",
                self.rank,
                startt.strftime(TSTR_FMT),
                endt.strftime(TSTR_FMT),
            )

            st = Stream()

            # loop over queried stations
            for net, stat, loc, cha in np.array(self.avail_raw_data)[ind]:
                self.logger.debug(
                    "Core %d reading %s, %s, %s" % (self.rank, net, stat, cha)
                )
                # Load data. Attach responses only when they will actually
                # be removed later: attaching walks the full inventory per
                # trace and pins a response object to every trace's stats.
                stext = self.store_client._load_local(
                    net, stat, loc, cha, startt, endt,
                    self.options["remove_response"], False
                )
                try:
                    mu.get_valid_traces(stext)
                except TypeError:
                    # stext is None
                    continue
                if stext is None or not len(stext):
                    # No data for this station to read
                    continue
                st = st.extend(stext)

            self.logger.info(
                "Core %d loaded %d traces." % (self.rank, len(st)))
            self.logger.debug("IDs: %s" % str([tr.id for tr in st]))

            # The stream has to be tapered ebfore decimating!
            # (Filter operation), added a taper here on 2025/02/21
            st = ppst.detrend_st(st, "linear")
            st = mu.cos_taper_st(st, tl, False, False)
            # Stream based preprocessing
            # Downsampling
            # 04/04/2023 Downsample before preprocessing for performance
            # Check sampling frequency
            sampling_rate = self.options["sampling_rate"]
            # AA-Filter is done in this function as well
            self.logger.debug("Start downsampling ...")
            try:
                st = mu.resample_or_decimate(st, sampling_rate)
                self.logger.debug("Finished downsampling.")
            except ValueError:
                self.logger.exception(
                    "Downsampling failed for "
                    f"{st[0].stats.network}.{st[0].stats.station} and time"
                    f" {t}."
                )
                st = Stream()
            # The actual data in the mseeds was changed from int to float64
            # now,
            # Save some space by changing it back to 32 bit (most of the
            # digitizers work at 24 bit anyways)
            mu.stream_require_dtype(st, np.float32)

            # DEPRECATED: preprocess_subdiv is always False now
            # TODO: Remove this if-check in version 1.0.0 and always
            # preprocess here
            if not self.options["preprocess_subdiv"]:
                try:
                    self.logger.debug("Preprocessing read_len stream...")
                    st = preprocess_stream(
                        st, self.store_client, startt, endt,
                        tl, **self.options
                    )
                    self.logger.debug(
                        "Finished preprocessing read_len stream.")
                except Exception:
                    self.logger.exception(
                        "Stream preprocessing failed for "
                        f"time {t} and stream {st}."
                    )
                    st = Stream()

            # Slice the stream in correlation length
            # -> Loop over correlation increments
            for ii, win in enumerate(
                    generate_corr_inc(st, **self.options)):
                winstart = startt + ii * self.options[
                    "subdivision"]["corr_inc"]
                winend = winstart + self.options["subdivision"]["corr_len"]

                self.logger.info(
                    "Core %d working on time window %s - %s",
                    self.rank,
                    winstart.strftime(TSTR_FMT),
                    winend.strftime(TSTR_FMT),
                )

                # Gather time windows from all stations to all cores
                winl = self.comm.allgather(win)
                win = Stream()
                for winp in winl:
                    win.extend(winp)
                del winl
                win = win.sort()

                # Get correlation combinations
                self._recalulate_combinations(win)

                if not len(self.options["combinations"]):
                    # no new combinations for this time period
                    self.logger.info(
                        f"No new data for times {winstart}-{winend}"
                    )
                    continue

                # Remove traces that won't be accessed at all
                win_indices = np.arange(len(win))
                combindices = np.unique(
                    np.hstack(tup=self.options["combinations"]))
                popindices = np.flip(np.setdiff1d(win_indices, combindices))
                self.logger.info(
                    "Core %d found %d traces not in combinations. Removing..."
                    % (self.rank, len(popindices))
                )
                for popi in popindices:
                    self.logger.debug(
                        "Core %d removing trace %s" % (self.rank, win[popi].id)
                    )
                    del win[popi]
                if len(popindices):
                    # The removed traces are by construction referenced by
                    # no combination, so the combinations themselves are
                    # unchanged -- only their indices into the shortened
                    # stream shifted. Remap the indices instead of running
                    # the O(ntrc^2) recalculation a second time. Every rank
                    # holds an identical (gathered, sorted) win and identical
                    # combinations, so the remap is deterministic across
                    # ranks and needs no broadcast.
                    nold = win_indices.size
                    newindex = np.full(nold, -1, dtype=np.intp)
                    newindex[np.setdiff1d(win_indices, popindices)] = (
                        np.arange(nold - len(popindices), dtype=np.intp)
                    )
                    self.options["combinations"] = [
                        (int(newindex[i0]), int(newindex[i1]))
                        for i0, i1 in self.options["combinations"]
                    ]
                if not len(win):
                    # no new combinations for this time period
                    self.logger.info(
                        f"No new data for times {winstart}-{winend}"
                    )
                    continue

                win = win.merge()

                self.logger.debug(
                    "Core %d found %d traces." % (self.rank, len(win))
                )

                if self.options["joint_norm"]:
                    self.logger.info("Checking if 3 channels are available.")
                    check_for_missing_channels(win, self.avail_raw_data)

                win = win.trim(winstart, winend, pad=True)
                self.logger.info(
                    "Core %d provides %d traces for CC in time %s - %s."
                    % (
                        self.rank,
                        len(win),
                        winstart.strftime(TSTR_FMT),
                        winend.strftime(TSTR_FMT),
                    )
                )

                yield win, write_flag
                write_flag = False

    def _pxcorr_matrix(
            self, A: np.ndarray,
            rows: Optional[List[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess the trace matrix and cross-correlate it.

        :param A: Matrix holding the traces of the window (one row per
            trace).
        :param rows: Indices of the correlation combinations to compute,
            defaults to None. If None, every rank computes 1/psize of all
            combinations (round robin) and an Allgatherv assembles the full
            correlation matrix. If given, only ``combinations[ii]`` for
            ``ii`` in ``rows`` are computed, no correlation-matrix
            Allgatherv takes place, and the returned arrays hold exactly
            one row per entry of ``rows``, in that order (a rank that owns
            no rows gets empty arrays).
        :return: The correlation matrix (ncombs x 2*sampleToSave+1,
            float32) and the start lags (ncombs, float32).
        """
        ntrc = A.shape[0]
        # time domain processing
        # map of traces on processes
        ind = self._get_row_index_per_core(A)
        self.logger.info(
            "Core %d processing %d matrix rows" % (self.rank, np.sum(ind))
        )
        try:
            self.logger.debug(
                "Core {:d} working on indices {:d}-{:d}".format(
                    self.rank, *list(np.where(ind)[0][[0, -1]])
                )
            )
        except IndexError:
            self.logger.debug(
                "Core {:d} working on no indices".format(self.rank)
            )
        ######################################
        corr_args = self.options["corr_args"]
        # time domain pre-processing
        params = {}
        for key in list(corr_args.keys()):
            if "Processing" not in key:
                params.update({key: corr_args[key]})
        params["sampling_rate"] = self.sampling_rate
        # The steps that aren't done before

        # nans from the masked parts are set to 0
        np.nan_to_num(A, copy=False)

        for proc in corr_args["TDpreProcessing"]:
            self.logger.info("Running %s" % proc["function"])
            func = func_from_str(proc["function"])
            A[ind, :] = func(A[ind, :], proc["args"], params)
            self.logger.info("Finished %s" % proc["function"])

        # zero-padding
        A = pptd.zeroPadding(A, {"type": "avoidWrapFastLen"}, params)

        ######################################
        # FFT
        self.logger.info("Core %d performing FFT." % self.rank)

        # Allocate space for rfft of data -- only the local rows; the full
        # matrix is assembled by Allgatherv afterwards. This bounds the
        # memory during FFT/FD-preprocessing to 1/psize of the full matrix.
        zmsize = A.shape

        # use next fast len instead?
        fftsize = zmsize[1] // 2 + 1
        B = np.zeros((int(np.sum(ind)), fftsize), dtype=np.csingle)

        # scipy.fft computes the rfft natively in single precision
        # (complex64 out for float32 in); numpy would promote the data to
        # complex128 and double the FFT time and the transient memory.
        B[:, :] = scipy.fft.rfft(A[ind, :], axis=1)

        freqs = np.fft.rfftfreq(zmsize[1], 1.0 / self.sampling_rate)

        ######################################
        # frequency domain pre-processing
        params.update({"freqs": freqs})
        # Here, I will have to make sure to add all the functions to the module
        for proc in corr_args["FDpreProcessing"]:
            # The big advantage of this rather lengthy code is that we can also
            # import any function that has been defined anywhere else (i.e,
            # not only within the miic framework)
            self.logger.info("Running %s" % proc["function"])
            func = func_from_str(proc["function"])
            # B holds exactly the local rows, so it can be passed as a whole
            B[:, :] = func(B, proc["args"], params)
            self.logger.info("Finished %s" % proc["function"])

        ######################################
        # collect results
        # B is complex64 and contiguous by construction, so no copy is
        # required before communication. Each row of the full matrix is
        # owned by exactly one rank and zero elsewhere, so a gather is
        # equivalent to the old sum reduction.
        if self.psize > 1:
            pmap_trc = self._row_pmap(ntrc)
            B_full = np.zeros((ntrc, fftsize), dtype=np.complex64)
            counts = [int(np.sum(pmap_trc == rk)) for rk in range(self.psize)]
            displs = [0]
            for cnt in counts[:-1]:
                displs.append(displs[-1] + cnt)
            self.logger.debug("Core %d gathering FFT matrix." % self.rank)
            # MPI counts are in datatype elements: rows * fftsize
            self.comm.Allgatherv(
                [B, MPI.C_FLOAT_COMPLEX],
                [B_full, [c * fftsize for c in counts],
                 [d * fftsize for d in displs], MPI.C_FLOAT_COMPLEX],
            )
            B = B_full

        ######################################
        # correlation
        self.logger.info("Core %d performing correlation." % self.rank)
        csize = len(self.options["combinations"])
        irfftsize = (fftsize - 1) * 2
        sampleToSave = int(
            np.ceil(corr_args["lengthToSave"] * self.sampling_rate)
        )

        # Each rank allocates, fills, and holds only the rows it needs. In
        # the default partition (rows=None) that is 1/psize of all
        # combinations and an Allgatherv assembles the full matrix
        # afterwards; with rows given, the caller preselected exactly the
        # combinations this rank will write, so the gathered correlation
        # matrix (and its Allgatherv) is not needed at all.
        if rows is None:
            pmap = np.arange(csize) * self.psize / csize
            pmap = pmap.astype(np.int32)
            ind = np.arange(csize)[pmap == self.rank]
        else:
            ind = np.asarray(rows, dtype=np.intp)
        self.logger.info(
            "Core %d correlating %d matrix rows" % (self.rank, ind.size)
        )
        # Precompute the per-trace spectral power once per window: the
        # per-pair normalization below needs it for both traces of every
        # combination, and each trace appears in ~ntrc combinations. The
        # row-wise arithmetic (elementwise square, then pairwise sum over
        # the contiguous row) is identical to evaluating
        # np.sum(B[i, :] * B[i, :].conj()) per pair -- results are
        # bitwise identical.
        pw = (B * B.conj()).sum(axis=1)

        # Correlate all combinations owned by this rank in batches: the
        # spectra are gathered, rotated and transformed chunk-wise, and the
        # inverse transforms run batched and (if more than one core is
        # available to this rank) in parallel. Bitwise identical to the
        # former per-combination loop. The worker count shares the cores
        # allocated to this job between the MPI ranks.
        combinations = self.options["combinations"]
        starts = self.options["starttime"]
        owned = [combinations[ii] for ii in ind]
        offsets = [starts[c[0]] - starts[c[1]] for c in owned]
        workers = max(1, _available_cpus() // self.psize)
        gpu = bool(self.options.get("gpu", False))
        gpu_mem_bytes = int(
            float(self.options.get("gpu_mem_gb", 2.0)) * 2 ** 30)
        device = 0
        if gpu:
            # Distribute the ranks of one node round-robin over the
            # visible CUDA devices (CUDA_VISIBLE_DEVICES may already do
            # this on batch systems).
            import cupy as cp
            ndev = cp.cuda.runtime.getDeviceCount()
            device = self.rank % max(ndev, 1)
        C, startlags = _xcorr_from_spectra(
            B, owned, offsets, freqs, pw, irfftsize, sampleToSave,
            corr_args, self.sampling_rate, workers=workers, gpu=gpu,
            device=device, gpu_mem_bytes=gpu_mem_bytes)

        self.logger.info(
            "Core %d finished correlation for %d combinations."
            % (self.rank, len(ind))
        )

        ######################################
        # time domain postProcessing

        ######################################
        # collect results
        if rows is not None:
            # this rank correlated exactly the combinations it will write;
            # there is nothing to gather
            return (C, startlags)
        if self.psize == 1:
            return (C, startlags)
        if csize:
            # every rank derives the same row counts/displacements from
            # pmap, so no metadata exchange is required
            counts = [int(np.sum(pmap == rk)) for rk in range(self.psize)]
            displs = [0]
            for cnt in counts[:-1]:
                displs.append(displs[-1] + cnt)
            ncols = sampleToSave * 2 + 1
            gathered = np.zeros((csize, ncols), dtype=np.float32)
            startlags_full = np.zeros(csize, dtype=np.float32)
            self.logger.debug("Core %d gathering corr matrix." % self.rank)
            # MPI counts are in datatype elements: rows * ncols for the
            # matrix, plain rows for startlags
            self.comm.Allgatherv(
                [C, MPI.FLOAT],
                [gathered, [c * ncols for c in counts],
                 [d * ncols for d in displs], MPI.FLOAT],
            )
            self.comm.Allgatherv(
                [startlags, MPI.FLOAT],
                [startlags_full, counts, displs, MPI.FLOAT],
            )
            self.logger.info(
                "Core %d shared results between cores." % self.rank)
            return (gathered, startlags_full)
        return (
            np.zeros((0, sampleToSave * 2 + 1), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )

    def _row_pmap(self, n: int) -> np.ndarray:
        """
        Map of ``n`` rows (traces or correlations) to process ranks: row
        ``i`` belongs to rank ``pmap[i]``. Used both for the traces (A/B
        matrices) and the correlations (C matrix).

        If joint_norm is set to True, the same station has to be processed
        by the same core. We assume that three consecutive rows in the
        matrix belong to the same station. Thus, we make sure that number
        of rows in submatrix is divisible by 3.

        :param n: Number of rows
        :return: Rank of each row
        """
        if self.options["joint_norm"]:
            # For joint normalization, we need to make sure that the same
            # station is processed by the same core
            if n % 3 != 0:
                raise ValueError(
                    "Matrix size is not divisible by 3. Joint normalization "
                    + "is not possible."
                )

            nsta = n // 3
            pmap = np.arange(nsta) * self.psize // nsta
            return np.repeat(pmap, 3)
        return np.arange(n) * self.psize // n

    def _get_row_index_per_core(self, A: np.ndarray) -> np.ndarray:
        """
        Get indices for matrix rows to be processed by each core.

        :param A: Input matrix
        :type A: np.ndarray
        :return: Indices for each core
        :rtype: np.ndarray
        :note: The function is called in the _pxcorr_matrix function.
        """
        return self._row_pmap(A.shape[0]) == self.rank


def _xcorr_from_spectra(
    B: np.ndarray, combs, offsets, freqs: np.ndarray, pw: np.ndarray,
    irfftsize: int, sampleToSave: int, corr_args: dict,
    sampling_rate: float,
        workers: int = 1, gpu: bool = False, device: int = 0,
        gpu_mem_bytes: int = 2 ** 31
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cross-correlate the given combinations of spectral rows, batched over
    combinations.

    Computes, for every combination ``(i0, i1)`` of rows of the spectral
    matrix ``B``, the cross correlation function
    ``irfft(conj(B[i0]) * B[i1] * exp(1j*freqs*offset*2*pi))``, cuts it to
    the central ``2 * sampleToSave + 1`` lags and normalizes it. Combinations
    with a zero fractional time offset skip the phase rotation (it would be
    the identity). The transforms are evaluated in batches and, if
    ``workers > 1``, in parallel.

    Equal to a per-combination loop of the same operations: the elementwise
    arithmetic keeps the very same operand order and dtypes (complex64
    products, complex128 phase rotation and spectra), and ``scipy.fft`` and
    ``numpy.fft`` share the same pocketfft implementation. The results are
    bitwise identical on platforms where pocketfft does not vectorise the
    batched transforms across rows (e.g. macOS/ARM); where it does (x86
    SIMD), the batched irfft differs from row-by-row transforms in the last
    float64 ULPs, so the cast to float32 agrees only to float32 round-off.
    Each row is transformed independently, so threading does not alter
    results.

    With ``gpu=True``, the same operations run on a CUDA device through
    CuPy (``cupyx.scipy.fft``). The device computation runs entirely in
    single precision: the spectra stay complex64 and only the phase
    argument of the fractional-offset rotation is evaluated in float64
    (many cluster GPUs, e.g. A40, are an order of magnitude slower in
    float64) before being cast to complex64. The results agree with the
    host path to within float32 round-off (~1e-6 relative; cuFFT differs
    from pocketfft in the last ULPs of the single-precision transforms),
    but are *not* bitwise identical. The spectra ``B`` and the frequency
    vector are transferred to the device once per call; the correlation
    matrix is transferred back and the CuPy memory pool is released so
    that several MPI ranks can share one device.

    :param B: Spectral matrix (rows x fftsize), complex64.
    :param combs: Sequence of ``(i0, i1)`` row index pairs.
    :param offsets: Time offset in seconds for every combination (the
        difference of the two traces' starttimes).
    :param freqs: Frequency vector of length fftsize (as produced by
        :func:`numpy.fft.rfftfreq`).
    :param pw: Row-wise spectral power ``sum(B * B.conj(), axis=1)``.
    :param irfftsize: Full length of the inverse transform.
    :param sampleToSave: Number of lags to save on either side of zero lag.
    :param corr_args: Correlation arguments; uses the keys
        ``center_correlation`` and ``normalize_correlation``.
    :param sampling_rate: Sampling rate in Hz.
    :param workers: Maximum number of parallel workers for the batched
        inverse transforms (host execution only; ignored on the GPU).
    :param gpu: Evaluate the correlations on a CUDA device (requires
        CuPy), defaults to False.
    :param device: CUDA device to use when ``gpu`` is True, defaults to 0.
    :param gpu_mem_bytes: Device memory budget for one correlation chunk
        when ``gpu`` is True (option ``co.gpu_mem_gb`` in bytes), defaults
        to 2 GiB. Lower it when several MPI ranks share one GPU.
    :return: The correlation matrix (ncombs x 2*sampleToSave+1, float32)
        and the start lags (ncombs, float32). Both are host arrays.
    """
    combs = np.asarray(combs, dtype=np.intp)
    ncombs = combs.shape[0]
    C = np.zeros((ncombs, 2 * sampleToSave + 1), dtype=np.float32)
    startlags = np.zeros(ncombs, dtype=np.float32)
    if not ncombs:
        return C, startlags

    if gpu:
        try:
            import cupy as cp
            from cupyx.scipy import fft as cpfft
        except ImportError as e:
            raise ImportError(
                'Correlation with co.gpu=True requires CuPy with CUDA '
                'support, which is not installed. Install it, e.g., via '
                "'pip install cupy-cuda12x' (see "
                'https://docs.cupy.dev for the available variants), or '
                "set co.gpu to False.") from e
        xp = cp
    else:
        cp = None

    # per-combination scalars (cheap; O(ncombs), not O(ncombs * fftsize)) --
    # computed on the host in both cases
    i0 = combs[:, 0]
    i1 = combs[:, 1]
    offs = np.array(offsets, dtype=np.float64)
    if corr_args["center_correlation"]:
        roffsets = np.zeros(ncombs, dtype=np.float64)
    else:
        # offset exceeding a fraction of integer
        roffsets = np.fix(offs * sampling_rate) / sampling_rate
    # fraction of samples to be compensated by shifting
    fracs = offs - roffsets
    startlags[:] = -sampleToSave / sampling_rate - roffsets

    # The chunking bounds the transient memory; the device gets a larger
    # budget because its memory is the scarce resource during the batched
    # transforms (~70 bytes per sample and row).
    if gpu:
        chunk_budget = gpu_mem_bytes
    else:
        chunk_budget = 2 ** 29
    chunk = max(1, int(chunk_budget // (72 * B.shape[1])))

    if gpu:
        with cp.cuda.Device(device):
            B_d = cp.asarray(B)
            freqs_d = cp.asarray(freqs)
            pw_d = cp.asarray(pw)
            fracs_d = cp.asarray(fracs)
            if corr_args["normalize_correlation"]:
                norm = (
                    xp.sqrt(2.0 * pw_d[i0] - B_d[i0, 0] ** 2)
                    * xp.sqrt(2.0 * pw_d[i1] - B_d[i1, 0] ** 2)
                    / irfftsize
                ).real
            else:
                norm = xp.ones(ncombs, dtype=np.float32)
            C_d = cp.asarray(C)
            for s in range(0, ncombs, chunk):
                e = min(s + chunk, ncombs)
                g = B_d[i0[s:e]]
                cp.conj(g, out=g)
                cp.multiply(g, B_d[i1[s:e]], out=g)
                nz = fracs_d[s:e] != 0.0
                if bool(nz.any()):
                    fracs_nz = fracs_d[s:e][nz]
                    # The phase argument is evaluated in float64 for
                    # accuracy and cast to complex64 afterwards: many
                    # cluster GPUs (e.g., A40) are an order of magnitude
                    # slower in float64, and keeping the spectra complex64
                    # halves the transform cost relative to complex128.
                    phase = (
                        freqs_d[np.newaxis, :] * fracs_nz[:, np.newaxis]
                        * 2 * np.pi)
                    exp_mat = xp.exp(1j * phase).astype(np.complex64)
                    g[nz] = g[nz] * exp_mat
                # pocketfft's c2r ignores the imaginary parts of the DC and
                # Nyquist bins (irfftsize is always even), whereas cuFFT's
                # C2R result is undefined for them (in practice, a constant
                # offset per row). Drop them explicitly so the device path
                # has the host semantics. Note: in CuPy, assigning the
                # .real view of the same array (g[:, 0] = g[:, 0].real)
                # does not clear the imaginary part (overlapping view), so
                # gather a copy via fancy indexing and cast it explicitly.
                edges = g[:, [0, -1]].real.astype(g.dtype)
                g[:, [0, -1]] = edges
                # complex64 in -> float32 out
                tmp = cpfft.irfft(g, axis=1).real
                # cut the center and shift zero lag to the center
                C_d[s:e] = xp.concatenate(
                    (tmp[:, -sampleToSave:], tmp[:, : sampleToSave + 1]),
                    axis=1) / norm[s:e, np.newaxis]
            C = cp.asnumpy(C_d)
            # Release the pooled device memory so that many MPI ranks can
            # share one GPU without each holding its peak allocation.
            cp.get_default_memory_pool().free_all_blocks()
        return C, startlags

    if corr_args["normalize_correlation"]:
        norm = (
            np.sqrt(2.0 * pw[i0] - B[i0, 0] ** 2)
            * np.sqrt(2.0 * pw[i1] - B[i1, 0] ** 2)
            / irfftsize
        ).real
    else:
        norm = np.ones(ncombs, dtype=np.float32)

    for s in range(0, ncombs, chunk):
        e = min(s + chunk, ncombs)
        g = B[i0[s:e]]
        np.conj(g, out=g)
        np.multiply(g, B[i1[s:e]], out=g)
        # complex64 product upcast to complex128, as in the per-combination
        # baseline
        M = g.astype(np.complex128)
        nz = fracs[s:e] != 0.0
        if nz.any():
            # same operand order as the per-combination loop:
            # ((1j * freqs) * offset) * 2 * pi
            fracs_nz = fracs[s:e][nz]
            exp_mat = np.exp(
                1j * freqs[np.newaxis, :] * fracs_nz[:, np.newaxis]
                * 2 * np.pi)
            M[nz] = g[nz] * exp_mat
        tmp = scipy.fft.irfft(M, axis=1, workers=workers).real
        # cut the center and shift zero lag to the center
        C[s:e] = np.concatenate(
            (tmp[:, -sampleToSave:], tmp[:, : sampleToSave + 1]),
            axis=1) / norm[s:e, np.newaxis]

    return C, startlags


def st_to_np_array(st: Stream, npts: int) -> Tuple[np.ndarray, Stream]:
    """
    Converts an obspy stream to a matrix with the shape (npts, st.count()).
    Also returns the same stream but without the data arrays in tr.data.

    :param st: Input Stream
    :type st: Stream
    :param npts: Maximum number of samples per Trace
    :type npts: int
    :return: A stream and a matrix
    :rtype: np.ndarray
    """
    A = np.zeros((st.count(), npts), dtype=np.float32)
    for ii, tr in enumerate(st):
        A[ii, : tr.stats.npts] = tr.data
        del tr.data  # Not needed any more, just uses up RAM
    return A, st


#: Cache for the pair metadata of :func:`_compare_existing_data`: the flip
#: flag and the four nested dictionary keys are pure functions of the two
#: trace ids, so they are computed once per ordered id pair per process
#: instead of once per pair per window.
_EXISTING_META_CACHE: Dict[Tuple[str, str], Tuple[bool, Tuple[str, ...]]] = {}

#: Cache for :meth:`~obspy.UTCDateTime.format_fissures` results, keyed by
#: the ``datetime`` value: the formatting is a pure function of the datetime
#: fields, while taking few distinct values per run (one per window). UTC
#: DateTimes are unhashable, but their ``datetime`` value is not.
_FISSURES_CACHE: Dict[datetime, str] = {}

#: Output file -> owning rank. Ownership must be identical on every rank
#: and independent of the data availability of any single window, so it
#: is derived from a stable hash of the file path (see :func:`_file_owner`).
_FILE_OWNER_CACHE: Dict[Tuple[str, int], int] = {}


def _file_owner(outf: str, psize: int) -> int:
    """
    The rank that owns the output file ``outf`` -- the only rank that
    builds its CorrTraces and writes it.

    Ownership is a stable hash of the file path modulo the number of
    ranks. An index-based partition of the current window's file list is
    **not** safe: combinations are recalculated per window and files
    disappear/reappear when stations drop in or out (real data with
    gaps), which shifts the indices and would assign the same file to
    different ranks in different windows. Two ranks would then
    accumulate CorrTraces for the same file in one write batch and both
    open it for writing -- the second open fails on the HDF5 file lock
    (``BlockingIOError``). A hash of the path itself cannot shift.

    :param outf: Output file path (as formatted by ``h5_FMTSTR``)
    :param psize: Number of ranks
    :return: Rank in ``[0, psize)``
    """
    try:
        return _FILE_OWNER_CACHE[(outf, psize)]
    except KeyError:
        # md5, not hash(): stable across interpreter runs and processes
        owner = int.from_bytes(
            hashlib.md5(outf.encode()).digest()[:8], 'big') % psize
        _FILE_OWNER_CACHE[(outf, psize)] = owner
        return owner


def _available_cpus() -> int:
    """
    The number of CPUs this process may actually run on.

    On a batch system such as SLURM, :func:`os.cpu_count` returns the
    number of cores of the *whole node*, not the cores allocated to the
    job. Using it to size thread pools makes every MPI rank spawn
    workers for cores it was never granted, so the ranks together
    oversubscribe the allocation and slow each other down.
    :func:`os.sched_getaffinity` instead reports the cores in this
    process' CPU affinity mask, i.e. the cores the job scheduler
    actually assigned (Linux only; macOS does not provide it). If a
    rank is bound to a single core, its affinity set has size 1 and the
    rank runs its transforms single-threaded; unbound ranks see all
    allocated cores and share them between the ranks via the division
    by ``psize``.

    :return: Number of usable CPUs (at least 1)
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        # macOS and other platforms without sched_getaffinity
        return os.cpu_count() or 1


def _combined_net_stat_loc_cha(
        st: Stream, comb: Tuple[int, int]) -> Tuple[str, str, str, str]:
    """
    Return the ``(network, station, location, channel)`` components of the
    combined correlation id for the trace pair ``comb`` of stream ``st``,
    in the alphabetical order that :func:`~seismic.correlate.stream.\
alphabetical_correlation` applies when a :class:`CorrTrace` is built.

    Used to derive the output file names of correlations without building
    the CorrTraces themselves; must stay consistent with
    :func:`~seismic.correlate.stream.combine_stats`, which joins the
    components of the alphabetically first header first.
    """
    h1 = st[comb[0]].stats
    h2 = st[comb[1]].stats
    # alphabetical_correlation sorts by network + station + channel
    # (no location) and swaps the headers if they are out of order
    if h1.network + h1.station + h1.channel > \
            h2.network + h2.station + h2.channel:
        h1, h2 = h2, h1
    return (
        h1.network + '-' + h2.network,
        h1.station + '-' + h2.station,
        h1.location + '-' + h2.location,
        h1.channel + '-' + h2.channel,
    )


def _compare_existing_data(ex_corr: dict, tr0: Trace, tr1: Trace) -> bool:
    # The actual starttime for the header is the later one of the two
    s0 = tr0.stats
    s1 = tr1.stats
    key = (
        s0.network, s0.station, s0.location, s0.channel,
        s1.network, s1.station, s1.location, s1.channel,
    )
    try:
        flip, k = _EXISTING_META_CACHE[key]
    except KeyError:
        net0, stat0, loc0, cha0, net1, stat1, loc1, cha1 = key
        # Probably faster than checking a huge dict twice
        flip = (
            [net0, net1],
            [stat0, stat1],
            [loc0, loc1],
            [cha0, cha1],
        ) != sort_comb_name_alphabetically(
            net0, stat0, net1, stat1, loc0, loc1, cha0, cha1
        )
        if flip:
            k = (
                f"{net1}.{stat1}", f"{net0}.{stat0}",
                f"{loc1}-{loc0}", f"{cha1}-{cha0}",
            )
        else:
            k = (
                f"{net0}.{stat0}", f"{net1}.{stat1}",
                f"{loc0}-{loc1}", f"{cha0}-{cha1}",
            )
        _EXISTING_META_CACHE[key] = (flip, k)
    corr_start = max(s0.starttime, s1.starttime)
    cdt = corr_start.datetime
    fstart = _FISSURES_CACHE.get(cdt)
    if fstart is None:
        fstart = corr_start.format_fissures()
        _FISSURES_CACHE[cdt] = fstart
    try:
        return fstart in ex_corr[k[0]][k[1]][k[2]][k[3]]
    except KeyError:
        return False


#: Cache for the verdicts of :func:`is_in_xcombis`: a pure function of the
#: two trace ids and the requested-combination patterns, both fixed across
#: windows, so each pair is matched only once per process.
_XCOMBI_CACHE: Dict[Tuple[str, str, Tuple[str, ...]], bool] = {}


def is_in_xcombis(id1: str, id2: str, rcombis: List[str] = None) -> bool:
    """
    Check if the specific combination is to be calculated according to
    xcombinations including the channel. xcombination are expected as
    Net1-Net2.Sta1-Sta2.Cha1-Cha2. (Channel information can be omitted)
    """
    if rcombis is None:
        # former behavior: iterating over None raised a TypeError
        raise TypeError(
            "is_in_xcombis requires a list of requested combinations.")
    key = (id1, id2, tuple(rcombis))
    try:
        return _XCOMBI_CACHE[key]
    except KeyError:
        pass
    n1, s1, _, c1 = id1.split(".")
    n2, s2, _, c2 = id2.split(".")
    tcombi = f"{n1}-{n2}.{s1}-{s2}.{c1}-{c2}"
    tcombi2 = f"{n2}-{n1}.{s2}-{s1}.{c2}-{c1}"
    for combi in rcombis:
        if fnmatch.fnmatch(tcombi, combi + "*") or fnmatch.fnmatch(
            tcombi2, combi + "*"
        ):
            res = True
            break
    else:
        res = False
    _XCOMBI_CACHE[key] = res
    return res


def calc_cross_combis(
    st: Stream,
    ex_corr: dict,
    method: str = "betweenStations",
    rcombis: List[str] = None,
) -> list:
    """
    Calculate a list of all cross correlation combination
    of traces in the stream: i.e. all combination with two different
    stations involved.

    :param st: Stream holding the tracecs to be correlated
    :type st: :class:`~obspy.Stream`
    :param ex_corr: dict holding the correlations that already exist in db
    :type ex_corr: dict
    :type method: stringf
    :param method: Determines which traces of the stream are combined.
    :param rcombis: requested combinations, only works if
        `method==betweenStations`.
    :type rcombis: List[str] strings are in form net0-net1.stat0-stat1

        ``'betweenStations'``:
            Traces are combined if either their station, network, or
            location codes differ.
        ``'betweenComponents'``:
            Traces are combined if their components (last
            letter of channel name) names are different and their station and
            network names are identical (single station cross-correlation).
        ``'autoComponents'``:
            Traces are combined only with themselves.
        ``'allSimpleCombinations'``:
            All Traces are combined once (onle one of
            (0,1) and (1,0))
        ``'allCombinations'``:
            All traces are combined in both orders ((0,1) and (1,0))
    """
    # deprecate allCombinations
    if method == "allCombinations":
        warn(
            'Method "allCombinations" is deprecated. Using '
            '"allSimpleCombinations" instead.',
            DeprecationWarning,
        )
        method = "allSimpleCombinations"
    combis = []
    # sort alphabetically
    st = st.sort()
    if method == "betweenStations":
        for ii, tr in enumerate(st):
            for jj in range(ii + 1, len(st)):
                tr1 = st[jj]
                n = tr.stats.network
                n2 = tr1.stats.network
                s = tr.stats.station
                s2 = tr1.stats.station
                loc = tr.stats.location
                loc2 = tr1.stats.location
                if n != n2 or s != s2 or loc != loc2:
                    # check first whether this combi is in dict
                    if _compare_existing_data(ex_corr, tr, tr1):
                        continue
                    if rcombis is not None and not is_in_xcombis(
                        tr.id, tr1.id, rcombis
                    ):
                        continue
                    combis.append((ii, jj))
    elif method == "betweenComponents":
        for ii, tr in enumerate(st):
            for jj in range(ii + 1, len(st)):
                tr1 = st[jj]
                n = tr.stats.network
                n2 = tr1.stats.network
                s = tr.stats.station
                s2 = tr1.stats.station
                loc = tr.stats.location
                loc2 = tr1.stats.location
                c = tr.stats.component
                c2 = tr1.stats.component
                if ((n == n2) and (s == s2) and (c != c2) and (loc == loc2)):
                    if _compare_existing_data(ex_corr, tr, tr1):
                        continue
                    combis.append((ii, jj))
    elif method == "autoComponents":
        for ii, tr in enumerate(st):
            if _compare_existing_data(ex_corr, tr, tr):
                continue
            combis.append((ii, ii))
    elif method == "allSimpleCombinations":
        for ii, tr in enumerate(st):
            for jj in range(ii, len(st)):
                tr1 = st[jj]
                if _compare_existing_data(ex_corr, tr, tr1):
                    continue
                combis.append((ii, jj))
    elif method == "allCombinations":
        for ii, tr in enumerate(st):
            for jj, tr1 in enumerate(st):
                if _compare_existing_data(ex_corr, tr, tr1):
                    continue
                combis.append((ii, jj))
    else:
        raise ValueError(
            "Method has to be one of ('betweenStations', "
            "'betweenComponents', 'autoComponents', "
            "'allSimpleCombinations' or 'allCombinations')."
        )
    if not len(combis):
        warn("Method %s found no combinations." % method, UserWarning)
    return combis


# All the rotations are still untested, should do that at some point

# def rotate_multi_corr_stream(st: Stream) -> Stream:
#     """Rotate a stream with full Greens tensor from ENZ to RTZ

#     Take a stream with numerous correlation traces and rotate the
#     combinations of ENZ components into combinations of RTZ components in
#     all nine components of the Green's tensor are present. If not all nine
#     components are present no trace for this station combination is returned.

#     :type st: obspy.stream
#     :param st: stream with data in ENZ system
#     :rtype: obspy.stream
#     :return: stream in the RTZ system
#     """

#     out_st = Stream()
#     while st:
#         tl = list(range(9))
#         tst = st.select(network=st[0].stats['network'],
#                         station=st[0].stats['station'])
#         cnt = 0
#         for ttr in tst:
#             if ttr.stats['channel'][2] == 'E':
#                 if ttr.stats['channel'][6] == 'E':
#                     tl[0] = ttr
#                     cnt += 1
#                 elif ttr.stats['channel'][6] == 'N':
#                     tl[1] = ttr
#                     cnt += 2
#                 elif ttr.stats['channel'][6] == 'Z':
#                     tl[2] = ttr
#                     cnt += 4
#             elif ttr.stats['channel'][2] == 'N':
#                 if ttr.stats['channel'][6] == 'E':
#                     tl[3] = ttr
#                     cnt += 8
#                 elif ttr.stats['channel'][6] == 'N':
#                     tl[4] = ttr
#                     cnt += 16
#                 elif ttr.stats['channel'][6] == 'Z':
#                     tl[5] = ttr
#                     cnt += 32
#             elif ttr.stats['channel'][2] == 'Z':
#                 if ttr.stats['channel'][6] == 'E':
#                     tl[6] = ttr
#                     cnt += 64
#                 elif ttr.stats['channel'][6] == 'N':
#                     tl[7] = ttr
#                     cnt += 128
#                 elif ttr.stats['channel'][6] == 'Z':
#                     tl[8] = ttr
#                     cnt += 256
#         if cnt == 2**9-1:
#             st0 = Stream()
#             for t in tl:
#                 st0.append(t)
#             st1 = _rotate_corr_stream(st0)
#             out_st += st1
#         elif cnt == 27:  # only horizontal component combinations present
#             st0 = Stream()
#             for t in [0, 1, 3, 4]:
#                 st0.append(tl[t])
#             st1 = _rotate_corr_stream_horizontal(st0)
#             out_st += st1
#         elif cnt == 283:  # horizontal combinations + ZZ
#             st0 = Stream()
#             for t in [0, 1, 3, 4]:
#                 st0.append(tl[t])
#             st1 = _rotate_corr_stream_horizontal(st0)
#             out_st += st1
#             out_st.append(tl[8])
#         for ttr in tst:
#             for ind, tr in enumerate(st):
#                 if ttr.id == tr.id:
#                     st.pop(ind)

#     return out_st


# def _rotate_corr_stream_horizontal(st: Stream) -> Stream:
#     """ Rotate traces in stream from the EE-EN-NE-NN system to
#     the RR-RT-TR-TT system. The letters give the component order
#     in the input and output streams. Input traces are assumed to be of same
#     length and simultaneously sampled.
#     """

#     # rotation angles
#     # phi1 : counter clockwise angle between E and R(towards second station)
#     # the leading -1 accounts fact that we rotate the coordinate system,
#     # not a vector
#     phi1 = - np.pi/180*(90-st[0].stats['sac']['az'])
#     # phi2 : counter clockwise angle between E and R(away from first station)
#     phi2 = - np.pi/180*(90-st[0].stats['sac']['baz']+180)

#     c1 = np.cos(phi1)
#     s1 = np.sin(phi1)
#     c2 = np.cos(phi2)
#     s2 = np.sin(phi2)

#     rt = Stream()
#     RR = st[0].copy()
#     RR.data = c1*c2*st[0].data - c1*s2*st[1].data - s1*c2*st[2].data +\
#         s1*s2*st[3].data
#     tcha = list(RR.stats['channel'])
#     tcha[2] = 'R'
#     tcha[6] = 'R'
#     RR.stats['channel'] = ''.join(tcha)
#     rt.append(RR)

#     RT = st[0].copy()
#     RT.data = c1*s2*st[0].data + c1*c2*st[1].data - s1*s2*st[2].data -\
#         s1*c2*st[3].data
#     tcha = list(RT.stats['channel'])
#     tcha[2] = 'R'
#     tcha[6] = 'T'
#     RT.stats['channel'] = ''.join(tcha)
#     rt.append(RT)

#     TR = st[0].copy()
#     TR.data = s1*c2*st[0].data - s1*s2*st[1].data + c1*c2*st[2].data -\
#         c1*s2*st[3].data
#     tcha = list(TR.stats['channel'])
#     tcha[2] = 'T'
#     tcha[6] = 'R'
#     TR.stats['channel'] = ''.join(tcha)
#     rt.append(TR)

#     TT = st[0].copy()
#     TT.data = s1*s2*st[0].data + s1*c2*st[1].data + c1*s2*st[2].data +\
#         c1*c2*st[3].data
#     tcha = list(TT.stats['channel'])
#     tcha[2] = 'T'
#     tcha[6] = 'T'
#     TT.stats['channel'] = ''.join(tcha)
#     rt.append(TT)

#     return rt


# def _rotate_corr_stream(st: Stream) -> Stream:
#     """ Rotate traces in stream from the EE-EN-EZ-NE-NN-NZ-ZE-ZN-ZZ system to
#     the RR-RT-RZ-TR-TT-TZ-ZR-ZT-ZZ system. The letters give the component
#     in the input and output streams. Input traces are assumed to be of same
#     length and simultaneously sampled.
#     """

#     # rotation angles
#     # phi1 : counter clockwise angle between E and R(towards second station)
#     # the leading -1 accounts fact that we rotate the coordinate system,
#     # not a vector
#     phi1 = - np.pi/180*(90-st[0].stats['sac']['az'])
#     # phi2 : counter clockwise angle between E and R(away from first station)
#     phi2 = - np.pi/180*(90-st[0].stats['sac']['baz']+180)

#     c1 = np.cos(phi1)
#     s1 = np.sin(phi1)
#     c2 = np.cos(phi2)
#     s2 = np.sin(phi2)

#     rtz = Stream()
#     RR = st[0].copy()
#     RR.data = c1*c2*st[0].data - c1*s2*st[1].data - s1*c2*st[3].data +\
#         s1*s2*st[4].data
#     tcha = list(RR.stats['channel'])
#     tcha[2] = 'R'
#     tcha[6] = 'R'
#     RR.stats['channel'] = ''.join(tcha)
#     rtz.append(RR)

#     RT = st[0].copy()
#     RT.data = c1*s2*st[0].data + c1*c2*st[1].data - s1*s2*st[3].data -\
#         s1*c2*st[4].data
#     tcha = list(RT.stats['channel'])
#     tcha[2] = 'R'
#     tcha[6] = 'T'
#     RT.stats['channel'] = ''.join(tcha)
#     rtz.append(RT)

#     RZ = st[0].copy()
#     RZ.data = c1*st[2].data - s1*st[5].data
#     tcha = list(RZ.stats['channel'])
#     tcha[2] = 'R'
#     tcha[6] = 'Z'
#     RZ.stats['channel'] = ''.join(tcha)
#     rtz.append(RZ)

#     TR = st[0].copy()
#     TR.data = s1*c2*st[0].data - s1*s2*st[1].data + c1*c2*st[3].data -\
#         c1*s2*st[4].data
#     tcha = list(TR.stats['channel'])
#     tcha[2] = 'T'
#     tcha[6] = 'R'
#     TR.stats['channel'] = ''.join(tcha)
#     rtz.append(TR)

#     TT = st[0].copy()
#     TT.data = s1*s2*st[0].data + s1*c2*st[1].data + c1*s2*st[3].data +\
#         c1*c2*st[4].data
#     tcha = list(TT.stats['channel'])
#     tcha[2] = 'T'
#     tcha[6] = 'T'
#     TT.stats['channel'] = ''.join(tcha)
#     rtz.append(TT)

#     TZ = st[0].copy()
#     TZ.data = s1*st[2].data + c1*st[5].data
#     tcha = list(TZ.stats['channel'])
#     tcha[2] = 'T'
#     tcha[6] = 'Z'
#     TZ.stats['channel'] = ''.join(tcha)
#     rtz.append(TZ)

#     ZR = st[0].copy()
#     ZR.data = c2*st[6].data - s2*st[7].data
#     tcha = list(ZR.stats['channel'])
#     tcha[2] = 'Z'
#     tcha[6] = 'R'
#     ZR.stats['channel'] = ''.join(tcha)
#     rtz.append(ZR)

#     ZT = st[0].copy()
#     ZT.data = s2*st[6].data + c2*st[7].tuple
#     ZT.stats['channel'] = ''.join(tcha)
#     rtz.append(ZT)

#     rtz.append(st[8].copy())

#     return rtz


def sort_comb_name_alphabetically(
    network1: str,
    station1: str,
    network2: str,
    station2: str,
    location1: Optional[str] = "",
    location2: Optional[str] = "",
    channel1: Optional[str] = "",
    channel2: Optional[str] = "",
) -> Tuple[list, list]:
    """
    Returns the alphabetically sorted network and station codes from the two
    station.

    :param network1: network code of first station
    :type network1: str
    :param station1: station code of first station
    :type station1: str
    :param network2: Network code of second station
    :type network2: str
    :param station2: Station Code of second Station
    :type station2: str
    :return: A tuple containing the list of the network codes sorted
        and the list of the station codes sorted.
    :rtype: Tuple[ list, list]

    Examples
    --------
    >>> net1 = 'IU'  # Network Code of first station
    >>> stat1 = 'HRV'  # Station Code of first station
    >>> net2 = 'XN'
    >>> stat2 = 'NEP06'
    >>> print(sort_comb_name_aphabetically(
            net1, stat1, net2, stat2))
    (['IU', 'XN'], ['HRV', 'NEP06'])
    >>> print(sort_comb_name_aphabetically(
            net2, stat2, net1, stat1))
    (['IU', 'XN'], ['HRV', 'NEP06'])
    >>> # Different combination
    >>> net1 = 'YP'  # Network Code of first station
    >>> stat1 = 'AB3'  # Station Code of first station
    >>> net2 = 'XN'
    >>> stat2 = 'NEP06'
    >>> print(sort_comb_name_aphabetically(
            net1, stat1, net2, stat2))
    (['XN', 'YP'], ['NEP06', 'AB3'])
    >>> # Different combination
    >>> net1 = 'XN'  # Network Code of first station
    >>> stat1 = 'NEP07'  # Station Code of first station
    >>> net2 = 'XN'
    >>> stat2 = 'NEP06'
    >>> print(sort_comb_name_aphabetically(
            net1, stat1, net2, stat2))
    (['XN', 'XN'], ['NEP06', 'NEP07'])
    """
    if not all(
        [
            isinstance(arg, str)
            for arg in [
                network1,
                network2,
                station1,
                station2,
                location2,
                location1,
                channel1,
                channel2,
            ]
        ]
    ):
        raise TypeError("All arguments have to be strings.")
    sort1 = network1 + station1 + location1 + channel1
    sort2 = network2 + station2 + location2 + channel2
    sort = [sort1, sort2]
    sorted = sort.copy()
    sorted.sort()
    if sort == sorted:
        netcomb = [network1, network2]
        statcomb = [station1, station2]
        loccomb = [location1, location2]
        chacomb = [channel1, channel2]
    else:
        netcomb = [network2, network1]
        statcomb = [station2, station1]
        loccomb = [location2, location1]
        chacomb = [channel2, channel1]
    return netcomb, statcomb, loccomb, chacomb


def compute_network_station_combinations(
    netlist: list,
    statlist: list,
    method: str = "betweenStations",
    combis: List[str] = None,
) -> Tuple[list, list]:
    """
    Return the network and station codes of the correlations for the provided
    lists of networks and stations and the queried combination method.

    :param netlist: List of network codes
    :type netlist: list
    :param statlist: List of Station Codes
    :type statlist: list
    :param method: The combination method to use. Has to be one of the
        following: `betweenStation`, `betweenComponents`, `autoComponents`,
        `allSimpleCombinations`, or `allCombinations`,
        defaults to 'betweenStations'.
    :type method: str, optional
    :param combis: List of desired station combinations.
        Given as [net0-net1.stat0-stat1]. Optional.
    :type combis: List[str]
    :raises ValueError: for unknown combination methods.
    :return: A tuple containing the list of the correlation network code
        and the list of the correlation station code.
    :rtype: Tuple[list, list]
    """
    if method == "allCombinations":
        warn(
            "allCombinations is deprecated, "
            "using allSimpleCombinations instead.",
            DeprecationWarning,
        )
        method = "allSimpleCombinations"
    netcombs = []
    statcombs = []
    if method == "betweenStations":
        for ii, (n, s) in enumerate(zip(netlist, statlist)):
            for jj in range(ii + 1, len(netlist)):
                n2 = netlist[jj]
                s2 = statlist[jj]
                if n != n2 or s != s2:
                    nc, sc, _, _ = sort_comb_name_alphabetically(n, s, n2, s2)
                    # Check requested combinations
                    if (
                        combis is not None
                        and f"{nc[0]}-{nc[1]}.{sc[0]}-{sc[1]}" not in combis
                    ):
                        continue
                    netcombs.append("%s-%s" % (nc[0], nc[1]))
                    statcombs.append("%s-%s" % (sc[0], sc[1]))

    elif method == "betweenComponents" or method == "autoComponents":
        netcombs = [n + "-" + n for n in netlist]
        statcombs = [s + "-" + s for s in statlist]
    elif method == "allSimpleCombinations":
        for ii, (n, s) in enumerate(zip(netlist, statlist)):
            for jj in range(ii, len(netlist)):
                n2 = netlist[jj]
                s2 = statlist[jj]
                nc, sc, _, _ = sort_comb_name_alphabetically(n, s, n2, s2)
                netcombs.append("%s-%s" % (nc[0], nc[1]))
                statcombs.append("%s-%s" % (sc[0], sc[1]))
    elif method == "allCombinations":
        for n, s in zip(netlist, statlist):
            for n2, s2 in zip(netlist, statlist):
                nc, sc, _, _ = sort_comb_name_alphabetically(n, s, n2, s2)
                netcombs.append("%s-%s" % (nc[0], nc[1]))
                statcombs.append("%s-%s" % (sc[0], sc[1]))
    else:
        raise ValueError(
            "Method has to be one of ('betweenStations', "
            "'betweenComponents', 'autoComponents', "
            "'allSimpleCombinations' or 'allCombinations')."
        )
    return netcombs, statcombs


def preprocess_stream(
    st: Stream,
    store_client: Store_Client,
    startt: UTCDateTime,
    endt: UTCDateTime,
    taper_len: float,
    remove_response: bool,
    subdivision: dict,
    preProcessing: Optional[List[dict]] = None,
    **kwargs,
) -> Stream:
    """
    Does the preprocessing on a per stream basis. Most of the parameters can be
    fed in by using the "yaml" dict as kwargs.

    :param st: Input Stream to be processed
    :type st: :class:`obspy.core.stream.Stream`
    :param store_client: Store Client for the database
    :type store_client: :class:`~seismic.trace_data.waveform.Store_Client`
    :param inv: Station response, can be None if ``remove_response=False``.
    :type inv: Inventory or None
    :param startt: Starttime that the stream should be clipped / padded to.
    :type startt: :class:`obspy.UTCDateTime`
    :param endt: Endtime that the stream should be clipped / padded to.
    :type endt: :class:`obspy.UTCDateTime`
    :param taper_len: If the instrument response is removed, one might want to
        taper to mitigate the acausal effects of the deconvolution. This is
        the length of such a taper in seconds.
    :type taper_len: float
    :param remove_response: Should the instrument response be removed?
    :type remove_response: bool
    :param subdivision: Dictionary holding information about the correlation
        lengths and increments.
    :type subdivision: dict
    :param preProcessing: List holding information about the different external
        preprocessing functions to be applied, defaults to None (i.e., no
        external preprocessing steps will be applied)
    :type preProcessing: List[dict], optional
    :raises ValueError: For sampling rates higher than the stream's native
        sampling rate (upsampling is not permitted).
    :return: The preprocessed stream.
    :rtype: :class:`obspy.core.stream.Stream`
    """
    if not st.count():
        return st
    # Detrend again on the decimated stream. _generate_data already detrends
    # the raw data before the taper and decimation, but this pass is not
    # redundant: detrend_st works per gap-free segment, and decimation and
    # gap handling can leave small residual trends that the raw-stage pass
    # cannot see. With sign-bit normalization and spectral whitening, even
    # tiny residuals flip sample signs at data discontinuities (measured:
    # ccfs shifts of up to 4e-2 at weekly calibration windows when this pass
    # is skipped), so it is kept for numerical continuity despite the cost.
    st = ppst.detrend_st(st, "linear")
    # deal with overlaps
    # This should be a setting in the parameter file
    st = mu.gap_handler(st, 1, taper_len * 4, taper_len)
    if not st.count():
        # could happen after handling gaps
        return st
    # To deal with any nans/masks
    st = st.split()
    st = st.sort(keys=["starttime"])

    inv = store_client.inventory
    if remove_response:
        try:
            # Look up all responses before deconvoluting anything: obspy's
            # Stream.remove_response would deconvolve the earlier traces
            # before failing on a missing response, and the fallback below
            # would then deconvolve those traces a second time.
            responses = [tr._get_response(inv) for tr in st]
            used_inv = inv
        except ValueError:
            module_logger.warning(
                "Station response not found ... loading" + " from remote."
            )
            # missing station response
            ninv = store_client.rclient.get_stations(
                network=st[0].stats.network,
                station=st[0].stats.station,
                channel="*",
                level="response",
            )
            responses = [tr._get_response(ninv) for tr in st]
            used_inv = ninv
            # _write_inventory has already merged ninv into
            # store_client.inventory in place, and inv is that same
            # object -- do not append a duplicate network copy here.
        for tr, resp in zip(st, responses):
            # Memory-lean equivalent of obspy's Trace.remove_response
            # (frees the raw series before the evalresp-sized FFT
            # buffers); no caching: at the usual daily read_len the
            # response spectrum costs ~69 MB per channel, which is not
            # worth holding for the ~0.2 s evalresp saved per window.
            _remove_response_mem_safe(
                tr, inventory=used_inv, response=resp, taper=False)
        module_logger.debug("Removed instrument response from stream ...")

    # Sometimes Z has reversed polarity
    # correct_polarity skips empty/missing inventories itself
    try:
        mu.correct_polarity(st, inv)
    except Exception:
        msg = "Polarity correction failed"
        msg += ", data will be used without polarity check..."
        module_logger.warning(
            msg,
            exc_info=True)

    mu.discard_short_traces(st, subdivision["corr_len"] / 20)

    for procStep in preProcessing or []:
        module_logger.debug(
            "Applying preprocessing function %s with args %s",
            procStep["function"], procStep["args"]
        )
        if (
            "detrend_st" in procStep["function"]
            or "cos_taper_st" in procStep["function"]
        ):
            warnings.warn(
                "Tapering and Detrending are now always performed "
                "as part of the preprocessing. Ignoring parameter...",
                DeprecationWarning,
            )
            continue
        func = func_from_str(procStep["function"])
        st = func(st, **procStep["args"])
    st.merge()
    st.trim(startt, endt, pad=True)

    mu.discard_short_traces(st, subdivision["corr_len"] / 20)
    return st


def generate_corr_inc(
    st: Stream, subdivision: dict, read_len: int, **kwargs
) -> Iterator[Stream]:
    """
    Subdivides the preprocessed streams into parts of equal length using
    the parameters ``cor_inc`` and ``cor_len`` in ``subdivision``.
    This function can be accessed by several processes in parallel

    :param st: The preprocessed input stream
    :type st: :class:`obspy.core.stream.Stream`
    :param subdivision: Dictionary holding the information about the
        correlation length and increment.
    :type subdivision: dict
    :param read_len: Length to be read from disk in seconds
    :type read_len: int
    :yield: Equal length windows, padded with nans / masked if data is missing.
    :rtype: Generator[Stream]
    """

    try:
        # Second loop to return the time window in correlation length
        for ii, win0 in enumerate(
            st.slide(
                subdivision["corr_len"] - st[0].stats.delta,
                subdivision["corr_inc"],
                include_partial_windows=True,
            )
        ):
            # We use trim so the windows have the right time and
            # are filled with masked arrays for places without values
            starttrim = st[0].stats.starttime + ii * subdivision["corr_inc"]
            endtrim = (
                st[0].stats.starttime
                + ii * subdivision["corr_inc"]
                + subdivision["corr_len"]
                - st[0].stats.delta
            )
            win = win0.trim(starttrim, endtrim, pad=True)
            mu.get_valid_traces(win)
            yield win

    except IndexError:
        # processes with no data end up here
        win = Stream()
        # A little dirty, but it has to go through an equally long loop
        # else this will cause a deadlock
        for _ in range(int(np.ceil(read_len / subdivision["corr_inc"]))):
            yield win


def check_for_missing_channels(st: Stream, avail_channels: list):
    """
    Check if single channels are missing in the stream and add them as 0s.

    If entire stations are missing, they are not added.

    :param st: Stream to be checked
    :type st: Stream
    :param avail_channels: List of available channels, each element in
        the form [network, station, location, channel]
    :type avail_channels: list
    """
    unique_nslc = set([tr.id for tr in st])
    nsl_in_st = [tr.id.rpartition(".")[0] for tr in st]
    avail_nslc = set([".".join(item) for item in avail_channels])

    missing_id_in_st = avail_nslc.difference(unique_nslc)

    for nslc in missing_id_in_st:
        nsl = nslc.rpartition(".")[0]
        if nsl not in nsl_in_st:
            module_logger.debug(
                "Station %s is missing in stream." % nsl
                + " Not adding missing channel %s." % nslc
            )
            continue
        module_logger.debug("Adding missing channel %s." % nslc)
        ind = nsl_in_st.index(nsl)
        trins = st[ind].copy()
        trins.id = nslc
        trins.data = np.zeros_like(trins.data)
        st.insert(ind, trins)
    st.sort()
