'''
The Spectroscope: computation of amplitude/cross-spectrograms and of
velocity changes from the fluctuating part of the ambient noise spectrum.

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
import fnmatch
from glob import glob
import itertools
import logging
import os
from typing import List, Tuple
import warnings
from copy import deepcopy

import numpy as np
from obspy import UTCDateTime, Stream, Trace
from scipy.fft import next_fast_len
from tqdm import tqdm
import yaml

from seismic import logfactory
from seismic.correlate.correlate import (
    is_in_xcombis, sort_comb_name_alphabetically)
from seismic.monitor.dv import DV
from seismic.monitor.monitor import make_time_list
from seismic.spectroscopy.db import SpectrogramDataBase, spec_FMTSTR
from seismic.spectroscopy.spectra import (
    DEFAULT_CHUNK_SIZE, _average, _window_indices, _window_spectra,
    amplitude_spectrogram,
    cross_spectrogram, cross_spectrogram_from_spectra, split_spectrum,
    normalise_energy, normalise_fluctuations, spectral_stretch)
from seismic.spectroscopy.stats import SpecStats
from seismic.trace_data.waveform import Store_Client, Local_Store_Client
from seismic.utils import miic_utils as mu

parentlogger = logfactory.create_logger()
module_logger = logging.getLogger(parentlogger.name + ".spectroscope")


class Spectroscope(logfactory.LoggingMPIBaseClass):
    def __init__(self, options: dict | str, store_client: Store_Client = None):
        """
        Object that handles the computation of amplitude spectrograms and
        the estimation of velocity changes from the fluctuating part of the
        ambient noise spectrum (ambient noise spectroscopy; see
        Sens-Schoenfelder, 2026, GJI 247, ggag333).

        Takes the parameter file as input (either as yaml or as dict). The
        spectroscopy parameters are read from the top-level ``spec`` block
        (see *params_example.yaml*). The calendar time windows for the
        dv/v measurements are taken from the ``dv`` block (``start_date``,
        ``end_date``, ``win_len``, and ``date_inc``) unless they are
        defined in the ``spec`` block itself.

        :param options: Parameters for the spectroscopy. Usually, they come
            in form of a *yaml* file. If this parameter is a str, it will
            be interpreted to be the path to said *yaml* file.
        :type options: dict or str
        :param store_client: A
            :class:`~seismic.trace_data.waveform.Store_Client` to access
            the waveform data. If `None`, a
            :class:`~seismic.trace_data.waveform.Local_Store_Client` will
            be created from the parameters in the config file, defaults to
            None.
        :type store_client: Store_Client, optional
        """
        if isinstance(options, str):
            with open(options) as file:
                options = yaml.load(file, Loader=yaml.FullLoader)
        self.options = options
        self.proj_dir = options['proj_dir']
        self.spec_options = options['spec']
        self.specdir = os.path.join(
            self.proj_dir, self.spec_options['subdir'])
        self.outdir = os.path.join(
            self.proj_dir,
            self.spec_options.get('dv_subdir', 'vel_change_spec'))
        logdir = os.path.join(self.proj_dir, options['log_subdir'])
        loglvl = options['log_level']

        # init MPI and logging
        super().__init__()
        self.set_logger(loglvl, logdir)
        warnlog = logging.getLogger('py.warnings')
        warnlog.addHandler([h for h in self.logger.parent.handlers if
                            isinstance(h, logging.FileHandler)][0])

        if self.rank == 0:
            os.makedirs(self.outdir, exist_ok=True)
            os.makedirs(self.specdir, exist_ok=True)

        # the options that are saved to the spectrogram files. Only the
        # options that affect the spectrograms themselves; the split and the
        # frequency band are applied afterwards and may be changed without
        # recomputing the spectrograms. (The FFT workers, chunk size, and
        # input dtype do not change the result beyond the float32 rounding
        # of the storage format and are therefore not recorded.)
        self.opts_for_db = {
            k: deepcopy(self.spec_options[k])
            for k in [
                'sampling_rate', 'win_len', 'overlap', 'n_avg',
                'combinations', 'remove_response', 'taper', 'mult', 'fmax',
                'amplitude_average']
            if k in self.spec_options}
        # the averaging only affects the stored spectrograms if several
        # windows are averaged into one column
        if int(self.spec_options.get('n_avg', 1)) > 1:
            self.opts_for_db['averaging'] = self.spec_options.get(
                'averaging', 'median')
            self.opts_for_db['amplitude_average'] = self.spec_options.get(
                'amplitude_average', 'power')

        # As in the Correlator: by default, existing files with different
        # processing options lead to a PermissionError
        self._allow_different_params = bool(
            self.spec_options.get('allow_different_params', False))

        # calendar time windows for the dv/v measurements
        dv_opt = options.get('dv', {})
        self.starttimes, self.endtimes = make_time_list(
            self.spec_options.get(
                'start_date', dv_opt.get('start_date', None)),
            self.spec_options.get('end_date', dv_opt.get('end_date', None)),
            self.spec_options.get(
                'date_inc', dv_opt.get('date_inc', 86400)),
            self.spec_options.get(
                'win_len_dv', dv_opt.get('win_len', 86400)))

        # waveform access
        if store_client is None:
            self.store_client = Local_Store_Client(options)
        else:
            self.store_client = store_client

    def compute_spectra(self):
        """
        Computes the amplitude (or cross-) spectrograms for all stations
        and channels that adhere to the ``net`` block of the parameter
        file. The data are read day by day via the
        :class:`~seismic.trace_data.waveform.Store_Client` and written to
        hdf5 files in the ``spec.subdir`` (one file per channel or channel
        combination). With at least as many stations as MPI ranks, every
        rank computes whole stations and writes their files itself;
        otherwise, rank 0 collects the station-days of all ranks and writes
        them (two ranks never write to the same file). In both cases, the
        writing rank buffers up to ``spec.write_buffer_mb`` (default
        1024 MB) before it writes.

        The frequency axis of the resulting spectrograms is linear.

        As in :class:`~seismic.correlate.correlate.Correlator`, station-days
        that are already in the output files are skipped, so a database can
        be extended by running the computation again (see
        :meth:`find_existing_times`). Existing files that were computed with
        different processing options raise a :class:`PermissionError`
        before any computation starts, unless
        ``spec.allow_different_params`` is set to True.
        """
        tag = 'spectrogram'
        if self.spec_options.get('combinations', 'single') \
                == 'between_stations':
            self._compute_cross_station_spectra(tag)
            return
        # build the task list: one task per (day, station)
        if self.rank == 0:
            try:
                plist = self._make_task_list(tag)
            except Exception as e:
                # pass the error on to the other ranks instead of leaving
                # them waiting for the broadcast
                plist = e
        else:
            plist = None
        plist = self.comm.bcast(plist, root=0)
        if isinstance(plist, Exception):
            raise plist

        if not len(plist):
            return
        # Two ranks must never write to the same file. With at least as
        # many stations as ranks, every rank computes and writes whole
        # stations itself (no spectrograms are sent between the ranks);
        # otherwise, rank 0 collects and writes the station-days of all
        # ranks.
        n_stations = len(set((t[0], t[1]) for t in plist))
        if n_stations >= self.psize:
            self._compute_spectra_by_station(plist, tag)
        else:
            self._compute_spectra_by_day(plist, tag)

    def _write_buffer_cap(self) -> float:
        """The cap of the write buffer (``spec.write_buffer_mb``) in bytes."""
        return float(self.spec_options.get('write_buffer_mb', 1024)) * 2**20

    def _compute_spectra_by_station(self, plist: list, tag: str):
        """
        Every rank computes all station-days of its stations and writes
        them to the files of these stations, which no other rank touches.
        The stations are assigned such that the number of station-days per
        rank is as even as possible (the station with the most days first,
        each to the rank with the fewest station-days so far). The results
        are buffered and written once ``spec.write_buffer_mb`` (default
        1024 MB) is reached and at the end; the memory per rank is bounded
        by this cap plus one station-day.
        """
        tasks_per_sta: dict = {}
        for task in plist:
            tasks_per_sta.setdefault((task[0], task[1]), []).append(task)
        load = np.zeros(self.psize, dtype=int)
        mine = []
        for key in sorted(
                tasks_per_sta, key=lambda k: (-len(tasks_per_sta[k]), k)):
            rank = int(np.argmin(load))
            load[rank] += len(tasks_per_sta[key])
            if rank == self.rank:
                mine.extend(tasks_per_sta[key])
        cap = self._write_buffer_cap()
        buffer: List[dict] = []
        buffered = 0
        for net, sta, start, end, done in tqdm(
                mine, disable=self.rank != 0):
            results = {}
            self._spectrogram_for_window(
                net, sta, UTCDateTime(start), UTCDateTime(end), tag,
                results, skip=done)
            if not results:
                continue
            buffer.append(results)
            buffered += _results_nbytes(results)
            if buffered >= cap:
                self._write_spectrogram_chunks(buffer, tag)
                buffer = []
                buffered = 0
        if len(buffer):
            self._write_spectrogram_chunks(buffer, tag)

    def _compute_spectra_by_day(
            self, plist: list, tag: str, compute=None):
        """
        Used if there are fewer stations than ranks. The station-days are
        distributed over the ranks in rounds of ``psize`` tasks (one
        station-day per rank and round). In each round, rank 0 receives the
        result of every other rank in a separate message (point-to-point,
        so no single MPI message gets near the 2 GiB limit at which mpi4py
        fails with MPI_ERR_ARG) and adds it to its write buffer, which is
        written once ``spec.write_buffer_mb`` (default 1024 MB) is reached
        and at the end. Peak memory: rank 0 holds at most the buffer cap
        plus one task; all other ranks hold one task. ``compute(task,
        results)`` computes one task (defaults to one station-day; the
        inter-station cross-spectra pass their own function).
        """
        if compute is None:
            def compute(task, results):
                net, sta, start, end, done = task
                self._spectrogram_for_window(
                    net, sta, UTCDateTime(start), UTCDateTime(end), tag,
                    results, skip=done)
        cap = self._write_buffer_cap()
        buffer: List[dict] = []
        buffered = 0
        n_rounds = int(np.ceil(len(plist) / self.psize))
        for rr in tqdm(range(n_rounds), disable=self.rank != 0):
            results = {}
            ii = rr * self.psize + self.rank
            if ii < len(plist):
                compute(plist[ii], results)
            if self.rank != 0:
                self.comm.send(results, dest=0, tag=rr)
                continue
            for src in range(self.psize):
                if src:
                    results = self.comm.recv(source=src, tag=rr)
                if not results:
                    continue
                buffer.append(results)
                buffered += _results_nbytes(results)
                if buffered >= cap:
                    self._write_spectrogram_chunks(buffer, tag)
                    buffer = []
                    buffered = 0
        if self.rank == 0 and len(buffer):
            self._write_spectrogram_chunks(buffer, tag)

    def _write_spectrogram_chunks(self, results: List[dict], tag: str):
        """
        Writes the buffered spectrogram chunks of :meth:`compute_spectra`
        (a list of results dictionaries) to the hdf5 files. Called only by
        the rank that is responsible for these files.
        """
        # merge the dictionaries
        merged: dict = {}
        for r in results:
            for key, chunks in r.items():
                merged.setdefault(key, []).extend(chunks)
        for (network, station, location, channel), chunks in merged.items():
            outf = spec_FMTSTR.format(
                dir=self.specdir, network=network, station=station,
                location=location, channel=channel)
            with SpectrogramDataBase(
                    outf, options=self.opts_for_db, mode='a',
                    _force=self._allow_different_params) as sdb:
                for A, freqs, times in chunks:
                    sdb.add_spectrogram(
                        A, freqs, times, network, station, location,
                        channel, tag=tag)
            self.logger.debug(
                f'Wrote spectrogram chunk for {network}.{station}.'
                f'{location}.{channel} to {outf}.')

    def find_existing_times(
            self, tag: str = 'spectrogram') -> dict:
        """
        Returns the start times of the spectrogram chunks that are already
        in the output directory, for every station that adheres to the
        ``net`` block (the analogue of
        :meth:`seismic.correlate.correlate.Correlator.find_existing_times`).
        Files whose channel does not match ``net.component`` are ignored.

        :param tag: The tag that the spectrograms are saved under, defaults
            to 'spectrogram'.
        :type tag: str, optional
        :raises PermissionError: If an existing file was computed with
            different processing options and ``spec.allow_different_params``
            is not set.
        :return: Dictionary ``{'NET.STA': {'LOC.CHA': start times}}`` with
            the start times as sorted numpy arrays (UTC timestamps).
        :rtype: dict
        """
        net = self.options['net']
        comp = net.get('component', '*')
        ex_dict = {}
        for f in self._find_spectrograms():
            n, s, loc, cha = os.path.basename(f)[:-3].split('.')
            if not self._match_codes(n.split('-'), net.get('network', '*')) \
                    or not self._match_codes(
                        s.split('-'), net.get('station', '*')):
                continue
            if not all(fnmatch.fnmatch(c[-1], comp) for c in cha.split('-')):
                continue
            with SpectrogramDataBase(f, mode='r') as sdb:
                try:
                    old = sdb.get_options()
                except KeyError:
                    old = None
                if old is not None and old != self.opts_for_db \
                        and not self._allow_different_params:
                    diff = {k: (v, old.get(k))
                            for k, v in self.opts_for_db.items()
                            if v != old.get(k)}
                    diff.update({k: (None, v) for k, v in old.items()
                                 if k not in self.opts_for_db})
                    raise PermissionError(
                        f'The output file {f} already exists and contains '
                        'data with different processing parameters. Use '
                        'another spec.subdir or set '
                        'spec.allow_different_params. Differences are:\n'
                        'First: New parameters; Second: Old parameters\n'
                        f'{diff}')
                times = sdb.get_available_starttimes(
                    n, s, loc, cha, tag=tag)
            ex_dict.setdefault(f'{n}.{s}', {})[f'{loc}.{cha}'] = times
        return ex_dict

    def _stations_and_span(self) -> Tuple[
            List[Tuple[str, str]], UTCDateTime, UTCDateTime]:
        """
        The (network, station) codes in the archive that adhere to the
        ``net`` block and the time span to compute (``spec.read_start`` and
        ``spec.read_end``, falling back to ``co`` and then to the calendar
        windows of the dv/v computation).
        """
        net = self.options['net']
        # resolve wildcards against the data available in the archive
        try:
            avail = self.store_client.get_available_stations(
                net.get('network', '*'))
        except FileNotFoundError:
            self.logger.warning('No data available in the archive.')
            return [], None, None
        stations = []
        for n, s in avail:
            if not self._match_codes([n], net.get('network', '*')):
                continue
            if not self._match_codes([s], net.get('station', '*')):
                continue
            stations.append((n, s))
        start = self.spec_options.get(
            'read_start', self.options.get('co', {}).get('read_start', None))
        end = self.spec_options.get(
            'read_end', self.options.get('co', {}).get('read_end', None))
        if start is None or end is None:
            # use the calendar time window of the dv computation
            start = UTCDateTime(self.starttimes[0])
            end = UTCDateTime(self.endtimes[-1])
        else:
            start = UTCDateTime(start)
            end = UTCDateTime(end)
        return stations, start, end

    def _make_task_list(
            self, tag: str = 'spectrogram') -> List[
                Tuple[str, str, float, float]]:
        """
        Creates the list of (network, station, starttime, endtime, done)
        tasks for :meth:`compute_spectra`. ``done`` lists the channel
        (combination) codes ``'LOC.CHA'`` that are already in the database
        for this station-day; they are not computed again. Station-days for
        which every channel (combination) that the archive holds is already
        in the database are left out.
        """
        stations, start, end = self._stations_and_span()
        if not stations:
            return []
        tasks = [(n, s, t, t + 86400)
                 for (n, s) in stations
                 for t in np.arange(
                     start.timestamp, end.timestamp, 86400)]
        ex_dict = self.find_existing_times(tag)
        if not ex_dict:
            return [task + ([],) for task in tasks]
        todo = []
        n_part = 0
        for n, s, t0, t1 in tasks:
            files = ex_dict.get(f'{n}.{s}', {})
            done = sorted(
                k for k, times in files.items()
                if np.any((times >= t0) & (times < t1)))
            if done:
                expected = self._expected_keys(n, s, t0, t1)
                if expected and expected.issubset(done):
                    continue
                n_part += 1
            todo.append((n, s, t0, t1, done))
        if len(todo) < len(tasks) or n_part:
            self.logger.info(
                f'Skipping {len(tasks) - len(todo)} of {len(tasks)} '
                'station-days that are already in the database; '
                f'{n_part} station-days are only computed for the missing '
                'channels.')
        return todo

    def _expected_keys(
            self, network: str, station: str, start: float,
            end: float) -> set:
        """
        The channel (combination) codes ``'LOC.CHA'`` that
        :meth:`compute_spectra` writes for this station and time window,
        derived from the file names of the SDS archive (without reading
        the data). Empty if the archive has no data in this window.
        """
        locs = self._sds_channels(network, station, start, end)
        if locs is None:
            return set()
        if self.spec_options.get('combinations', 'single') == 'single':
            return {f'{self._comb(loc)}.{cha}'
                    for cha, ll in locs.items() for loc in ll}
        keys = set()
        for cha0, cha1 in itertools.combinations(sorted(locs), 2):
            for loc0 in locs[cha0]:
                for loc1 in locs[cha1]:
                    loc = self._comb('-'.join(sorted([loc0, loc1])))
                    keys.add(f'{loc}.{cha0}-{cha1}')
        return keys

    def _sds_channels(
            self, network: str, station: str, start: float,
            end: float) -> dict:
        """
        The channels and location codes ``{channel: {locations}}`` that
        the SDS archive holds for this station and time window (from the
        file names, without reading the data). None if the store client
        is not an SDS archive.
        """
        comp = self.options['net'].get('component', '*')
        sds_root = getattr(self.store_client, 'sds_root', None)
        if sds_root is None:
            return None
        locs: dict = {}
        days = [UTCDateTime(start)]
        if UTCDateTime(end - 1).julday != days[0].julday:
            days.append(UTCDateTime(end - 1))
        for day in days:
            pattern = os.path.join(
                sds_root, str(day.year), network, station, '*.D',
                f'{network}.{station}.*.*.D.{day.year}.{day.julday:03d}')
            for f in glob(pattern):
                _, _, loc, cha = os.path.basename(f).split('.')[:4]
                if fnmatch.fnmatch(cha[-1], comp):
                    locs.setdefault(cha, set()).add(loc)
        return locs

    @staticmethod
    def _match_codes(codes: List[str], patterns) -> bool:
        """
        True if all codes match the pattern(s). ``patterns`` can be a string
        (wildcards allowed) or a list of strings.
        """
        if isinstance(patterns, str):
            patterns = [patterns]
        for code in codes:
            if not any(
                    fnmatch.fnmatch(code, str(p)) for p in patterns):
                return False
        return True

    def _fft_settings(self) -> dict:
        """
        The short-time FFT settings from the ``spec`` block (window length
        in samples, overlap, averaging, taper, FFT length, etc.).
        """
        fs = self.spec_options.get('sampling_rate', 20)
        win_len = int(round(self.spec_options.get('win_len', 102.4) * fs))
        # optional zero padding: mult is an integer factor as in the code
        # of C. Sens-Schoenfelder; for mult > 1, the FFT length is rounded
        # up to the next fast length of scipy.fft (this changes df and the
        # quefrency Nyquist!)
        mult = int(self.spec_options.get('mult', 1))
        if mult < 1:
            raise ValueError('mult must be a positive integer.')
        nfft = next_fast_len(win_len * mult) if mult > 1 else None
        return dict(
            fs=fs, win_len=win_len,
            overlap=self.spec_options.get('overlap', 0.5),
            n_avg=int(self.spec_options.get('n_avg', 1)),
            averaging=self.spec_options.get('averaging', 'median'),
            amplitude_average=self.spec_options.get(
                'amplitude_average', 'power'),
            taper=self.spec_options.get('taper', 'hann'), nfft=nfft,
            fmax=self.spec_options.get('fmax', None),
            workers=int(self.spec_options.get('workers', -1)),
            dtype=np.dtype(self.spec_options.get('dtype', 'float32')),
            chunk_size=int(
                self.spec_options.get('chunk_size', DEFAULT_CHUNK_SIZE)))

    def _spectrogram_for_window(
        self, network: str, station: str, starttime: UTCDateTime,
            endtime: UTCDateTime, tag: str, results: dict,
            skip: List[str] = None):
        """
        Computes the spectrogram chunks for one station and one continuous
        time window. Results are appended to the ``results`` dictionary in
        place (keyed by the channel combination codes). Channel
        (combination) codes ``'LOC.CHA'`` in ``skip`` are already in the
        database and are not computed.
        """
        skip = set(skip or [])
        st = self.store_client._load_local(
            network, station, '*', '*', starttime, endtime,
            attach_response=True, _check_times=False)
        if not st or not len(st):
            warnings.warn(
                f'No data found for {network}.{station} in window '
                f'{starttime} - {endtime}.')
            return
        # select the requested components
        comp = self.options['net'].get('component', '*')
        channels = sorted(set(
            tr.stats.channel for tr in st
            if fnmatch.fnmatch(tr.stats.channel[-1], comp)))
        fs = self.spec_options.get('sampling_rate', 20)
        win_len = int(round(
            self.spec_options.get('win_len', 102.4) * fs))
        overlap = self.spec_options.get('overlap', 0.5)
        n_avg = int(self.spec_options.get('n_avg', 1))
        combinations = self.spec_options.get('combinations', 'single')
        averaging = self.spec_options.get('averaging', 'median')
        amplitude_average = self.spec_options.get(
            'amplitude_average', 'power')
        taper = self.spec_options.get('taper', 'hann')
        # optional zero padding: mult is an integer factor as in the code
        # of C. Sens-Schoenfelder; for mult > 1, the FFT length is rounded
        # up to the next fast length of scipy.fft (this changes df and the
        # quefrency Nyquist!)
        mult = int(self.spec_options.get('mult', 1))
        if mult < 1:
            raise ValueError('mult must be a positive integer.')
        nfft = win_len * mult if mult > 1 else None
        if nfft is not None:
            nfft = next_fast_len(nfft)
        fmax = self.spec_options.get('fmax', None)
        workers = int(self.spec_options.get('workers', -1))
        dtype = np.dtype(self.spec_options.get('dtype', 'float32'))
        chunk_size = int(
            self.spec_options.get('chunk_size', DEFAULT_CHUNK_SIZE))
        spec_kwargs = dict(
            n_avg=n_avg, averaging=averaging,
            amplitude_average=amplitude_average, taper=taper, nfft=nfft,
            fmax=fmax, workers=workers, dtype=dtype, chunk_size=chunk_size)
        st = self._preprocess_stream(st)
        if not len(st):
            return
        # process each contiguous trace chunk separately
        per_cha: dict = {}
        for tr in st:
            per_cha.setdefault(tr.stats.channel, []).append(tr)
        if combinations == 'single':
            for cha in channels:
                if cha not in per_cha:
                    continue
                for tr in per_cha[cha]:
                    if f'{self._comb(tr.stats.location)}.{cha}' in skip:
                        continue
                    A, freqs, t_rel = amplitude_spectrogram(
                        tr.data, tr.stats.sampling_rate, win_len, overlap,
                        **spec_kwargs)
                    if not A.shape[1]:
                        continue
                    times = t_rel + tr.stats.starttime.timestamp
                    key = (network, station,
                           self._comb(tr.stats.location), cha)
                    results.setdefault(key, []).append((A, freqs, times))
        elif combinations == 'same_station':
            # compute the window spectra of every channel once; all
            # same-station cross-spectra are then formed from them
            # (n_cha FFTs instead of n_pairs * 2)
            U_by_cha: dict = {}
            if skip:
                # only the channels of pairs that are still missing
                locs = {c: {tr.stats.location for tr in per_cha.get(c, [])}
                        for c in channels}
                needed = set()
                for cha0, cha1 in itertools.combinations(channels, 2):
                    for loc0 in locs[cha0]:
                        for loc1 in locs[cha1]:
                            loc = self._comb('-'.join(sorted([loc0, loc1])))
                            pair = '-'.join(sorted([cha0, cha1]))
                            if f'{loc}.{pair}' not in skip:
                                needed.update((cha0, cha1))
                channels = [c for c in channels if c in needed]
            for cha in channels:
                for tr in per_cha.get(cha, []):
                    U, starts, freqs = _window_spectra(
                        tr.data, tr.stats.sampling_rate, win_len, overlap,
                        taper=taper, nfft=nfft, fmax=fmax, workers=workers,
                        dtype=dtype, chunk_size=chunk_size)
                    if not len(starts):
                        continue
                    U_by_cha.setdefault(cha, []).append((tr, U, starts))
            for cha0, cha1 in itertools.combinations(channels, 2):
                # all combinations of contiguous chunks of both channels
                for tr0, U0, starts0 in U_by_cha.get(cha0, []):
                    for tr1, U1, starts1 in U_by_cha.get(cha1, []):
                        key = (
                            self._comb(network), self._comb(station),
                            self._comb('-'.join(sorted(
                                [tr0.stats.location,
                                 tr1.stats.location]))),
                            '-'.join(sorted([cha0, cha1])))
                        if f'{key[2]}.{key[3]}' in skip:
                            continue
                        if (tr0.stats.starttime == tr1.stats.starttime
                                and len(tr0.data) == len(tr1.data)
                                and tr0.stats.sampling_rate
                                == tr1.stats.sampling_rate):
                            # identical window grids: form the
                            # cross-spectra directly from the stored FFTs
                            A = cross_spectrogram_from_spectra(
                                U0, U1, n_avg=n_avg, averaging=averaging,
                                amplitude_average=amplitude_average)
                            if not A.shape[0]:
                                continue
                            n_groups = A.shape[0]
                            fs0 = tr0.stats.sampling_rate
                            times = starts0[:n_groups * n_avg:n_avg] / fs0 \
                                + tr0.stats.starttime.timestamp
                            results.setdefault(key, []).append(
                                (A.T, freqs, times))
                            continue
                        # partial overlap: cut to the common span
                        for trA, trB in _common_span(tr0, tr1):
                            A, freqs, t_rel = cross_spectrogram(
                                trA.data, trB.data,
                                trA.stats.sampling_rate, win_len, overlap,
                                **spec_kwargs)
                            if not A.shape[1]:
                                continue
                            times = t_rel + trA.stats.starttime.timestamp
                            results.setdefault(key, []).append(
                                (A, freqs, times))
        else:
            raise ValueError(
                f"combinations='{combinations}' is unknown. Use 'single', "
                "'same_station', or 'between_stations'.")

    # ------------------------------------------------------------------
    # inter-station cross-spectra
    # ------------------------------------------------------------------
    def _compute_cross_station_spectra(self, tag: str):
        """
        Computes the inter-station cross-spectrograms
        (``spec.combinations: 'between_stations'``; eq. 16 in
        Sens-Schoenfelder, 2026, applied to channel pairs of different
        stations).

        The work is distributed over the ranks by day: for every day, a
        rank loads all stations, computes the window spectra of every
        channel once on a common window grid, and forms the cross-spectra
        of all requested pairs from them. Rank 0 collects and writes the
        results (as in the by-day path of :meth:`compute_spectra`).
        """
        if int(self.spec_options.get('n_avg', 1)) < 2 and self.rank == 0:
            msg = (
                "combinations='between_stations' with n_avg=1: the "
                "modulus of a single-window cross-spectrum is the product "
                "of the two amplitude spectra, so the inter-station phase "
                "(coherence) is lost. Average several windows (n_avg > 1) "
                "to obtain the cross-spectrum of eq. 16.")
            warnings.warn(msg)
            self.logger.warning(msg)
        if self.rank == 0:
            try:
                plist = self._make_cross_station_task_list(tag)
            except Exception as e:
                plist = e
        else:
            plist = None
        plist = self.comm.bcast(plist, root=0)
        if isinstance(plist, Exception):
            raise plist
        if not len(plist):
            return

        def compute(task, results):
            stations, start, end, done = task
            self._cross_station_spectra_for_window(
                stations, UTCDateTime(start), UTCDateTime(end), results,
                skip=done)

        self._compute_spectra_by_day(plist, tag, compute=compute)

    def _make_cross_station_task_list(
            self, tag: str = 'spectrogram') -> List[tuple]:
        """
        Creates the list of (stations, starttime, endtime, done) tasks for
        the inter-station cross-spectra (one task per day). ``done`` holds
        the codes ``'NET0-NET1.STA0-STA1.LOC.CHA0-CHA1'`` that are already
        in the database for this day. Days for which every expected pair
        is in the database are left out.
        """
        stations, start, end = self._stations_and_span()
        if len(stations) < 2:
            self.logger.warning(
                "combinations='between_stations' needs at least two "
                "stations.")
            return []
        days = np.arange(start.timestamp, end.timestamp, 86400)
        ex_dict = self.find_existing_times(tag)
        todo = []
        n_part = 0
        for t0 in days:
            t1 = t0 + 86400
            done = sorted(
                f'{ns}.{k}' for ns, files in ex_dict.items()
                for k, times in files.items()
                if np.any((times >= t0) & (times < t1)))
            if done:
                expected = self._expected_pair_keys(stations, t0, t1)
                if expected and expected.issubset(done):
                    continue
                n_part += 1
            todo.append((stations, t0, t1, done))
        if len(todo) < len(days) or n_part:
            self.logger.info(
                f'Skipping {len(days) - len(todo)} of {len(days)} days that '
                f'are already in the database; {n_part} days are only '
                'computed for the missing station pairs.')
        return todo

    def _pair_key(self, id0: str, id1: str) -> Tuple[str, str, str, str]:
        """
        The (network, station, location, channel) combination codes of
        the pair of the seed ids ``id0`` and ``id1``, sorted as in the
        :class:`~seismic.correlate.correlate.Correlator`.
        """
        n0, s0, l0, c0 = id0.split('.')
        n1, s1, l1, c1 = id1.split('.')
        nc, sc, lc, cc = sort_comb_name_alphabetically(
            n0, s0, n1, s1, l0, l1, c0, c1)
        return (
            '-'.join(nc), '-'.join(sc), self._comb('-'.join(lc)),
            '-'.join(cc))

    def _pair_requested(self, id0: str, id1: str) -> bool:
        """
        True if the cross-spectrum of the seed ids ``id0`` and ``id1``
        (``'NET.STA.LOC.CHA'``) is to be computed: the channels have to
        belong to different stations and, if ``spec.xcombinations`` is
        set, the pair has to be in that list (same syntax as
        ``co.xcombinations``: ``NET0-NET1.STA0-STA1[.CHA0-CHA1]``).
        """
        n0, s0 = id0.split('.')[:2]
        n1, s1 = id1.split('.')[:2]
        if (n0, s0) == (n1, s1):
            return False
        rcombis = self.spec_options.get('xcombinations', None)
        if rcombis:
            return is_in_xcombis(id0, id1, rcombis)
        return True

    def _expected_pair_keys(
            self, stations: List[Tuple[str, str]], start: float,
            end: float) -> set:
        """
        The codes ``'NET0-NET1.STA0-STA1.LOC.CHA0-CHA1'`` that the
        inter-station computation writes for this time window, derived
        from the file names of the SDS archive. Empty if the store client
        is not an SDS archive.
        """
        ids = []
        for n, s in stations:
            locs = self._sds_channels(n, s, start, end)
            if locs is None:
                return set()
            ids.extend(
                f'{n}.{s}.{loc}.{cha}'
                for cha, ll in locs.items() for loc in ll)
        keys = set()
        for id0, id1 in itertools.combinations(sorted(ids), 2):
            if self._pair_requested(id0, id1):
                keys.add('.'.join(self._pair_key(id0, id1)))
        return keys

    def _cross_station_spectra_for_window(
        self, stations: List[Tuple[str, str]], starttime: UTCDateTime,
            endtime: UTCDateTime, results: dict, skip: List[str] = None):
        """
        Computes the inter-station cross-spectrogram chunks for one time
        window (usually a day) and appends them to ``results`` in place.

        The short-time windows of all channels are placed on a common grid
        that starts at ``starttime`` (window ``k`` starts at
        ``starttime + k * step / fs``), so the window spectra of every
        channel are computed only once and the cross-spectra of every pair
        are formed from the windows that both channels have. Groups of
        ``n_avg`` windows are aligned to the same grid and only complete
        groups (all ``n_avg`` windows available at both stations) are
        used. A sub-sample offset between the stations only adds a
        constant phase to the cross-spectrum and does not change its
        modulus.
        """
        skip = set(skip or [])
        fft = self._fft_settings()
        fs = fft['fs']
        win_len, overlap, n_avg = fft['win_len'], fft['overlap'], fft['n_avg']
        _, step = _window_indices(win_len, win_len, overlap)
        comp = self.options['net'].get('component', '*')
        # window spectra of every channel on the common grid
        spectra: dict = {}
        freqs = None
        for network, station in stations:
            st = self.store_client._load_local(
                network, station, '*', '*', starttime, endtime,
                attach_response=True, _check_times=False)
            if not st or not len(st):
                continue
            st = Stream([
                tr for tr in st if fnmatch.fnmatch(tr.stats.channel[-1], comp)
            ])
            st = self._preprocess_stream(st)
            for tr in st:
                if not np.isclose(tr.stats.sampling_rate, fs):
                    self.logger.warning(
                        f'{tr.id} has a sampling rate of '
                        f'{tr.stats.sampling_rate} Hz instead of {fs} Hz. '
                        'Skipping...')
                    continue
                # first grid window that starts within the trace
                offset = int(round((tr.stats.starttime - starttime) * fs))
                k0 = -(-offset // step)
                data = tr.data[k0 * step - offset:]
                U, starts, freqs = _window_spectra(
                    data, fs, win_len, overlap, taper=fft['taper'],
                    nfft=fft['nfft'], fmax=fft['fmax'],
                    workers=fft['workers'], dtype=fft['dtype'],
                    chunk_size=fft['chunk_size'])
                if not len(starts):
                    continue
                spectra.setdefault(tr.id, []).append(
                    (k0 + starts // step, U))
        # one sorted array of window indices and spectra per channel
        for sid, chunks in spectra.items():
            idx = np.concatenate([c[0] for c in chunks])
            U = np.concatenate([c[1] for c in chunks])
            idx, ii = np.unique(idx, return_index=True)
            spectra[sid] = (idx, U[ii])
        for id0, id1 in itertools.combinations(sorted(spectra), 2):
            if not self._pair_requested(id0, id1):
                continue
            key = self._pair_key(id0, id1)
            if '.'.join(key) in skip:
                continue
            # same order as the combination code (u0 * conj(u1))
            if id1.replace('.', '') < id0.replace('.', ''):
                id0, id1 = id1, id0
            idx0, U0 = spectra[id0]
            idx1, U1 = spectra[id1]
            common, i0, i1 = np.intersect1d(
                idx0, idx1, assume_unique=True, return_indices=True)
            groups, inv, counts = np.unique(
                common // n_avg, return_inverse=True, return_counts=True)
            full = counts[inv] == n_avg
            if not np.any(full):
                continue
            A = cross_spectrogram_from_spectra(
                U0[i0[full]], U1[i1[full]], n_avg=n_avg,
                averaging=fft['averaging'],
                amplitude_average=fft['amplitude_average'])
            times = starttime.timestamp + groups[counts == n_avg] \
                * n_avg * step / fs
            results.setdefault(key, []).append((A.T, freqs, times))

    @staticmethod
    def _comb(code: str) -> str:
        """Placeholder for empty location codes."""
        return code if code else '-'

    def _preprocess_stream(self, st: Stream) -> Stream:
        """
        Basic preprocessing of the stream: optional response removal,
        detrending, and downsampling to the requested sampling rate.
        Returns a stream holding one trace per contiguous chunk of data.
        """
        out = Stream()
        remove_response = self.spec_options.get('remove_response', False)
        fs = self.spec_options.get('sampling_rate', 20)
        for tr in st.split():
            try:
                if remove_response:
                    tr.remove_response(water_level=60)
                tr.detrend('linear')
                if tr.stats.sampling_rate > fs:
                    mu.resample_or_decimate(tr, fs)
                out.append(tr)
            except Exception as e:
                self.logger.warning(
                    'Error while preprocessing trace %s: %s. Skipping...' % (
                        tr.id, e))
        return out

    def compute_velocity_change(
        self, network: str, station: str, location: str, channel: str,
            ref_trcs: np.ndarray = None):
        """
        Computes the velocity change for one channel (combination) using
        the spectrogram that was previously computed with
        :meth:`compute_spectra`. The result is saved as a
        :class:`~seismic.monitor.dv.DV` object with ``method='spectral'``
        into ``dv_subdir`` and plotted if requested.

        :param network: Network (combination) code
        :type network: str
        :param station: Station (combination) code
        :type station: str
        :param location: Location (combination) code
        :type location: str
        :param channel: Channel (combination) code
        :type channel: str
        :param ref_trcs: Feed in one or several custom reference spectra
            (normalised like the output of
            :func:`~seismic.spectroscopy.spectra.normalise_fluctuations`).
            If None, the program will determine the reference spectra from
            the ``dt_ref`` option in the config. Defaults to None.
        :type ref_trcs: np.ndarray, optional
        """
        self.logger.info(
            f'Computing spectral velocity change for {network}.{station}.'
            f'{location}.{channel}.')
        location = location if location else '-'
        specf = spec_FMTSTR.format(
            dir=self.specdir, network=network, station=station,
            location=location, channel=channel)
        with SpectrogramDataBase(specf, mode='r') as sdb:
            A, freqs, times = sdb.get_spectrogram(
                network, station, location, channel)

        # bin the spectrogram into the calendar time windows
        averaging = self.spec_options.get('averaging', 'median')
        A_bin = np.full((A.shape[0], len(self.starttimes)), np.nan)
        if np.any(np.diff(times) < 0):
            order = np.argsort(times, kind='stable')
            times, A = times[order], A[:, order]
        # times are sorted: each bin is a slice (a view, no copy)
        i0s = np.searchsorted(times, self.starttimes, side='left')
        i1s = np.searchsorted(times, self.endtimes, side='left')
        for k, (i0, i1) in enumerate(zip(i0s, i1s)):
            if i1 > i0:
                A_bin[:, k] = _average(A[:, i0:i1], 1, averaging)
        del A

        # split into smooth and fluctuating parts and normalise
        split = self.spec_options.get('split', {'method': 'gaussian'})
        args = deepcopy(split.get('args', {}))
        A_s, A_f = split_spectrum(
            A_bin, freqs, method=split.get('method', 'gaussian'), **args)
        del A_bin
        self._check_quefrency_sampling(freqs, split)
        # 'eq12' is the frequency-dependent normalisation of eq. 12 in
        # Sens-Schoenfelder (2026); 'energy' is a per-column RMS
        # normalisation over a frequency band (one scalar per time step;
        # the approach used, e.g., in the code of C. Sens-Schoenfelder
        # with normalize(2, 5)).
        normalisation = self.spec_options.get('normalisation', 'eq12')
        if normalisation == 'eq12':
            A_f_norm = normalise_fluctuations(A_f, A_s)
        elif normalisation == 'energy':
            A_f_norm = normalise_energy(
                A_f, freqs, band=self.spec_options.get('normalisation_band'))
        else:
            raise ValueError(
                f"normalisation='{normalisation}' is unknown. Use 'eq12' "
                "or 'energy'.")
        del A_s, A_f

        # extract the reference spectra
        if ref_trcs is None:
            ref_trcs = self._extract_reference(
                A_f_norm, deepcopy(self.spec_options['dt_ref']))

        # measure the stretch
        dv_dict = spectral_stretch(
            A_f_norm, freqs, ref_trcs,
            freq_min=self.spec_options['freq_min'],
            freq_max=self.spec_options['freq_max'],
            stretch_range=self.spec_options.get('stretch_range', 0.03),
            stretch_steps=self.spec_options.get('stretch_steps', 1001))

        # assemble the stats
        stats = SpecStats()
        stats['network'] = network
        stats['station'] = station
        stats['location'] = location
        stats['channel'] = channel
        stats['corr_start'] = [
            UTCDateTime(t) for t in self.starttimes]
        stats['corr_end'] = [UTCDateTime(t) for t in self.endtimes]
        # the "lag time" axis of CorrStats is the frequency axis here
        stats['sampling_rate'] = freqs[1] - freqs[0]
        stats['npts'] = len(freqs)
        stats['start_lag'] = freqs[0]

        dv_processing = {
            'freq_min': self.spec_options['freq_min'],
            'freq_max': self.spec_options['freq_max'],
            # lapse time windows are meaningless for the spectral method
            'tw_start': 0.,
            'tw_len': 0.,
            'method': 'spectral',
            'split': split,
            'normalisation': normalisation,
            'sampling_rate': self.spec_options.get('sampling_rate', 20)}
        dv = DV(
            dv_dict['corr'], dv_dict['value'], 'stretch',
            dv_dict.get('sim_mat', np.array([])), dv_dict['second_axis'],
            'spectral', stats, dv_processing=dv_processing)

        outf = os.path.join(
            self.outdir, f'DV-{network}.{station}.{location}.{channel}')
        dv.save(outf)
        if self.spec_options.get('plot_vel_change', False):
            fname = f'{network}_{station}_{location}_{channel}_spectral'
            savedir = os.path.join(
                self.proj_dir, self.options['fig_subdir'])
            dv.plot(
                save_dir=savedir, figure_file_name=fname,
                normalize_simmat=True, sim_mat_Clim=[-1, 1])
        return dv

    def _check_quefrency_sampling(self, freqs: np.ndarray, split: dict):
        """
        Warns (once) if the fluctuating part of the spectra is undersampled
        along the frequency axis. The spectrum of a short-time window of
        the length ``win_len`` contains fluctuations up to the quefrency
        ``win_len`` (s), whereas the frequency spacing ``df`` limits the
        resolvable quefrencies to ``1 / (2 df)``, which is ``win_len / 2``
        without zero padding. The stretching then interpolates an
        undersampled (aliased) spectrum, which biases the dv/v towards
        zero (values pinned at exactly 0) and increases the scatter. Zero
        padding (``spec.mult``, e.g. 4) or a quefrency band-pass well below
        the Nyquist quefrency avoids this.
        """
        if getattr(self, '_warned_quefrency', False):
            return
        q_nyq = 1 / (2 * (freqs[1] - freqs[0]))
        q_top = float(self.spec_options.get('win_len', 102.4))
        if split.get('method', 'gaussian') == 'bandpass':
            band = split.get('args', {}).get('band')
            if band is not None:
                q_top = min(q_top, max(float(q) for q in band))
        if q_top > 0.5 * q_nyq:
            msg = (
                f'The fluctuating part of the spectra reaches quefrencies of '
                f'up to {q_top:g} s, but the frequency spacing only resolves '
                f'quefrencies up to {q_nyq:g} s. The stretching then '
                'interpolates an undersampled spectrum, which biases the '
                'dv/v towards zero and increases its scatter. Zero pad the '
                'short-time FFT (e.g., spec.mult: 4) or restrict the '
                'fluctuations to quefrencies well below '
                f'{q_nyq:g} s (split method \'bandpass\').')
            warnings.warn(msg)
            self.logger.warning(msg)
            self._warned_quefrency = True

    def _extract_reference(
            self, A_f_norm: np.ndarray, dt_ref: dict) -> np.ndarray:
        """
        Extracts one or several reference spectra from the normalised
        fluctuating spectrogram. Follows the semantics of
        :meth:`seismic.correlate.stream.CorrBulk.extract_multi_trace`.

        :param A_f_norm: The normalised fluctuating spectrogram.
        :type A_f_norm: np.ndarray
        :param dt_ref: Dictionary with the keys ``win_inc`` (length of the
            reference windows in days; 0 for a single reference over the
            whole time), ``method`` ('mean' or 'median'), ``percentile``
            (unused, kept for compatibility with ``dv.dt_ref``), and
            optionally ``time_windows`` (list of tuples with start and end
            times).
        :type dt_ref: dict
        :return: The reference spectrum (nf,) or the reference spectra
            (n_ref, nf).
        :rtype: np.ndarray
        """
        method = dt_ref.get('method', 'mean')
        if method not in ('mean', 'median'):
            raise ValueError(
                f"method='{method}' is not supported. Use 'mean' or "
                "'median'.")
        mean_f = np.nanmean if method == 'mean' else np.nanmedian
        starts = np.array(self.starttimes)
        ends = np.array(self.endtimes)

        def extract(sel):
            if not np.any(sel):
                raise ValueError(
                    'The reference time window does not contain any data.')
            return mean_f(A_f_norm[:, sel], axis=1)

        time_windows = dt_ref.get('time_windows')
        if time_windows:
            refs = []
            for tw in time_windows:
                if isinstance(tw[0], str):
                    tw = (UTCDateTime(tw[0]), UTCDateTime(tw[1]))
                sel = (starts >= tw[0].timestamp) & (starts < tw[1].timestamp)
                refs.append(extract(sel))
            return np.array(refs)
        win_inc = dt_ref.get('win_inc', 0)
        if not win_inc:
            return extract(np.ones_like(starts, dtype=bool))[None, :]
        inc_s = win_inc * 86400
        refs = []
        start = starts[0]
        while start < ends[-1]:
            end = start + inc_s
            sel = (starts >= start - inc_s / 2) & (starts < end + inc_s / 2)
            refs.append(extract(sel))
            start = end
        return np.array(refs)

    def compute_velocity_change_bulk(self):
        """
        Compute the spectral velocity change for all spectrograms that
        adhere to the ``net`` block of the parameter file using MPI.

        This function will just call
        :meth:`~seismic.spectroscopy.spectroscope.Spectroscope.\
compute_velocity_change` several times.
        """
        if self.rank == 0:
            plist = []
            net = self.options['net']
            for f in self._find_spectrograms():
                fname = os.path.basename(f)
                n, s, l, c = fname.split('.')[:4]
                if not self._match_codes(n.split('-'), net.get(
                        'network', '*')):
                    continue
                if not self._match_codes(s.split('-'), net.get(
                        'station', '*')):
                    continue
                with SpectrogramDataBase(f, mode='r') as sdb:
                    chas = sdb.get_available_channels(
                        'spectrogram', n, s, l)
                plist.extend([f, n, s, l, c] for c in chas)
        else:
            plist = None
        plist = self.comm.bcast(plist, root=0)
        pmap = np.arange(len(plist)) * self.psize / len(plist)
        pmap = pmap.astype(np.int32)
        ind = pmap == self.rank
        ind = np.arange(len(plist), dtype=int)[ind]

        # Assign a task to each rank
        for ii in tqdm(ind):
            f, net, stat, loc, cha = plist[ii]
            try:
                self.compute_velocity_change(net, stat, loc, cha)
            except KeyError:
                self.logger.exception(
                    f'No spectrogram data found for {net}.{stat}.{loc}.'
                    f'{cha} in file {f}.')
            except Exception as e:
                self.logger.exception(f'{e} for file {f}.')

    def _find_spectrograms(self) -> List[str]:
        """Finds all spectrogram files in the spectrogram directory."""
        return sorted(glob(spec_FMTSTR.format(
            dir=self.specdir, network='*', station='*',
            location='*', channel='*')))


def _results_nbytes(results: dict) -> int:
    """
    Memory in bytes of the spectrogram chunks in a results dictionary of
    :meth:`Spectroscope.compute_spectra`.
    """
    return sum(
        A.nbytes for chunks in results.values() for A, _, _ in chunks)


def _common_span(
        tr0: Trace, tr1: Trace) -> List[Tuple[Trace, Trace]]:
    """
    Cuts two traces to their common time span. Returns a list of pairs of
    traces for all contiguous, overlapping chunks. Overlapping chunks are
    paired based on their overlap in time; gaps in either trace are
    excluded.
    """
    traces = []
    for tra in tr0.split():
        for trb in tr1.split():
            start = max(tra.stats.starttime, trb.stats.starttime)
            end = min(tra.stats.endtime, trb.stats.endtime)
            if start >= end:
                continue
            ta = tra.copy().trim(
                start, end, nearest_sample=True, pad=False)
            tb = trb.copy().trim(
                start, end, nearest_sample=True, pad=False)
            if not len(ta.data) or not len(tb.data):
                continue
            n = min(len(ta.data), len(tb.data))
            # (slicing a Trace returns its data array, not a Trace)
            ta.data = ta.data[:n]
            tb.data = tb.data[:n]
            traces.append((ta, tb))
    return traces
