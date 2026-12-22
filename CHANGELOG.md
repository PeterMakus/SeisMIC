# Changelog

All notable changes to SeisMIC are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions before 1.0.0 are summarised from the
[GitHub release notes](https://github.com/PeterMakus/SeisMIC/releases).

## [Unreleased]

### Fixed
- `dt_ref` method `'median'` (`corr_mat_extract_trace`) returned an all-NaN
  reference trace, and hence an all-NaN dv/v, as soon as any correlation
  contained NaNs (e.g. days without data); masked values are now ignored
  as for `'mean'`.
- `dv: tw_len: None` (use the whole correlation function) crashed with a
  `TypeError` in `Monitor.compute_velocity_change`. It also measured the
  final stretch on the already stretch-corrected data (which returned
  zero velocity change), because `correct_stretch` works in place on the
  same object; the uncorrected data are now kept in a copy.

### Changed
- `Monitor.compute_velocity_change` now reads only the lags that the dv/v
  estimate needs from the correlation files instead of the full
  `+-lengthToSave` lag range: a lag window around the zero lag that covers
  the lapse time window (`tw_start + tw_len`, travel time included) plus
  margins for the stretching of the reference traces
  (`stretch_range`), the edge transients of the IIR bandpass, the taper of
  the stretch correction, and lag-axis preprocessing
  (see `_required_lag_halfwindow`). The traces are normalised while reading
  by the absolute maximum of the full traces, so the normalised data are
  bitwise identical to the full-length pipeline; dv/v values are
  unaffected (deviations after the filter at the float64 rounding level,
  dv/v values bitwise identical in all tested configurations). The
  full-length read is used when the required window reaches beyond
  `lengthToSave`, for `tw_len = None`, for `sides='single'` with two-sided
  correlations, and for lag-axis preprocessing that cannot be reproduced on
  a truncated trace (a log message is emitted). This can reduce the peak
  memory of the read/normalize/stacking stages by the ratio of stored lag
  range to required lag window (see `benchmarks/monitor_memory.py`).
- Reduced the peak memory footprint of `Monitor.compute_velocity_change` by
  up to ~35% without changing any numerical result (verified bitwise by a
  new golden test, `tests/test_monitor_golden.py`): `np.delete` is skipped
  in `CorrStream.create_corr_bulk` when no trace has to be removed, matrices
  are cleaned of non-finite values once at the outermost entry point instead
  of being copied by `np.nan_to_num` in every function of the stretch
  estimation, the similarity-matrix normalization in
  `stretch_mod.velocity_change_estimate` and
  `stretch_mod.compare_with_modified_reference` is evaluated in place in row
  chunks, `compare_with_modified_reference` no longer allocates two unused
  full-size masks, and `Monitor.compute_velocity_change` trims the
  correlation matrix without copying it first.

## [1.0.1] - 2026-12-11

### Fixed
- `Monitor.compute_components_average('AutoComponents')`, the default, always
  raised a `TypeError`.
- `Monitor.compute_velocity_change` raised an `UnboundLocalError` instead of
  the intended `ValueError` when the lapse time window was longer than
  `lengthToSave` and `compute_tt` was `False`.
- Replacements in file structure descriptors of `read_from_filesystem`
  (e.g., `%CHA('BH','')`) were never applied.
- `read_from_filesystem` stepped in the wrong direction for file structures
  whose finest time unit is the year (`%Y`).

### Changed
- Test coverage raised from 77% to 87%, with new tests for `Monitor`, the
  local file system readers, and the waveform coherence and stretching
  helpers.

## [1.0.0] - 2026-12-11

The first stable release. The version numbers 0.8.x, 0.9.x, 0.10.0 and 0.11.0
were only used on `dev` and were never released, so their changes are listed
here. The new ambient noise spectroscopy module is still in **beta**: its
interface and defaults may change in minor releases, and the inter-station
cross-spectra have so far only been tested on synthetic data and one station
of a single network.

### Added
- **Ambient noise spectroscopy (beta)** (new module `seismic.spectroscopy`, #120):
  measure dv/v from the fluctuating part of single-station amplitude spectra
  and cross-spectra, without computing correlations, following
  [Sens-Schoenfelder (2026, GJI 247, ggag333)](https://doi.org/10.1093/gji/ggag333).
  - `Spectroscope` computes spectrograms from raw data with MPI and stores
    them in HDF5 databases; existing station-days and channels are skipped,
    so databases can be extended later.
  - Spectral split into a smooth and a fluctuating part (Gaussian by default,
    zero-phase quefrency band-pass as an alternative), energy or eq. 12
    normalisation, mean or median averaging (median by default), and a fast
    FFT path.
  - Inter-station cross-spectra (`spec.combinations: 'between_stations'`,
    optionally restricted with `spec.xcombinations`): the window spectra of
    every channel are computed once per day on a common window grid and all
    station pairs are formed from them.
  - Warning when the fluctuating part of the spectra is undersampled along
    the frequency axis (no zero padding), which biases the spectral dv/v
    towards zero; `spec.mult: 4` avoids it.
  - New plotting functions for split spectrograms.
  - New tutorial notebook `examples/spectroscopy.ipynb`, including a
    comparison with coda-wave stretching.
- **Data availability overview** (#93): tables and plots of the available raw
  data, instrument responses and correlations, built from file names and
  hdf5 group names without loading waveforms.
  - `Store_Client.get_data_availability()`: one row per channel and day of
    raw data; `check_coverage=True` reads the miniseed headers to get the
    covered fraction of each day.
  - `Store_Client.get_response_availability()`: channel epochs in the
    inventory and whether they hold a response.
  - `seismic.db.corr_hdf5.get_correlation_availability()`: correlation
    windows per tag and channel combination.
  - New module `seismic.plot.plot_availability` with
    `plot_data_availability()` and `plot_correlation_availability()`
    (colour-blind friendly palette by default).
  - All tables are lists of dicts or, with `as_dataframe=True`, pandas
    DataFrames (pandas is optional).
- Tutorial notebooks are now rendered in the documentation (#94, #121, #122).
- New `corr_args` option `write_every` to write correlations every K windows.
- HDF5 correlation files now carry a `header_convention` attribute; opening a
  file written before 0.8.0 issues a warning.
- Benchmarks in `benchmarks/`.
- Optional GPU evaluation of the correlation step via
  [CuPy](https://cupy.dev/) (new install extra `seismic[gpu]`). Enable with
  `co.gpu` (default `False`); `co.gpu_mem_gb` sets the device memory budget
  per rank in GiB (default 2). Results agree with the CPU path to float32
  round-off (~1e-6 relative), but are not bitwise identical. Only the
  correlation kernel runs on the GPU; reading and preprocessing stay on the
  CPU, so start one MPI rank per CPU core and let the ranks share the GPU(s)
  (CUDA MPS recommended). On five months of real data (33 ranks, one GPU) a run
  took 43 min instead of 4 h 38 min on the CPU.

### Changed
- New SeisMIC logo (light and dark variants, icon and favicon in
  `docs/source/figures/logo/`), used in the README, the docs header and the
  tutorials. The docs now have a favicon.
- **Breaking (header convention, 0.8.0):** in the mseed-style headers of
  `CorrTrace`, `evla`, `evlo` and `evel` now hold the coordinates of the
  virtual source (the first station in the trace name) and `stla`, `stlo`,
  `stel` those of the receiver. Before, this was the other way round.
  Azimuth and back-azimuth were already correct and are unchanged.
- Faster and leaner correlation (#118): forward FFT in single precision via
  `scipy.fft`, each rank only allocates its own rows of the FFT and
  correlation matrices, the spectral power is computed once per trace, phase
  rotation is skipped for aligned windows, in-place preprocessing, memoised
  station-pair geometry, and `uniform_filter1d` smoothing. Correlations
  differ from 0.7.2 only at the level of single-precision rounding.
- Packaging moved from `setup.cfg`/`setup.py` to `pyproject.toml` (PEP 621).
  Optional extras `tests` and `docs` are available
  (`pip install -e ".[tests,docs]"`).
- Requires NumPy > 2 and ObsPy 1.5; supports Python 3.10 to 3.14.
- Errors in the correlation workflow are now logged with their traceback.
- Each MPI rank correlates only the combinations of the files it writes when
  there are at least 8 combinations per rank, so the full correlation matrix
  is no longer gathered; with fewer, the even split is kept.
- FFT thread pools are sized from the cores allocated to the process
  (`os.sched_getaffinity`) instead of all cores of the node.
- Stage timings per window are logged at INFO level.
- Faster spectroscopy: with `n_avg = 1` the spectrogram skips the (no-op)
  averaging step (about 5x faster per channel-day), and the binning into
  the dv/v time windows slices the time-sorted spectrogram and uses
  `np.median` instead of `np.nanmedian` when a bin has no gaps (about 2x
  faster). Results are unchanged.

### Fixed
- Spectroscopy: same-station cross-spectra of channels whose traces start at
  different samples crashed (`AttributeError` in `_common_span`).
- Spectral dv/v: the stretch axis (`DV.second_axis`) is now ascending, so
  `DV.plot` shows the similarity matrix of spectral dv/v with positive dv/v up
  like the correlation-based dv/v (previously, the axis was inverted). DV files
  saved earlier keep the old axis.
- Output files are assigned to MPI ranks by a stable hash of their path, so
  two ranks can no longer write to the same HDF5 file when stations come and
  go between windows (`BlockingIOError: unable to lock file`).
- `preprocess_stream` accepts `preProcessing=None` again and skips the
  polarity correction for empty inventories.
- Wrong sign-convention note in the `time_stretch_apply` docstring (#115).
- Documentation build on GitHub Actions.
- Writing correlations was quadratic in the number of traces per write (one
  `CorrStream.select` per output file); now a single pass (155 s -> 13 s for
  7140 correlations of one window on one rank).
- `combine_stats` no longer calls `inv.select` for every pair.
- Correlator log messages were written to the Store_Client's log file (in
  `./log`) when a Store_Client was created first; every class now logs to its
  own file in its configured log directory.
- Correlations that contain NaN or inf (e.g. windows where a trace is all
  zeros after gap filling) are no longer written or stacked.

### Removed
- `CorrelationBulk.find_clock_shift` (deprecated since 0.7; use
  `measure_shift`).
- The deprecated `co.preprocess_subdiv` option (it was already forced to
  `False`). Streams are always preprocessed before they are cut
  into correlation windows. Parameter files that still contain the option
  keep working, but issue a `DeprecationWarning`.

## [0.7.2] - 2026-09-08
### Changed
- Various performance improvements (@jojomale).
- Compatibility with new ObsPy, NumPy and SciPy versions.

## [0.6.192] - 2025-08-05
### Added
- The SDS path for local data can be any format string, set in `params.yaml`.
- New and more comprehensive logging.
- 1D spectrogram plotting.
- Reference traces can be defined by time windows.
- Spectra can be normalised by their maximum.

### Fixed
- `monitor` failed when no preprocessing was run during correlation.
- Log file names containing a colon on Windows.
- Internal mseed errors are caught.
- A missing taper before a Fourier transform, which could add noise.
- Channel codes of length n+1; `params.yaml` accepts channel codes in the
  component field.
- `TypeError` when `get_valid_traces` returns `None`.

## [0.6.5] - 2024-11-15
### Changed
- **Breaking:** location codes are now taken into account. Databases written
  by older versions cannot be read or written by 0.6.5 and later.

## [0.5.23] - 2024-03-05
### Added
- Component option in `params.yaml`.
- Posterior covariance for the LLQ spatial inversion.
- Alignment of new dv/v estimates to an existing dv/v grid.

### Fixed
- Inaccurate conversion from geographic to local coordinates far from the
  meridian and the equator.

## [0.5.3] - 2023-08-25
Release accompanying the paper preprint.

### Added
- Spatial inversion of velocity changes onto a map.
- Spectrograms computed directly from raw data.
- Waveform coherence.

### Changed
- Performance improvements for single- and multi-core computations.

## [0.1.30] - 2023-02-10
First official release: data download from FDSN or local SDS archives,
cross-, self- and autocorrelations, HDF5 correlation databases, dv/v
estimation, plotting tools, and pre- and postprocessing functions.

[Unreleased]: https://github.com/PeterMakus/SeisMIC/compare/v1.0.1...dev
[1.0.1]: https://github.com/PeterMakus/SeisMIC/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/PeterMakus/SeisMIC/compare/v0.7.2-beta...v1.0.0
[0.7.2]: https://github.com/PeterMakus/SeisMIC/compare/v0.6.192-beta...v0.7.2-beta
[0.6.192]: https://github.com/PeterMakus/SeisMIC/compare/v0.6.5-beta...v0.6.192-beta
[0.6.5]: https://github.com/PeterMakus/SeisMIC/compare/v0.5.23-beta...v0.6.5-beta
[0.5.23]: https://github.com/PeterMakus/SeisMIC/compare/v0.5.3-beta...v0.5.23-beta
[0.5.3]: https://github.com/PeterMakus/SeisMIC/compare/v0.1.30-beta...v0.5.3-beta
[0.1.30]: https://github.com/PeterMakus/SeisMIC/releases/tag/v0.1.30-beta
