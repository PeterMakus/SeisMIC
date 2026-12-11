'''
:copyright:
   The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_

A/B harness for the monitor performance changes (branch performance_improve).

Runs the core of ``Monitor.compute_velocity_change`` (create_corr_bulk ->
normalize -> resample -> filter -> trim -> extract_multi_trace -> stretch ->
correct_stretch -> stretch) on a deterministic synthetic CorrStream and saves
every intermediate result to an ``.npz`` file.

Usage::

    # Produce a reference with the old implementation (snapshot in REFDIR)
    PYTHONPATH=$REFDIR/src conda run -n seismic python bench_monitor_ab.py save ref.npz

    # Same with the working tree
    PYTHONPATH=$SRC/src conda run -n seismic python bench_monitor_ab.py save new.npz

    # Bitwise comparison
    python bench_monitor_ab.py compare ref.npz new.npz

    # Timing/peak-RSS benchmark (bigger matrix, no file output)
    PYTHONPATH=$REFDIR/src conda run -n seismic python bench_monitor_ab.py bench ref
'''
import sys
import time
import resource
from copy import deepcopy

import numpy as np
from obspy import UTCDateTime
from obspy.core.trace import Stats

from seismic.correlate import stream as cst_mod

FS = 25.0          # sampling rate in Hz
SPAN_S = 40.0      # +/- lag window in seconds


def build_corrstream(n_traces: int, seed: int = 42) -> cst_mod.CorrStream:
    """
    Deterministic synthetic daily autocorrelations (float32) with gaps.

    Each row is a shared background signal plus independent noise, so that
    the stretching estimate measures something meaningful. Every 37th trace
    is set fully to NaN (data gap).
    """
    rng = np.random.default_rng(seed)
    npts = int(2 * SPAN_S * FS) + 1
    background = rng.standard_normal(npts)
    data = background[None, :] + 0.05 * rng.standard_normal((n_traces, npts))
    data[::37, :] = np.nan
    data = data.astype(np.float32)

    t0 = UTCDateTime(2020, 1, 1)
    delta = npts / FS - 1.0 / FS  # span between first and last sample
    cst = cst_mod.CorrStream()
    for ii in range(n_traces):
        stats = Stats()
        stats.network = 'XX'
        stats.station = 'STA'
        stats.location = '00'
        stats.channel = 'BHZ'
        stats.sampling_rate = FS
        stats.start_lag = -SPAN_S
        stats.end_lag = SPAN_S
        stats.corr_start = t0 + ii * 24 * 3600
        stats.corr_end = stats.corr_start + delta
        for key in ('stla', 'stlo', 'stel', 'evla', 'evlo', 'evel',
                    'dist', 'baz', 'az'):
            stats[key] = 0.0
        cst.append(cst_mod.CorrTrace(data[ii].copy(), _header=stats))
    return cst


def monitor_pipeline(n_traces: int, multi_win_inc: int, seed: int = 42):
    """
    Mirror of Monitor.compute_velocity_change (monitor.py:144) without I/O.
    Returns all intermediates for the bitwise comparison.
    """
    out = {}
    cst = build_corrstream(n_traces, seed)
    cb = cst.create_corr_bulk(
        network='XX', station='STA', channel='BHZ', location='00',
        inplace=True)
    out['bulk_dtype'] = str(cb.data.dtype)
    out['bulk'] = cb.data.copy()

    # monitor.py:226-230
    cb.normalize(normtype='absmax')
    out['normalized'] = cb.data.copy()
    # stack into 10-day bins like monitor resampling does
    starttimes = [UTCDateTime(2020, 1, 1) + ii * 10 * 24 * 3600
                  for ii in range(n_traces // 10)]
    endtimes = [st + 10 * 24 * 3600 for st in starttimes]
    cb.resample(starttimes, endtimes)
    out['resampled'] = cb.data.copy()
    cb.filter((0.5, 2.0))
    out['filtered'] = cb.data.copy()

    # monitor.py:241-254
    stats_copy = deepcopy(cb.stats)
    trim0 = -30.0
    trim1 = 30.0
    cbt = cb.copy().trim(trim0, trim1)
    out['cbt'] = cbt.data.copy()

    # monitor.py:259-262: reference from the *untrimmed* bulk
    tr = cb.extract_multi_trace(multi_win_inc, method='similarity_percentile')
    out['reftr'] = np.asarray(tr, dtype=np.float64)

    # monitor.py:265-276
    tw_start = 5.0
    tw = [np.arange(tw_start * cbt.stats['sampling_rate'],
                    trim1 * cbt.stats['sampling_rate'], 1)]
    dv = cbt.stretch(
        ref_trc=tr, return_sim_mat=False,
        stretch_steps=100, stretch_range=0.01, tw=tw, sides='both',
        ref_tr_trim=(trim0, trim1), ref_tr_stats=stats_copy, processing={})
    out['dv1_corr'] = dv.corr
    out['dv1_value'] = dv.value

    # monitor.py:277-293
    ccb = cb.correct_stretch(dv)
    if multi_win_inc == 0:
        tr2 = ccb.extract_multi_trace(0, method='similarity_percentile')
    else:
        tr2 = ccb.extract_multi_trace(
            multi_win_inc, method='similarity_percentile')
    out['reftr2'] = np.asarray(tr2, dtype=np.float64)
    ccb.trim(trim0, trim1)
    out['ccb'] = ccb.data.copy()
    dv2 = cbt.stretch(
        ref_trc=tr2, return_sim_mat=True,
        stretch_steps=100, stretch_range=0.01, tw=tw, sides='both',
        ref_tr_trim=(trim0, trim1), ref_tr_stats=stats_copy, processing={})
    out['dv2_corr'] = dv2.corr
    out['dv2_value'] = dv2.value
    out['dv2_simmat'] = dv2.sim_mat
    return out


def run_bench(n_traces: int = 800):
    if len(sys.argv) > 3:
        n_traces = int(sys.argv[3])
    t0 = time.perf_counter()
    out = monitor_pipeline(n_traces, multi_win_inc=30)
    dt = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    label = sys.argv[2] if len(sys.argv) > 2 else 'run'
    print(f'{{"bench": "monitor_pipeline", "impl": "{label}", '
          f'"n_traces": {n_traces}, "wall_s": {dt:.3f}, '
          f'"peak_rss_bytes": {peak}}}')


def save(outfname: str, n_traces: int = 400):
    out = monitor_pipeline(n_traces, multi_win_inc=30)
    arrs = {k: v for k, v in out.items()
            if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in out.items() if not isinstance(v, np.ndarray)}
    np.savez_compressed(outfname, **arrs, **{
        f'__meta_{k}': np.array(v) for k, v in meta.items()})
    print(f'saved {outfname}; meta: {meta}')


def compare(reff: str, newf: str):
    ref = np.load(reff)
    new = np.load(newf)
    ok = True
    for k in sorted(ref.files):
        if k.startswith('__meta_'):
            continue
        if k not in new.files:
            print(f'MISSING in new: {k}')
            ok = False
            continue
        a, b = ref[k], new[k]
        if a.dtype != b.dtype:
            # The bulk intentionally stays in single precision now (its
            # values must still match exactly, checked below)
            if k == 'bulk' and a.dtype == np.float64 \
                    and b.dtype == np.float32:
                print(f'NOTE {k}: dtype changed {a.dtype} -> {b.dtype} '
                      '(expected)')
            else:
                print(f'DTYPE MISMATCH {k}: {a.dtype} vs {b.dtype}')
                ok = False
        if a.shape != b.shape:
            print(f'SHAPE MISMATCH {k}: {a.shape} vs {b.shape}')
            ok = False
            continue
        if not np.array_equal(a, b, equal_nan=True):
            n_diff = int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))
            print(f'VALUE MISMATCH {k}: {n_diff} differing elements, '
                  f'max abs diff {np.nanmax(np.abs(a - b)):.3e}')
            ok = False
    for k in sorted(new.files):
        if k.startswith('__meta_') and k not in ref.files:
            print(f'NEW meta in new: {k} = {new[k]}')
    print('BITWISE IDENTICAL' if ok else 'DIFFERENCES FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'save':
        save(sys.argv[2])
    elif mode == 'compare':
        compare(sys.argv[2], sys.argv[3])
    elif mode == 'bench':
        run_bench()
    else:
        raise SystemExit(f'unknown mode {mode}')
