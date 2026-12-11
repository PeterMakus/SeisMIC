'''
Benchmark of the spectrogram computation: the legacy FFT path (numpy fancy
indexing and :func:`numpy.fft.rfft` on float64, one FFT per channel pair)
vs. the new path (:func:`numpy.lib.stride_tricks.sliding_window_view`,
:func:`scipy.fft.rfft` with parallel workers on float32 -> complex64, and
-- for same-station cross-spectra -- one FFT per channel from which all
pairs are formed).

Wall time and peak memory (ru_maxrss) are measured for synthetic data
(white noise; ``n_days`` days at 20 Hz, i.e., 1'728'000 samples per day
and channel, processed in daily chunks as the :class:`~seismic.
spectroscopy.spectroscope.Spectroscope` does).

Run all four configurations (old/new x 1/3 channels; each in a separate
process so that the peak memory is independent)::

    python bench_spectra.py

Or a single configuration::

    python bench_spectra.py --impl new --channels 3 --days 30

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Tuesday, 9th December 2026
'''
import argparse
from ast import literal_eval
from itertools import combinations
import resource
import subprocess
import sys
import time

import numpy as np

from seismic.spectroscopy.spectra import (
    _amplitude_spectrogram_ref, _cross_spectrogram_ref, _window_spectra,
    amplitude_spectrogram, cross_spectrogram_from_spectra)

FS = 20.
WIN_LEN = 2048
OVERLAP = 0.5
SEED = 42
SAMPLES_PER_DAY = int(86400 * FS)


def peak_rss_gb() -> float:
    """Peak RSS of this process in GB (macOS reports bytes, Linux KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == 'darwin':
        return ru / 1024 ** 3
    return ru * 1024 / 1024 ** 3


def run(impl: str, n_channels: int, n_days: int) -> dict:
    """
    Processes ``n_days`` daily chunks of white noise and returns wall time
    (excluding data generation) and peak RSS.
    """
    rng = np.random.default_rng(SEED)
    t = 0.
    for _ in range(n_days):
        traces = [rng.standard_normal(SAMPLES_PER_DAY)
                  for _ in range(n_channels)]
        t0 = time.perf_counter()
        if n_channels == 1:
            if impl == 'old':
                _amplitude_spectrogram_ref(traces[0], FS, WIN_LEN, OVERLAP)
            else:
                amplitude_spectrogram(
                    traces[0], FS, WIN_LEN, OVERLAP, dtype=np.float32)
        else:
            if impl == 'old':
                # the legacy path recomputes the FFT of every channel for
                # every pair (6 FFTs for 3 channels)
                for i, j in combinations(range(n_channels), 2):
                    _cross_spectrogram_ref(
                        traces[i], traces[j], FS, WIN_LEN, OVERLAP)
            else:
                # the new path computes each channel's spectra once (3
                # FFTs for 3 channels) and forms the pairs from them
                U = [
                    _window_spectra(
                        tr, FS, WIN_LEN, OVERLAP, dtype=np.float32)[0]
                    for tr in traces]
                for U1, U2 in combinations(U, 2):
                    cross_spectrogram_from_spectra(U1, U2)
        t += time.perf_counter() - t0
        del traces
    return {'impl': impl, 'channels': n_channels, 'days': n_days,
            'wall_time_s': round(t, 2), 'peak_rss_gb': round(peak_rss_gb(), 3)}


def main():
    parser = argparse.ArgumentParser(
        description='Benchmark of the spectrogram FFT path.')
    parser.add_argument('--impl', choices=['old', 'new'], default=None,
                        help='run a single configuration in this process')
    parser.add_argument('--channels', type=int, default=1,
                        help='number of channels (1: amplitude spectrogram,'
                        ' >1: same-station cross-spectrograms)')
    parser.add_argument('--days', type=int, default=30)
    args = parser.parse_args()
    if args.impl:
        print(run(args.impl, args.channels, args.days))
        return
    # run all configurations in separate processes for independent peak
    # memory measurements
    results = []
    for n_cha in (1, 3):
        for impl in ('old', 'new'):
            out = subprocess.run(
                [sys.executable, __file__, '--impl', impl,
                 '--channels', str(n_cha), '--days', str(args.days)],
                capture_output=True, text=True)
            if out.returncode:
                sys.stderr.write(out.stderr)
                raise SystemExit(f'Benchmark failed for {impl}, {n_cha} ch.')
            results.append(literal_eval(out.stdout.strip().splitlines()[-1]))
    print(f"| config | wall time [{args.days} d, s] | peak RSS [GB] |")
    print("|---|---|---|")
    for r in results:
        print(f"| {r['impl']}, {r['channels']} ch | "
              f"{r['wall_time_s']} | {r['peak_rss_gb']} |")


if __name__ == '__main__':
    main()
