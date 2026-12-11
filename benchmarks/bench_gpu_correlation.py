'''
:copyright:
   The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_

Benchmark for the GPU correlation path (:func:`seismic.correlate.correlate.\
_xcorr_from_spectra`). Times the host path (batched, threaded) against the
CuPy path on synthetic spectra and reports the speedup and the maximum
deviation between both results (float32 round-off of cuFFT vs pocketfft,
not bitwise).

Run on a CUDA machine with CuPy installed::

    PYTHONPATH=src conda run -n seismic python bench_gpu_correlation.py
'''
import time
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/benchmarks', 1)[0] + '/src')

from seismic.correlate.correlate import _xcorr_from_spectra  # noqa: E402

try:
    import cupy as cp
    _NGPU = cp.cuda.runtime.getDeviceCount()
except ImportError:
    cp = None
    _NGPU = 0


def bench(nfft_pow: int, ncombs: int, ntr: int = 500):
    fftsize = nfft_pow // 2 + 1
    irfftsize = (fftsize - 1) * 2
    fs, sampleToSave = 25.0, 500
    rng = np.random.default_rng(1)
    B = (rng.standard_normal((ntr, fftsize))
         + 1j * rng.standard_normal((ntr, fftsize))).astype(np.complex64)
    freqs = np.fft.rfftfreq(nfft_pow, 1.0 / fs)
    pw = (B * B.conj()).sum(axis=1)
    combs = np.column_stack(
        (rng.integers(0, ntr, ncombs), rng.integers(0, ntr, ncombs)))
    offsets = list(rng.uniform(-1, 1, ncombs) * (rng.random(ncombs) < 0.1))
    corr_args = {"center_correlation": False,
                 "normalize_correlation": True}

    t0 = time.perf_counter()
    C_cpu, sl_cpu = _xcorr_from_spectra(
        B, combs, offsets, freqs, pw, irfftsize, sampleToSave, corr_args, fs)
    t_cpu = time.perf_counter() - t0
    print(f'  host : {t_cpu:7.2f} s')

    if _NGPU:
        # warm up the device (context init, kernels)
        _xcorr_from_spectra(
            B[:64], combs[:64], offsets[:64], freqs, pw, irfftsize,
            sampleToSave, corr_args, fs, gpu=True)
        t0 = time.perf_counter()
        C_gpu, sl_gpu = _xcorr_from_spectra(
            B, combs, offsets, freqs, pw, irfftsize, sampleToSave,
            corr_args, fs, gpu=True)
        t_gpu = time.perf_counter() - t0
        print(f'  gpu  : {t_gpu:7.2f} s  (speedup {t_cpu / t_gpu:.1f}x)')
        rel = np.max(np.abs(C_cpu - C_gpu)) / np.max(np.abs(C_cpu))
        print(f'  max rel deviation host vs gpu: {rel:.2e} '
              '(float32 round-off, not bitwise)')
        np.testing.assert_array_equal(sl_cpu, sl_gpu)
    else:
        print('  gpu  : skipped (no CUDA device with CuPy)')


if __name__ == '__main__':
    print(f'CPUs: {__import__("os").cpu_count()}, CUDA devices: {_NGPU}')
    for nfft_pow, label in ((32768, '~10 min windows'), (131072, '~1 h windows')):
        print(f'{label}: 5000 combinations from 500 traces')
        bench(nfft_pow, 5000)
