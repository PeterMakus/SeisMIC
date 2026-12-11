'''
:copyright:
   The SeisMIC development team (makus@gfz-potsdam.de).
:license:
   EUROPEAN UNION PUBLIC LICENCE Version 1.2
   (https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12)
:author:
   Peter Makus (makus@gfz-potsdam.de)

Created: Friday, 7th July 2023 02:50:27 pm
Last Modified: Thursday, 31st August 2023 04:49:13 pm
'''

import unittest
from unittest import mock
import warnings

import numpy as np
from obspy import read
from obspy.core.inventory.inventory import read_inventory
from obspy.core.inventory.response import Response
from scipy.signal import welch

import seismic.utils.raw_analysis as ra


def side_effect_func(value1, value2, value3, value4=None):
    return value1


class TestSpctSeriesWelch(unittest.TestCase):
    """
    Tests for spct_series_welch.
    """

    def setUp(self):
        """
        Set up test data.
        """
        self.st = read()
        for tr in self.st:
            tr.stats.sampling_rate = 1
            tr.data = np.random.rand(100)

    @mock.patch('seismic.utils.raw_analysis.preprocess')
    def test_spct_series_welch(self, mock_preprocess):
        """
        Test spct_series_welch.
        """
        mock_preprocess.side_effect = side_effect_func
        f, t, S = ra.spct_series_welch([self.st], 10, 50)
        self.assertEqual(f.shape, (512,))
        self.assertEqual(t.shape, (9,))
        self.assertEqual(S.shape, (512, 9))
        mock_preprocess.assert_has_calls(
            [mock.call(mock.ANY, 50, True, mock.ANY)
             for tr in self.st.split()])

    @mock.patch('seismic.utils.raw_analysis.preprocess')
    def test_indexerror_on_preprocess(self, mock_preprocess):
        """
        Test spct_series_welch with IndexError on preprocess.
        """
        mock_preprocess.side_effect = IndexError()
        with warnings.catch_warnings(record=True) as w:
            with self.assertRaises(ValueError):
                ra.spct_series_welch([self.st], 10, 50)
            self.assertEqual(len(w), 1)
            self.assertEqual(w[0].category, UserWarning)
            self.assertEqual(
                str(w[0].message), 'No data in stream for this time step.')

    @mock.patch('seismic.utils.raw_analysis._welch_vectorized')
    @mock.patch('seismic.utils.raw_analysis.preprocess')
    def test_error_on_welch(self, mock_preprocess, mock_welch):
        """
        Test spct_series_welch with error on welch.
        """
        mock_preprocess.side_effect = side_effect_func
        mock_welch.side_effect = Exception('bla')
        with warnings.catch_warnings(record=True) as w:
            with self.assertRaises(ValueError):
                ra.spct_series_welch([self.st], 10, 50)
            self.assertEqual(len(w), 9)
            self.assertEqual(w[0].category, UserWarning)

    @mock.patch('seismic.utils.raw_analysis.preprocess')
    def test_error_on_preprocess(self, mock_preprocess):
        """
        Test spct_series_welch with error on preprocess.
        """
        mock_preprocess.side_effect = Exception('bla')
        with warnings.catch_warnings(record=True) as w:
            with self.assertRaises(ValueError):
                ra.spct_series_welch([self.st], 10, 50)
            self.assertEqual(len(w), 1)
            self.assertEqual(w[0].category, UserWarning)
            self.assertEqual(
                str(w[0].message),
                'Error while preprocessing stream. Skipping... Message: bla')


class TestWelchVectorized(unittest.TestCase):
    """
    The vectorized welch must replicate scipy.signal.welch with default
    parameters. Note that recent scipy versions evaluate the segment
    FFTs segment by segment in a different code path, so results agree
    to within a few ULPs rather than bitwise.
    """
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_matches_scipy(self):
        for n in (256, 257, 180000, 512, 100, 4097):
            x = self.rng.standard_normal(n)
            f_ref, S_ref = welch(x, fs=50.)
            f, S = ra._welch_vectorized(x, fs=50.)
            np.testing.assert_array_equal(f, f_ref)
            np.testing.assert_allclose(S, S_ref, rtol=1e-12, atol=1e-14)

    def test_short_input_clamped(self):
        """scipy clamps nperseg to the input length and warns."""
        x = self.rng.standard_normal(100)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            f_ref, S_ref = welch(x, fs=50.)
        f, S = ra._welch_vectorized(x, fs=50.)
        np.testing.assert_array_equal(f, f_ref)
        np.testing.assert_allclose(S, S_ref, rtol=1e-12, atol=1e-14)

    def test_masked_input(self):
        x = np.ma.masked_array(
            self.rng.standard_normal(1000),
            mask=np.zeros(1000, dtype=bool))
        x[::17] = np.ma.masked
        f_ref, S_ref = welch(x, fs=50.)
        f, S = ra._welch_vectorized(x, fs=50.)
        np.testing.assert_array_equal(f, f_ref)
        np.testing.assert_allclose(S, S_ref, rtol=1e-12, atol=1e-14)

    def test_output_shape_and_frequency(self):
        x = self.rng.standard_normal(5000)
        f, S = ra._welch_vectorized(x, fs=50.)
        self.assertEqual(f.shape, (129,))
        self.assertEqual(S.shape, (129,))
        self.assertEqual(f[-1], 25.)


class TestSpctSeriesWelchResponse(unittest.TestCase):
    """
    End-to-end test of spct_series_welch with real preprocessing: the
    inverted response spectrum must be evaluated once per (channel,
    FFT length) and reused for every further day with the same geometry.
    """
    def setUp(self):
        self.inv = read_inventory()
        self.streams = []
        for i, npts in enumerate((3000, 3000, 2000)):
            st = read()
            for tr in st:
                tr.stats.network = 'GR'
                tr.stats.station = 'FUR'
                tr.stats.channel = 'HH' + tr.stats.channel[-1]
                tr.data = tr.data[:npts].copy()
                tr.attach_response(self.inv)
            self.streams.append(st)
        # the traces of stream 2 must be raw again when the test runs
        self.raw2 = self.streams[1].copy()

    def _count_evalresp(self):
        calls = []
        orig = Response.get_evalresp_response

        def counting(self_r, *a, **k):
            calls.append(a)
            return orig(self_r, *a, **k)

        return calls, counting

    def test_evalresp_once_per_channel_and_nfft(self):
        calls, counting = self._count_evalresp()
        # One call spanning all time steps (the real usage pattern): the
        # cache must serve every day with equal geometry from one
        # evalresp evaluation per channel, while the differently sized
        # day gets its own entries.
        with mock.patch.object(Response, 'get_evalresp_response', counting):
            f, t, S = ra.spct_series_welch(
                iter(self.streams), 10, 25, remove_response=True)
        # 3 channels, two distinct trace lengths
        self.assertEqual(len(calls), 6)
        nffts = {c[1] for c in calls}
        self.assertEqual(len(nffts), 2)
        # one channel (the merged stream's first trace) per stream;
        # 29.99 s and 19.99 s traces yield 2 and 1 full 10 s windows
        # (the truncated tail window is dropped by slide)
        self.assertEqual(S.shape, (512, 5))
        self.assertEqual(len(t), 5)

    def test_deterministic(self):
        """Repeated runs on identical input must be bitwise identical."""
        _, _, S1 = ra.spct_series_welch(
            iter([self.raw2.copy()]), 10, 25, remove_response=True)
        _, _, S2 = ra.spct_series_welch(
            iter([self.raw2.copy()]), 10, 25, remove_response=True)
        np.testing.assert_array_equal(S1, S2)


class TestPreprocess(unittest.TestCase):
    """
    Tests for preprocess.
    """

    def setUp(self):
        """
        Set up test data.
        """
        self.tr = mock.MagicMock()

    @mock.patch('seismic.utils.raw_analysis.resample_or_decimate')
    @mock.patch('seismic.utils.raw_analysis._remove_response_mem_safe')
    def test_preprocess(self, mock_rrms, mock_resample_or_decimate):
        """
        Test preprocess.
        """
        tr = ra.preprocess(self.tr, 25, True)
        tr.detrend.assert_called_once_with(type='linear')
        mock_resample_or_decimate.assert_called_once_with(self.tr, 50)
        tr.filter.assert_called_once_with('highpass', freq=0.01)
        mock_rrms.assert_called_once_with(self.tr, None)

    @mock.patch('seismic.utils.raw_analysis.resample_or_decimate')
    @mock.patch('seismic.utils.raw_analysis._remove_response_mem_safe')
    def test_preprocess_norr(self, mock_rrms, mock_resample_or_decimate):
        """
        Test preprocess.
        """
        tr = ra.preprocess(self.tr, 25, False)
        tr.detrend.assert_called_once_with(type='linear')
        mock_resample_or_decimate.assert_called_once_with(self.tr, 50)
        tr.filter.assert_called_once_with('highpass', freq=0.01)
        mock_rrms.assert_not_called()
        tr.remove_response.assert_not_called()


class TestResponseSpectrumCache(unittest.TestCase):
    def setUp(self):
        self.resp = mock.MagicMock()

    def test_unlimited(self):
        c = ra.ResponseSpectrumCache()
        for i in range(5):
            c.put(i, self.resp, np.zeros((10,), dtype=complex))
        self.assertEqual(len(c), 5)
        self.assertIsNotNone(c.get(0))

    def test_lru_eviction(self):
        c = ra.ResponseSpectrumCache(max_bytes=400)
        # one complex128 entry of length 10 = 160 bytes
        for i in range(3):
            c.put(i, self.resp, np.zeros((10,), dtype=complex))
        # budget 400 bytes -> only the two most recent survive
        self.assertEqual(len(c), 2)
        self.assertIsNone(c.get(0))
        self.assertIsNotNone(c.get(1))
        self.assertIsNotNone(c.get(2))
        # touching entry 1 makes 2 the least recently used
        c.get(1)
        c.put(3, self.resp, np.zeros((10,), dtype=complex))
        self.assertIsNone(c.get(2))
        self.assertIsNotNone(c.get(1))

    def test_replace_key(self):
        c = ra.ResponseSpectrumCache()
        c.put('a', self.resp, np.zeros((10,), dtype=complex))
        fr2 = np.zeros((20,), dtype=complex)
        c.put('a', self.resp, fr2)
        self.assertEqual(len(c), 1)
        self.assertIs(c.get('a')[1], fr2)


class TestRemoveResponseMemSafe(unittest.TestCase):
    """
    The memory-lean response removal must replicate obspy's
    Trace.remove_response (default parameters, evalresp path) bitwise and
    reuse the inverted response spectrum across traces.
    """
    def setUp(self):
        inv = read_inventory()
        self.traces = []
        for i in range(2):
            tr = read()[0].copy()
            tr.data = tr.data[:5000].copy()
            tr.attach_response(inv)
            self.traces.append(tr)
        self.inv = inv

    def test_matches_obspy(self):
        ref = self.traces[0].copy()
        ref.remove_response()
        tr = self.traces[1].copy()
        ra._remove_response_mem_safe(tr)
        np.testing.assert_array_equal(tr.data, ref.data)
        self.assertEqual(tr.stats.npts, ref.stats.npts)

    def test_response_cached(self):
        cache = {}
        ra._remove_response_mem_safe(self.traces[0], cache)
        self.assertEqual(len(cache), 1)
        with mock.patch.object(
                type(self.traces[1].stats['response']),
                'get_evalresp_response',
                side_effect=AssertionError('must be cached')) as p:
            ra._remove_response_mem_safe(self.traces[1], cache)
        self.assertEqual(len(cache), 1)

    def test_no_response_falls_back(self):
        tr = read()[0].copy()
        tr.data = tr.data[:100].copy()
        del tr.stats['response']
        # obspy raises when no response information is available
        with self.assertRaises(Exception):
            ra._remove_response_mem_safe(tr)

    def test_matches_obspy_taper_false_inventory(self):
        """
        The correlate-style call (taper=False, inventory lookup) must
        match obspy bitwise and append processing information.
        """
        ref = self.traces[0].copy()
        ref.remove_response(taper=False, inventory=self.inv)
        tr = self.traces[1].copy()
        ra._remove_response_mem_safe(
            tr, inventory=self.inv, taper=False)
        np.testing.assert_array_equal(tr.data, ref.data)
        self.assertTrue(
            any('remove_response' in p for p in tr.stats.processing))

    def test_cache_reuse_with_inventory(self):
        cache = ra.ResponseSpectrumCache()
        calls = []
        orig = type(self.traces[0].stats['response']).get_evalresp_response

        def counting(self_r, *a, **k):
            calls.append(a)
            return orig(self_r, *a, **k)

        with mock.patch.object(
                type(self.traces[0].stats['response']),
                'get_evalresp_response', counting):
            for tr in self.traces:
                ra._remove_response_mem_safe(
                    tr, cache, inventory=self.inv, taper=False)
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
