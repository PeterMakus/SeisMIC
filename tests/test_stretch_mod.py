'''
:copyright:

:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
   Peter Makus (makus@gfz-potsdam.de)

Created: Thursday, 24th June 2021 02:23:40 pm
Last Modified: Monday, 16th January 2023 11:14:10 am
'''

import unittest
from copy import deepcopy

import numpy as np

from seismic.monitor import stretch_mod as sm
from seismic.correlate.stats import CorrStats
from seismic.monitor.post_corr_process import apply_stretch


class TestTimeWindowsCreation(unittest.TestCase):
    def test_wrong_leng(self):
        with self.assertRaises(ValueError):
            sm.time_windows_creation([0, 1, 2], [0, 2])

    def test_negative_step(self):
        win_len = np.random.randint(-100, 0)
        with self.assertRaises(ValueError):
            sm.time_windows_creation([0], win_len)

    def test_one_window(self):
        st = np.random.randint(-10, 10)
        win_len = np.random.randint(2, 100)
        out = sm.time_windows_creation([st], win_len)
        self.assertEqual(win_len, len(out[0]))
        self.assertEqual(out[0][0], st)


# pretty complex to test
# This is a little more like an integral test
class TestTimeStretchEstimate(unittest.TestCase):
    def setUp(self):
        self.n = 1000
        self.ref = np.cos(np.linspace(0, 40*np.pi, self.n, endpoint=True))
        self.stats = CorrStats()
        self.stats.start_lag = -50
        self.stats.npts = 101
        self.stats.delta = 1

    def test_result(self):
        stretch = np.arange(1, 11, 1)/100  # in per cent
        # number of points for new
        nn = ((1+stretch)*self.n)
        corr = np.empty((len(nn), self.n))
        for ii, n in enumerate(nn):
            x = np.linspace(0, 40*np.pi, int(n), endpoint=True)
            jj = int(round(abs(len(x)-self.n)/2))
            corr[ii, :] = np.cos(x)[jj:-jj][:self.n]
        dv = sm.time_stretch_estimate(corr, self.ref, stretch_steps=101)
        self.assertTrue(np.allclose(dv['value'], stretch, atol=0.004))

    def test_no_stretch(self):
        corr = np.tile(self.ref, (4, 1))
        dv = sm.time_stretch_estimate(corr, self.ref, stretch_steps=101)
        self.assertTrue(np.all(dv['value'] == [0, 0, 0, 0]))

    def test_stretch_and_correct_tw(self):
        stretches = [.05, -.05]
        tw = [np.arange(31)]
        ref = np.hstack((
            np.zeros(15), np.ones(71), np.zeros(15)))
        data = np.vstack((ref, ref))
        data_stretch = apply_stretch(deepcopy(data), self.stats, stretches)[0]
        dv = sm.time_stretch_estimate(
            data_stretch, ref,
            stretch_steps=1001, tw=tw)
        np.testing.assert_array_almost_equal(dv['value'], np.array(stretches))

    def test_stretch_and_correct_single(self):
        stretches = [.05, -.05]
        ref = np.hstack((
            np.zeros(15), np.ones(71), np.zeros(15)))
        data = np.vstack((ref, ref))
        stats = deepcopy(self.stats)
        stats.start_lag = 0
        data_stretch = apply_stretch(deepcopy(data), stats, stretches)[0]
        dv = sm.time_stretch_estimate(
            data_stretch, ref,
            stretch_steps=1001, sides='single')
        np.testing.assert_array_almost_equal(dv['value'], np.array(stretches))

    def test_stretch_and_correct_sin(self):
        stretches = [.05, -.05]
        ref = np.hstack((
            np.zeros(15), np.sin(np.arange(71)), np.zeros(15)))
        data = np.vstack((ref, ref))
        data_stretch = apply_stretch(deepcopy(data), self.stats, stretches)[0]
        dv = sm.time_stretch_estimate(
            data_stretch, ref,
            stretch_steps=1001)
        np.testing.assert_array_almost_equal(dv['value'], np.array(stretches))

    def test_ref_tr_stats_not_mutated(self):
        """
        corr_mat_trim mutates the stats it receives; time_stretch_estimate
        must protect the caller's stats object (it is reused for every
        reference trace in multi-reference measurements).
        """
        corr = np.tile(np.linspace(-1, 1, 61), (4, 1))
        ref_stats = CorrStats({
            'start_lag': -50, 'npts': 101, 'sampling_rate': 1})
        out1 = sm.time_stretch_estimate(
            corr, self.ref, stretch_steps=101, ref_tr_trim=(-30, 30),
            ref_tr_stats=ref_stats)
        out2 = sm.time_stretch_estimate(
            corr, self.ref, stretch_steps=101, ref_tr_trim=(-30, 30),
            ref_tr_stats=ref_stats)
        self.assertEqual(ref_stats['start_lag'], -50)
        self.assertEqual(ref_stats['npts'], 101)
        np.testing.assert_array_equal(out1['value'], out2['value'])
        np.testing.assert_array_equal(out1['corr'], out2['corr'])


class TestTimeShiftApply(unittest.TestCase):
    def test_result(self):
        shift = (np.random.random()*10) - 5
        shifta = np.array([shift])
        # number of points for new
        corr = np.arange(100, dtype=np.float64)
        corr_shift = sm.time_shift_apply(corr, shifta, single_sided=True)
        shift = int(np.ceil(np.abs(shift))*np.sign(shift))
        # Zeros on edges
        if shift > 0:
            np.testing.assert_array_equal(corr_shift[0][:shift], 0)
            np.testing.assert_equal(
                np.floor(corr_shift[0][shift:]), corr[:-shift])
        else:
            np.testing.assert_array_equal(corr_shift[0][shift:], 0)
            np.testing.assert_equal(
                np.floor(corr_shift[0][:shift]), corr[-shift-1:-1])

    def test_result_two_sided(self):
        shift = (np.random.random()*10) - 5
        shifta = np.array([shift])
        # number of points for new
        corr = np.arange(-50, 51, dtype=np.float64)
        corr_shift = sm.time_shift_apply(corr, shifta, single_sided=False)
        shift = int(np.ceil(np.abs(shift))*np.sign(shift))

        # Zeros on edges
        if shift > 0:
            np.testing.assert_equal(corr_shift[0][:shift], 0)
            np.testing.assert_equal(
                np.floor(corr_shift[0][shift:]), corr[:-shift])
        else:
            np.testing.assert_equal(corr_shift[0][shift:], 0)
            np.testing.assert_equal(
                np.floor(corr_shift[0][:shift]), corr[-shift-1:-1])

    def test_result_inconstant(self):
        shift = np.atleast_2d(np.concatenate((np.zeros(50), -np.ones(50))))
        # number of points for new
        corr = np.arange(100, dtype=np.float64)
        corr_shift = sm.time_shift_apply(corr, shift, single_sided=True)
        # Zeros on edges
        np.testing.assert_equal(corr_shift[0][:50], corr[:50])
        np.testing.assert_equal(corr_shift[0][50:-1], corr[51:])
        np.testing.assert_equal(corr_shift[0][-1], 0)


class TestTimeShiftEstimate(unittest.TestCase):
    def setUp(self):
        self.n = 1000
        self.ref = np.cos(np.linspace(0, 40*np.pi, self.n, endpoint=True))

    def test_result(self):
        shift = np.arange(0, 10, 1)
        # number of points for new
        corr = np.empty((len(shift), self.n))
        for ii in range(corr.shape[0]):
            corr[ii] = np.roll(self.ref, ii)
        dv = sm.time_shift_estimate(corr, self.ref, shift_steps=21)
        np.testing.assert_array_equal(dv['value'], shift)

    def test_no_stretch(self):
        corr = np.tile(self.ref, (4, 1))
        dv = sm.time_shift_estimate(corr, self.ref, shift_steps=101)
        np.testing.assert_array_equal(dv['value'], [0, 0, 0, 0])

    def test_neg_shift(self):
        shift = -np.arange(0, 10, 1)
        # number of points for new
        corr = np.empty((len(shift), self.n))
        for ii in range(corr.shape[0]):
            corr[ii] = np.roll(self.ref, -ii)
        dv = sm.time_shift_estimate(corr, self.ref, shift_steps=21)
        np.testing.assert_array_equal(dv['value'], shift)


class TestCreateShiftedRefMat(unittest.TestCase):
    def setUp(self):
        self.ref_trc = np.arange(101.)
        self.stats = CorrStats({
            'start_lag': -50,
            'delta': 1,
            'npts': 101})
        self.shifts = np.linspace(-5, 5, 101)

    def test_invalid_shape(self):
        with self.assertRaises(AssertionError):
            sm.create_shifted_ref_mat(np.ones((5, 5)), None, None)

    def test_result(self):
        exp = np.array([self.ref_trc + s for s in self.shifts])
        out = sm.create_shifted_ref_mat(self.ref_trc, self.stats, self.shifts)
        np.testing.assert_array_almost_equal(out, exp)


class TestCompareWithModifiedReference(unittest.TestCase):
    def setUp(self):
        self.ref_trc = np.arange(101.)
        self.stats = CorrStats({
            'start_lag': -50,
            'delta': 1,
            'npts': 101})
        self.shifts = np.linspace(-5, 5, 101)
        self.ref_mat = np.array([self.ref_trc + s for s in self.shifts])
        self.data = np.roll(self.ref_mat, shift=1, axis=0)

    def test_result(self):
        indices = np.arange(101)
        sim_mat = sm.compare_with_modified_reference(
            self.data, self.ref_mat, indices)
        # positions were corr should be 1
        ii = np.hstack((-1, np.arange(0, 100)))
        np.testing.assert_array_almost_equal(sim_mat[np.arange(101), ii], 1)


class TestEstShiftFromDtCorrBatch(unittest.TestCase):
    """
    The batched estimator must replicate
    :func:`~seismic.monitor.stretch_mod.est_shift_from_dt_corr` row by row,
    including its numpy.ma edge-case semantics.
    """
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.B = 24
        self.T = 200

    def _compare(self, dt1, dt2, c1, c2):
        ref_cc = np.empty(self.B)
        ref_sh = np.empty(self.B)
        for b in range(self.B):
            cc, sh = sm.est_shift_from_dt_corr(dt1[b], dt2[b], c1[b], c2[b])
            ref_cc[b], ref_sh[b] = cc, sh
        bcc, bsh = sm._est_shift_from_dt_corr_batch(dt1, dt2, c1, c2)
        for ref, val in ((ref_cc, bcc), (ref_sh, bsh)):
            # NaNs must appear at the same positions
            np.testing.assert_array_equal(np.isnan(ref), np.isnan(val))
            if np.any(~np.isnan(ref)):
                np.testing.assert_allclose(
                    ref[~np.isnan(ref)], val[~np.isnan(val)], rtol=1e-10,
                    atol=1e-12)

    def test_matches_scalar_random(self):
        c1 = self.rng.uniform(-1, 1, (self.B, self.T))
        c2 = self.rng.uniform(-1, 1, (self.B, self.T))
        self._compare(
            self.rng.standard_normal((self.B, self.T)),
            self.rng.standard_normal((self.B, self.T)), c1, c2)

    def test_matches_scalar_adversarial(self):
        c1 = self.rng.uniform(-1, 1, (self.B, self.T))
        c2 = self.rng.uniform(-1, 1, (self.B, self.T))
        # non-finite correlations
        c1[0, ::10] = np.nan
        c1[1, ::7] = np.inf
        c2[2, ::11] = np.nan
        # zero correlations (numpy.ma masks the division by zero)
        c1[3, ::13] = 0.
        c2[3, ::17] = 0.
        # the 0.999 boundary of the (effectively dead) mask logic and
        # correlations outside [0, 1]
        c1[4, ::19] = 0.999
        c1[5, ::5] = 1.
        c2[6, ::23] = -0.999
        dt1 = self.rng.standard_normal((self.B, self.T))
        dt2 = self.rng.standard_normal((self.B, self.T))
        # non-finite dt values drop out of the numerator only
        dt1[7, ::3] = np.nan
        dt2[8, ::9] = np.inf
        self._compare(dt1, dt2, c1, c2)

    def test_single_time_column(self):
        self.T = 1
        self._compare(
            self.rng.standard_normal((self.B, 1)),
            self.rng.standard_normal((self.B, 1)),
            self.rng.uniform(0.1, 0.9, (self.B, 1)),
            self.rng.uniform(0.1, 0.9, (self.B, 1)))

    def test_all_invalid_returns_nan(self):
        c = np.full((self.B, self.T), np.nan)
        bcc, bsh = sm._est_shift_from_dt_corr_batch(
            self.rng.standard_normal((self.B, self.T)),
            self.rng.standard_normal((self.B, self.T)), c, c)
        self.assertTrue(np.all(np.isnan(bcc)))
        self.assertTrue(np.all(np.isnan(bsh)))


class TestEstimateReftrShifts(unittest.TestCase):
    """
    The vectorized multi-reference alignment must yield the same result as
    the former pairwise Python loop (scalar reference implementation).
    """
    def setUp(self):
        rng = np.random.default_rng(3)
        self.second_axis = np.linspace(-0.01, 0.01, 41)
        self.panel = {}
        for i in range(5):
            corr = 0.9 - 0.1 * np.abs(np.linspace(-1, 1, 60)) \
                + 0.01 * rng.standard_normal(60)
            corr[2] = np.nan          # non-finite correlation
            if i == 1:
                corr[5] = 0.          # zero correlation
            if i == 2:
                corr[7] = np.inf      # infinite correlation
            self.panel[f'reftr_{i}'] = {
                'corr': corr,
                'value': 0.002 * rng.standard_normal(60),
                'second_axis': self.second_axis,
                'sim_mat': rng.uniform(0, 1, (60, 41))}

    def _reference(self, panel):
        """ Replica of the former scalar alignment implementation. """
        stretch_vect = panel['reftr_0']['second_axis']
        delta = stretch_vect[1] - stretch_vect[0]
        n_ref = len(list(panel.keys()))
        corr = []
        shift = []
        for reftr1 in np.sort(list(panel.keys())):
            ref_idx = [r for r in np.sort(list(panel.keys())) if r != reftr1]
            for reftr2 in ref_idx:
                ccorr, sshift = sm.est_shift_from_dt_corr(
                    np.squeeze(panel[reftr1]['value']),
                    np.squeeze(panel[reftr2]['value']),
                    np.squeeze(panel[reftr1]['corr']),
                    np.squeeze(panel[reftr2]['corr']))
                corr.append(ccorr)
                shift.append(sshift)
        G = sm._create_G(n_ref)
        W = np.diag(np.array(corr))
        D = np.array(shift)
        D = np.nan_to_num(D)
        W = np.nan_to_num(W)
        GTW = np.dot(G.T, W)
        to_invert = np.dot(GTW, G)
        left_op = np.nan_to_num(np.linalg.pinv(to_invert))
        m = np.dot(left_op, np.dot(GTW, D))
        m = np.hstack((0, m))
        m = m - np.mean(m)
        m = np.around(m / delta)
        m = np.require(m, dtype='int32')
        row, col = np.squeeze(panel['reftr_0']['sim_mat']).shape
        stmp = np.zeros((row, col, n_ref))
        for (i, reftr) in enumerate(np.sort(list(panel.keys()))):
            stmp[:, :, i] = np.roll(
                np.squeeze(panel[reftr]['sim_mat']), m[i], axis=1)
        stmp_masked = np.ma.masked_array(
            stmp, mask=(np.isnan(stmp) | np.isinf(stmp)), fill_value=0)
        bsimmat = np.mean(stmp_masked, axis=2)
        corr_out = np.max(bsimmat, axis=1)
        dt_out = stretch_vect[np.argmax(bsimmat, axis=1)]
        bsimmat = bsimmat.filled(np.nan)
        try:
            corr_out = corr_out.filled(np.nan)
        except Exception:
            pass
        try:
            dt_out = dt_out.filled(np.nan).astype('int')
        except Exception:
            pass
        return corr_out, dt_out, bsimmat

    def test_matches_scalar_alignment(self):
        ref_corr, ref_dt, ref_sim = self._reference(deepcopy(self.panel))
        out = sm.estimate_reftr_shifts_from_dt_corr(self.panel)
        np.testing.assert_array_equal(ref_dt, out['value'])
        np.testing.assert_allclose(ref_corr, out['corr'], rtol=1e-10)

    def test_sim_mat(self):
        ref_corr, ref_dt, ref_sim = self._reference(deepcopy(self.panel))
        out = sm.estimate_reftr_shifts_from_dt_corr(
            deepcopy(self.panel), return_sim_mat=True)
        np.testing.assert_array_equal(ref_sim, out['sim_mat'])

    def test_panel_is_consumed(self):
        sm.estimate_reftr_shifts_from_dt_corr(self.panel)
        for k, v in self.panel.items():
            self.assertNotIn('sim_mat', v)


class TestTimeWindowsCreationScalar(unittest.TestCase):
    def test_scalar_start_scalar_width(self):
        out = sm.time_windows_creation(5, 10)
        self.assertEqual(len(out), 1)
        np.testing.assert_array_equal(out[0], np.arange(5, 15))

    def test_scalar_start_list_width(self):
        out = sm.time_windows_creation(5, [3, 7])
        np.testing.assert_array_equal(out[0], np.arange(5, 8))

    def test_list_start_list_width(self):
        out = sm.time_windows_creation([0, 10], [3, 5])
        np.testing.assert_array_equal(out[0], np.arange(0, 3))
        np.testing.assert_array_equal(out[1], np.arange(10, 15))


class TestComputeWFC(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.ref = rng.standard_normal(101)
        # rows: identical, inverted, scaled copy of the reference
        self.mat = np.vstack((self.ref, -self.ref, 3*self.ref))
        self.tw = sm.time_windows_creation([0, 10], 20)

    def test_identical_rows(self):
        for sides in ('both', 'left', 'right', 'single'):
            with self.subTest(sides=sides):
                corr = sm.compute_wfc(self.mat, self.tw, self.ref, sides)
                self.assertEqual(corr.shape, (2, 3))
                np.testing.assert_allclose(corr[:, 0], 1)
                np.testing.assert_allclose(corr[:, 1], -1)
                # normalised, so amplitude does not matter
                np.testing.assert_allclose(corr[:, 2], 1)

    def test_window_only_uses_selected_samples(self):
        mat = self.ref.copy()
        center = 50
        # destroy everything outside the right-hand window 10..29
        mat[:center + 10] = 0
        mat[center + 30:] = 0
        corr = sm.compute_wfc(mat, [np.arange(10, 30)], self.ref, 'right')
        np.testing.assert_allclose(corr, 1)
        with np.errstate(invalid='ignore'):
            corr = sm.compute_wfc(
                mat, [np.arange(10, 30)], self.ref, 'left')
        self.assertTrue(np.all(np.isnan(corr)))

    def test_1d_mat(self):
        corr = sm.compute_wfc(self.ref, self.tw, self.ref, 'both')
        self.assertEqual(corr.shape, (2, 1))
        np.testing.assert_allclose(corr, 1)

    def test_nans_removed(self):
        mat = self.mat.copy()
        mat[0, 0] = np.nan
        corr = sm.compute_wfc(mat, self.tw, self.ref, 'right')
        self.assertFalse(np.any(np.isnan(corr)))

    def test_wrong_sides(self):
        with self.assertRaises(ValueError):
            sm.compute_wfc(self.mat, self.tw, self.ref, 'middle')

    def test_wrong_ref_length(self):
        with self.assertRaises(AssertionError):
            sm.compute_wfc(self.mat, self.tw, self.ref[:-1], 'both')


class TestWFCMultiReftr(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.mat = rng.standard_normal((4, 61))
        self.tw = sm.time_windows_creation([0], 20)

    def test_single_reference(self):
        ref = self.mat[1]
        out = sm.wfc_multi_reftr(self.mat, ref, self.tw, 'both')
        self.assertEqual(list(out.keys()), ['reftr_0'])
        np.testing.assert_allclose(
            out['reftr_0'], sm.compute_wfc(self.mat, self.tw, ref, 'both'))
        np.testing.assert_allclose(out['reftr_0'][0, 1], 1)

    def test_single_reference_2d(self):
        ref = self.mat[1:2]
        out = sm.wfc_multi_reftr(self.mat, ref, self.tw, 'both')
        self.assertEqual(list(out.keys()), ['reftr_0'])

    def test_several_references(self):
        refs = self.mat[[0, 2, 3]]
        out = sm.wfc_multi_reftr(self.mat, refs, self.tw, 'right')
        self.assertEqual(sorted(out.keys()), ['reftr_0', 'reftr_1', 'reftr_2'])
        for ii, row in enumerate([0, 2, 3]):
            np.testing.assert_allclose(out['reftr_%d' % ii][0, row], 1)

    def test_nan_in_reference(self):
        ref = self.mat[0].copy()
        ref[5] = np.nan
        out = sm.wfc_multi_reftr(self.mat, ref, self.tw, 'both')
        self.assertFalse(np.any(np.isnan(out['reftr_0'])))


class TestTimeStretchApply(unittest.TestCase):
    def setUp(self):
        t = np.arange(201) - 100.
        self.mat = np.vstack([np.exp(-(t/20)**2)*np.cos(t/4)]*3)

    def test_zero_stretch_is_taper_only(self):
        out = sm.time_stretch_apply(self.mat, np.zeros(3))
        self.assertEqual(out.shape, self.mat.shape)
        taper = sm.cosine_taper(self.mat.shape[1], 0.05)
        np.testing.assert_allclose(out, self.mat*taper, atol=1e-12)

    def test_2d_stretch_multiple_columns(self):
        stretch = np.array([[0.01, 5.], [0.01, 5.], [0.01, 5.]])
        out = sm.time_stretch_apply(self.mat, stretch)
        out_1d = sm.time_stretch_apply(self.mat, np.full(3, .01))
        np.testing.assert_allclose(out, out_1d)

    def test_wrong_stretch_shape(self):
        with self.assertRaises(ValueError):
            sm.time_stretch_apply(self.mat, np.zeros((2, 1)))

    def test_stretch_and_estimate_roundtrip(self):
        # stretch the first trace and recover the stretch with the
        # estimator (opposite sign conventions, see docstring: the estimate
        # is the value that has to be applied to correct the stretch)
        stretch = 0.02
        out = sm.time_stretch_apply(self.mat[:1], np.array([stretch]))
        dv = sm.time_stretch_estimate(
            out, ref_trc=self.mat[0], stretch_range=0.05, stretch_steps=1001)
        np.testing.assert_allclose(
            np.squeeze(dv['value']), -stretch, atol=1e-3)

    def test_single_sided(self):
        mat = self.mat[:, 100:]
        out = sm.time_stretch_apply(mat, np.array([0.]*3), single_sided=True)
        taper = sm.cosine_taper(mat.shape[1], 0.05)
        np.testing.assert_allclose(out, mat*taper, atol=1e-12)
        out = sm.time_stretch_apply(mat, np.array([0.1]*3), single_sided=True)
        # first sample (t=0) is not affected by stretching
        self.assertAlmostEqual(out[0, 0], (mat*taper)[0, 0])


if __name__ == "__main__":
    unittest.main()
