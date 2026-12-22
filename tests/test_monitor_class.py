'''
Tests for the :class:`~seismic.monitor.monitor.Monitor` class.

The tests write a small correlation database with synthetic
autocorrelations into a temporary project directory. The synthetic
correlations are stretched versions of one reference waveform with a known
velocity change, so the dv/v that the Monitor computes can be checked
against the input.
'''

from copy import deepcopy
import glob
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from obspy import UTCDateTime
from obspy.signal.filter import bandpass
import yaml

from seismic.correlate.stream import CorrTrace, CorrStream
from seismic.db.corr_hdf5 import CorrelationDataBase, h5_FMTSTR
from seismic.monitor.dv import DV, read_dv
from seismic.monitor.monitor import Monitor, average_components
from seismic.monitor.wfc import read_wfc


paramfile = os.path.join(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
    'params_example.yaml')
with open(paramfile, "r") as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

FS = 10.
LAG = np.arange(-500, 501)/FS
START = UTCDateTime(2020, 1, 1)
NDAYS = 10
# true velocity change (dv/v) for each day
DVV = np.linspace(0, 0.005, NDAYS)
NET = 'XX-XX'
STA = 'STA1-STA1'
LOC = '00-00'


def _reference() -> np.ndarray:
    rng = np.random.default_rng(0)
    return bandpass(
        rng.standard_normal(LAG.size), 0.5, 2, FS, zerophase=True)\
        * np.exp(-abs(LAG)/30)


def write_corr_db(
    corrdir: str, co: dict, channel: str = 'HHZ-HHZ', per_day: int = 1,
        dist: float = 0.):
    """Write a correlation database with a velocity increase over time."""
    ref = _reference()
    st = CorrStream()
    inc = 86400/per_day
    for k in range(NDAYS):
        # a velocity increase means that the waveform arrives earlier
        data = np.interp(LAG*(1+DVV[k]), LAG, ref)
        for h in range(per_day):
            cst = START + k*86400 + h*inc
            hdr = dict(
                network=NET, station=STA, location=LOC, channel=channel,
                sampling_rate=FS, start_lag=LAG[0], corr_start=cst,
                corr_end=cst + inc, dist=dist, stel=0., evel=0.)
            st.append(CorrTrace(data.copy(), _header=hdr))
    os.makedirs(corrdir, exist_ok=True)
    f = h5_FMTSTR.format(
        dir=corrdir, network=NET, station=STA, location=LOC, channel=channel)
    with CorrelationDataBase(f, corr_options=co) as cdb:
        cdb.add_correlation(st)
    return f


class MonitorTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.proj_dir = self.tmp.name
        opt = deepcopy(config)
        opt['proj_dir'] = self.proj_dir
        opt['net'] = {'network': 'XX', 'station': 'STA1', 'component': '?'}
        opt['co']['corr_args']['lengthToSave'] = 50
        end = str(START + NDAYS*86400)
        opt['dv'].update(
            start_date=str(START), end_date=end, freq_min=0.5, freq_max=2,
            tw_start=5, tw_len=30, plot_vel_change=False, compute_tt=False,
            stretch_range=0.02, stretch_steps=401, preprocessing=[],
            postprocessing=[])
        opt['wfc'].update(
            start_date=str(START), end_date=end, freq_min=[0.5, 1],
            freq_max=[1, 2], tw_start=[5, 10], tw_len=10, preprocessing=[],
            save_comps=False)
        self.opt = opt
        self.corrdir = os.path.join(self.proj_dir, opt['co']['subdir'])
        self.dvdir = os.path.join(self.proj_dir, opt['dv']['subdir'])
        self.wfcdir = os.path.join(self.proj_dir, opt['wfc']['subdir'])

    def tearDown(self):
        self.tmp.cleanup()

    def dvfiles(self):
        return sorted(os.listdir(self.dvdir))


class TestMonitorInit(MonitorTestBase):
    def test_init_dict(self):
        f = write_corr_db(self.corrdir, self.opt['co'])
        m = Monitor(self.opt)
        self.assertTrue(os.path.isdir(self.dvdir))
        self.assertEqual(m.netlist, [NET])
        self.assertEqual(m.statlist, [STA])
        self.assertEqual(m.infiles, [f])
        self.assertEqual(len(m.starttimes), NDAYS)
        np.testing.assert_array_equal(m.endtimes - m.starttimes, 86400)
        # the parameters are dumped into the log directory
        logdir = os.path.join(self.proj_dir, self.opt['log_subdir'])
        self.assertTrue(glob.glob(os.path.join(logdir, 'params*.txt')))

    def test_init_yaml_file(self):
        write_corr_db(self.corrdir, self.opt['co'])
        fname = os.path.join(self.proj_dir, 'params.yaml')
        with open(fname, 'w') as f:
            yaml.dump(self.opt, f)
        m = Monitor(fname)
        self.assertEqual(m.statlist, [STA])
        self.assertEqual(m.outdir, self.dvdir)

    def test_init_no_data(self):
        m = Monitor(self.opt)
        self.assertEqual(m.infiles, [])

    def test_init_stream_mask_options(self):
        # UTCDateTimes in the preprocessing have to be converted before
        # the options are dumped to json
        self.opt['co']['preProcessing'] = [{
            'function': 'seismic.correlate.preprocessing_stream.'
            + 'stream_mask_at_utc',
            'args': {'starts': [UTCDateTime(2020, 1, 1)],
                     'ends': [UTCDateTime(2020, 1, 2)]}}]
        Monitor(self.opt)
        # the original options are not modified
        self.assertIsInstance(
            self.opt['co']['preProcessing'][0]['args']['starts'][0],
            UTCDateTime)


class TestComputeVelocityChange(MonitorTestBase):
    def _run(self, **kwargs):
        f = write_corr_db(self.corrdir, self.opt['co'], **kwargs)
        m = Monitor(self.opt)
        return m, f

    def _check_dv(self, dv: DV):
        # dv/v is measured relative to the mean reference, plotting shows
        # -dv.value as dv/v
        exp = DVV - DVV.mean()
        np.testing.assert_allclose(-dv.value, exp, atol=2e-4)
        self.assertTrue(np.all(dv.corr > 0.99))

    def test_bulk_recovers_dvv(self):
        m, _ = self._run(per_day=4)
        m.compute_velocity_change_bulk()
        self.assertEqual(
            self.dvfiles(), ['DV-%s.%s.%s.HHZ-HHZ.npz' % (NET, STA, LOC)])
        dv = read_dv(os.path.join(self.dvdir, self.dvfiles()[0]))
        self.assertEqual(dv.value_type, 'stretch')
        self.assertEqual(dv.method, 'single_ref')
        self.assertEqual(len(dv.value), NDAYS)
        self._check_dv(dv)

    def test_single(self):
        m, f = self._run()
        m.compute_velocity_change(f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ')
        dv = read_dv(os.path.join(self.dvdir, self.dvfiles()[0]))
        self._check_dv(dv)
        self.assertIsNotNone(dv.sim_mat)

    def test_custom_reference(self):
        m, f = self._run()
        # the reference trace of the first day
        ref = np.interp(LAG*(1+DVV[0]), LAG, _reference())
        m.compute_velocity_change(
            f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ', ref_trcs=ref)
        dv = read_dv(os.path.join(self.dvdir, self.dvfiles()[0]))
        np.testing.assert_allclose(-dv.value, DVV - DVV[0], atol=2e-4)

    def test_pre_and_postprocessing(self):
        self.opt['dv']['preprocessing'] = [
            {'function': 'select_time', 'args': {
                'start': [0, 0, 0], 'end': [23, 59, 59], 'exclude': False}},
            {'function': 'smooth', 'args': {
                'wsize': 2, 'wtype': 'hanning', 'axis': 1}}]
        self.opt['dv']['postprocessing'] = [
            {'function': 'smooth_sim_mat', 'args': {'win_len': 3}}]
        m, f = self._run()
        m.compute_velocity_change(f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ')
        dv = read_dv(os.path.join(self.dvdir, self.dvfiles()[0]))
        self.assertEqual(len(dv.value), NDAYS)
        # smoothing over a linear trend barely changes the inner values
        np.testing.assert_allclose(
            -dv.value[1:-1], (DVV - DVV.mean())[1:-1], atol=5e-4)

    def test_full_coda(self):
        # tw_len = None uses the whole correlation function
        self.opt['dv']['tw_len'] = None
        self.opt['dv']['tw_start'] = 0
        self.opt['co']['corr_args']['lengthToSave'] = 100
        m, f = self._run()
        with mock.patch.object(m.logger, 'info'):
            m.compute_velocity_change(
                f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ')
        dv = read_dv(os.path.join(self.dvdir, self.dvfiles()[0]))
        self.assertEqual(len(dv.value), NDAYS)
        # the synthetic velocity change is recovered (it used to be measured
        # on the already stretch-corrected data, i.e. ~0)
        np.testing.assert_allclose(
            -dv.value, DVV - DVV.mean(), atol=5e-4)

    def test_plot(self):
        self.opt['dv']['plot_vel_change'] = True
        m, f = self._run()
        with mock.patch.object(DV, 'plot') as plot_mock:
            m.compute_velocity_change(
                f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ')
        plot_mock.assert_called_once()
        self.assertEqual(
            plot_mock.call_args.kwargs['save_dir'],
            os.path.join(self.proj_dir, self.opt['fig_subdir']))

    def test_travel_time_too_long(self):
        # 30 km at 1 km/s moves the window to 35 + 30 s > lengthToSave
        self.opt['dv']['compute_tt'] = True
        self.opt['dv']['rayleigh_wave_velocity'] = 1
        m, f = self._run(dist=30.)
        with self.assertRaises(ValueError):
            m.compute_velocity_change(
                f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ')

    def test_travel_time(self):
        self.opt['dv']['compute_tt'] = True
        self.opt['dv']['rayleigh_wave_velocity'] = 1
        self.opt['dv']['tw_len'] = 20
        m, f = self._run(dist=10.)
        m.compute_velocity_change(f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ')
        dv = read_dv(os.path.join(self.dvdir, self.dvfiles()[0]))
        self._check_dv(dv)

    def test_window_too_long(self):
        # regression test: used to raise an UnboundLocalError, because the
        # error message used the distance, which is only defined if
        # compute_tt is True.
        self.opt['dv']['tw_len'] = 60
        m, f = self._run()
        with self.assertRaises(ValueError):
            m.compute_velocity_change(
                f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ')

    def test_bulk_logs_errors(self):
        self.opt['dv']['tw_start'] = 30
        self.opt['dv']['compute_tt'] = True
        m, _ = self._run(dist=30.)
        with mock.patch.object(m.logger, 'exception') as exc_mock:
            m.compute_velocity_change_bulk()
        exc_mock.assert_called_once()
        self.assertEqual(self.dvfiles(), [])

    def test_bulk_logs_missing_data(self):
        m, _ = self._run()
        with mock.patch.object(
            m, 'compute_velocity_change', side_effect=KeyError('x')), \
                mock.patch.object(m.logger, 'exception') as exc_mock:
            m.compute_velocity_change_bulk()
        exc_mock.assert_called_once()
        self.assertIn('No correlation data', exc_mock.call_args.args[0])


class TestComputeComponentsAverage(MonitorTestBase):
    def setUp(self):
        super().setUp()
        for cha in ('HHZ-HHZ', 'HHE-HHE', 'HHE-HHZ'):
            write_corr_db(self.corrdir, self.opt['co'], channel=cha)
        self.m = Monitor(self.opt)
        self.m.compute_velocity_change_bulk()

    def test_wrong_method(self):
        with self.assertRaises(ValueError):
            self.m.compute_components_average('bla')

    def test_stationwide(self):
        self.m.compute_components_average('StationWide')
        outf = 'DV-%s.%s.av.npz' % (NET, STA)
        self.assertIn(outf, self.dvfiles())
        dv = read_dv(os.path.join(self.dvdir, outf))
        self.assertEqual(dv.stats.channel, 'av')
        np.testing.assert_allclose(-dv.value, DVV - DVV.mean(), atol=2e-4)

    def test_crosscomponents_single_comp(self):
        # Only one cross-component combination, so nothing is averaged
        with mock.patch.object(self.m.logger, 'warn') as warn_mock:
            self.m.compute_components_average('CrossComponents')
        warn_mock.assert_called_once()
        self.assertEqual(len(self.dvfiles()), 3)

    def test_crossstations_none(self):
        # Only auto-station combinations, nothing to average
        self.m.compute_components_average('CrossStations')
        self.assertEqual(len(self.dvfiles()), 3)

    def test_plot(self):
        self.m.options['dv']['plot_vel_change'] = True
        with mock.patch.object(DV, 'plot') as plot_mock:
            self.m.compute_components_average('StationWide')
        plot_mock.assert_called_once()

    def test_autocomponents(self):
        # Averages HHZ-HHZ and HHE-HHE (regression test, used to raise a
        # TypeError)
        with mock.patch(
            'seismic.monitor.monitor.average_components',
                wraps=average_components) as av_mock:
            self.m.compute_components_average('AutoComponents')
        dvs = av_mock.call_args.args[0]
        self.assertEqual(
            sorted(dv.stats.channel for dv in dvs), ['HHE-HHE', 'HHZ-HHZ'])
        outf = 'DV-%s.%s.av-auto.npz' % (NET, STA)
        self.assertIn(outf, self.dvfiles())
        dv = read_dv(os.path.join(self.dvdir, outf))
        np.testing.assert_allclose(-dv.value, DVV - DVV.mean(), atol=2e-4)


class TestWaveformCoherence(MonitorTestBase):
    def setUp(self):
        super().setUp()
        self.f = write_corr_db(self.corrdir, self.opt['co'])

    def test_single(self):
        m = Monitor(self.opt)
        wfcs = list(m.compute_waveform_coherence(
            self.f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ'))
        # two frequency bands x two time windows
        self.assertEqual(len(wfcs), 4)
        procs = sorted(
            (w.wfc_processing['freq_min'], w.wfc_processing['tw_start'])
            for w in wfcs)
        self.assertEqual(procs, [(0.5, 5), (0.5, 10), (1, 5), (1, 10)])
        for w in wfcs:
            self.assertEqual(w['reftr_0'].shape, (1, NDAYS))
            # the synthetic waveforms are very similar
            self.assertTrue(np.all(w['reftr_0'] > 0.9))
            self.assertTrue(hasattr(w, 'mean'))
        # nothing is saved unless save_comps is set
        self.assertFalse(os.listdir(self.wfcdir))

    def test_save_comps_scalar_options(self):
        self.opt['wfc'].update(
            freq_min=0.5, freq_max=1, tw_start=5, tw_len=[10],
            save_comps=True,
            preprocessing=[
                {'function': 'select_time', 'args': {
                    'start': [0, 0, 0], 'end': [23, 59, 59],
                    'exclude': False}},
                {'function': 'smooth', 'args': {
                    'wsize': 2, 'wtype': 'hanning', 'axis': 1}}])
        m = Monitor(self.opt)
        wfcs = list(m.compute_waveform_coherence(
            self.f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ'))
        self.assertEqual(len(wfcs), 1)
        self.assertEqual(
            os.listdir(self.wfcdir),
            ['WFC-%s.%s.HHZ-HHZ.f0.5-1.tw5-10.npz' % (NET, STA)])

    def test_freq_length_mismatch(self):
        self.opt['wfc']['freq_max'] = [1]
        m = Monitor(self.opt)
        with self.assertRaises(ValueError):
            list(m.compute_waveform_coherence(
                self.f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ'))

    def test_tw_length_mismatch(self):
        self.opt['wfc']['tw_len'] = [10, 10, 10]
        m = Monitor(self.opt)
        with self.assertRaises(ValueError):
            list(m.compute_waveform_coherence(
                self.f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ'))

    def test_fmin_larger_fmax(self):
        self.opt['wfc']['freq_min'] = [2]
        self.opt['wfc']['freq_max'] = [1]
        m = Monitor(self.opt)
        with self.assertRaises(ValueError):
            list(m.compute_waveform_coherence(
                self.f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ'))

    def test_short_window_logged(self):
        # 0.5 s window is too short and is skipped with an error message
        self.opt['wfc'].update(
            freq_min=0.5, freq_max=1, tw_start=0, tw_len=0.5)
        m = Monitor(self.opt)
        with mock.patch.object(m.logger, 'error') as err_mock:
            wfcs = list(m.compute_waveform_coherence(
                self.f, 'subdivision', NET, STA, LOC, 'HHZ-HHZ'))
        self.assertEqual(wfcs, [])
        err_mock.assert_called_once()

    def test_bulk(self):
        write_corr_db(self.corrdir, self.opt['co'], channel='HHE-HHE')
        m = Monitor(self.opt)
        m.compute_waveform_coherence_bulk()
        files = sorted(os.listdir(self.wfcdir))
        self.assertEqual(len(files), 4)
        self.assertIn(
            'WFC-%s.%s.%s.av.f0.5-1.tw5-10.npz' % (NET, STA, LOC), files)
        wfc = read_wfc(os.path.join(self.wfcdir, files[0]))
        self.assertEqual(wfc.stats.channel, 'av')
        self.assertEqual(wfc['reftr_0'].shape, (1, NDAYS))


if __name__ == "__main__":
    unittest.main()
