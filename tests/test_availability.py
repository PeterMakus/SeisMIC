'''
Tests for the data availability overview (issue #93):
Store_Client.get_data_availability / get_response_availability,
corr_hdf5.get_correlation_availability and seismic.plot.plot_availability.

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Friday, 11th December 2026 10:00:00 am
'''
import os
import shutil
import tempfile
import unittest
import warnings

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from obspy import Trace, UTCDateTime, read_inventory  # noqa: E402

from seismic.correlate.stream import CorrTrace  # noqa: E402
from seismic.logfactory import FILENAME_FMT  # noqa: E402
from seismic.db.corr_hdf5 import (  # noqa: E402
    CorrelationDataBase, get_correlation_availability)
from seismic.plot.plot_availability import (  # noqa: E402
    plot_data_availability, plot_correlation_availability)
from seismic.trace_data.waveform import (  # noqa: E402
    Store_Client, _sds_glob_and_regex)
from seismic.utils.availability import (  # noqa: E402
    merge_intervals, rows_to_table, table_to_rows)

T0 = UTCDateTime(2020, 12, 30)


class TestHelpers(unittest.TestCase):
    def test_merge_intervals(self):
        self.assertEqual(
            merge_intervals([(5, 6), (0, 2), (1, 3), (3, 4)]),
            [(0, 4), (5, 6)])
        self.assertEqual(
            merge_intervals([(0, 1), (1.5, 2)], tol=.5), [(0, 2)])
        self.assertEqual(merge_intervals([]), [])

    def test_rows_roundtrip(self):
        rows = [dict(a=1), dict(a=2)]
        self.assertIs(rows_to_table(rows), rows)
        self.assertEqual(table_to_rows(rows), rows)
        self.assertEqual(table_to_rows(None), [])
        try:
            import pandas  # noqa: F401
        except ImportError:
            self.skipTest('pandas not installed')
        df = rows_to_table(rows, as_dataframe=True)
        self.assertEqual(list(df['a']), [1, 2])
        self.assertEqual(table_to_rows(df), rows)

    def test_sds_regex(self):
        fmt = '{year}/{network}/{station}/{channel}.{sds_type}/' \
            + '{network}.{station}.{location}.{channel}.{sds_type}.' \
            + '{year}.{doy:03d}'
        pattern, regex = _sds_glob_and_regex(fmt, 'D', 'XX', '*', '', 'HH?')
        self.assertEqual(pattern, os.path.join(
            '*', 'XX', '*', 'HH?.D', 'XX.*..HH?.D.*.*'))
        m = regex.fullmatch('2020/XX/AB/HHZ.D/XX.AB.00.HHZ.D.2020.005')
        self.assertEqual(m.groupdict(), dict(
            year='2020', network='XX', station='AB', channel='HHZ',
            sds_type='D', location='00', doy='005'))
        # inconsistent codes in folder and file name
        self.assertIsNone(
            regex.fullmatch('2020/XX/AB/HHZ.D/YY.AB.00.HHZ.D.2020.005'))


class TestRawAndResponseAvailability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cls.sc = Store_Client(
                'IRIS', cls.dir, read_only=False, logparams=dict(
                    loglevel='WARNING', logdir=os.path.join(cls.dir, 'log'),
                    filename_fmt=FILENAME_FMT))
        # AAA: 3 channels, 4 days (crossing new year), HHN only 10% on day 2
        # BBB: 1 channel, 2 days
        for sta, chans, ndays in [('AAA', 'ZNE', 4), ('BBB', 'Z', 2)]:
            for day in range(ndays):
                for c in chans:
                    npts = 8640 if (sta, day, c) == ('AAA', 2, 'N') \
                        else 86400
                    tr = Trace(
                        np.zeros(npts, dtype=np.int32), header=dict(
                            network='XX', station=sta, channel='HH' + c,
                            sampling_rate=1, starttime=T0 + day * 86400))
                    cls.sc._sds_write(
                        tr, tr.stats.starttime.year,
                        tr.stats.starttime.julday)
        inv = read_inventory().select(network='GR', station='FUR')
        inv[0].code = 'XX'
        inv[0][0].code = 'AAA'
        for cha in inv[0][0]:
            cha.start_date = T0 - 86400
            cha.end_date = None
        inv[0][0][0].response = None
        cls.sc.inventory = inv

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)
        plt.close('all')

    def test_all(self):
        rows = self.sc.get_data_availability()
        self.assertEqual(len(rows), 3 * 4 + 2)
        self.assertTrue(all(r['coverage'] == 1 for r in rows))
        self.assertEqual(rows[0], dict(
            network='XX', station='AAA', location='', channel='HHE',
            starttime=T0, endtime=T0 + 86400, coverage=1.))
        # sorted and crossing the new year
        aaa_e = [r['starttime'] for r in rows if r['channel'] == 'HHE']
        self.assertEqual(aaa_e, [T0 + ii * 86400 for ii in range(4)])

    def test_filter(self):
        rows = self.sc.get_data_availability(station='BBB')
        self.assertEqual(len(rows), 2)
        rows = self.sc.get_data_availability(channel='HH[NE]')
        self.assertEqual(len(rows), 8)
        rows = self.sc.get_data_availability(
            starttime=T0 + 86400 * 1.5, endtime=T0 + 86400 * 3)
        self.assertEqual(
            sorted({r['starttime'].timestamp for r in rows}),
            [(T0 + 86400).timestamp, (T0 + 2 * 86400).timestamp])
        self.assertEqual(self.sc.get_data_availability(network='YY'), [])

    def test_coverage(self):
        rows = self.sc.get_data_availability(
            station='AAA', channel='HHN', check_coverage=True)
        cov = [r['coverage'] for r in rows]
        np.testing.assert_allclose(cov, [1, 1, .1, 1])

    def test_dataframe(self):
        try:
            import pandas  # noqa: F401
        except ImportError:
            self.skipTest('pandas not installed')
        df = self.sc.get_data_availability(as_dataframe=True)
        self.assertEqual(len(df), 14)
        self.assertIn('coverage', df.columns)

    def test_response(self):
        rows = self.sc.get_response_availability()
        self.assertEqual(len(rows), len(self.sc.inventory[0][0]))
        self.assertEqual(sum(not r['has_response'] for r in rows), 1)
        self.assertTrue(all(r['endtime'] is None for r in rows))
        self.assertEqual(
            self.sc.get_response_availability(station='BBB'), [])

    def test_plot(self):
        raw = self.sc.get_data_availability(check_coverage=True)
        resp = self.sc.get_response_availability()
        ax = plot_data_availability(raw, resp)
        self.assertEqual(
            [t.get_text() for t in ax.get_yticklabels()],
            ['XX.AAA', 'XX.BBB'])
        # AAA raw: complete + partial, AAA resp: with + without, BBB raw
        self.assertEqual(len(ax.collections), 5)
        ax = plot_data_availability(raw, group_by='channel')
        self.assertEqual(len(ax.get_yticklabels()), 4)
        ax = plot_data_availability(
            response=resp, starttime=T0, endtime=T0 + 86400 * 10)
        self.assertEqual(len(ax.get_yticklabels()), 1)
        with self.assertRaises(ValueError):
            plot_data_availability()
        with self.assertRaises(ValueError):
            plot_data_availability(raw, group_by='nonsense')


class TestCorrelationAvailability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        co = {'corr_args': {}, 'subdivision': {}}
        cls.f = os.path.join(cls.dir, 'XX-XX.AAA-BBB.-.HHZ-HHZ.h5')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with CorrelationDataBase(cls.f, corr_options=co) as cdb:
                for tag, n in [('subdivision', 8), ('stack_86400', 2)]:
                    for ii in range(n):
                        ctr = CorrTrace(
                            np.zeros(11), start_lag=-5, end_lag=5)
                        ctr.stats.network = 'XX-XX'
                        ctr.stats.station = 'AAA-BBB'
                        ctr.stats.location = '-'
                        ctr.stats.channel = 'HHZ-HHZ'
                        dt = 86400 * 4 / n
                        ctr.stats.corr_start = T0 + ii * dt
                        ctr.stats.corr_end = T0 + (ii + 1) * dt
                        cdb.add_correlation(ctr, tag=tag)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)
        plt.close('all')

    def test_dir(self):
        rows = get_correlation_availability(self.dir)
        self.assertEqual(len(rows), 10)
        self.assertEqual(
            {r['tag'] for r in rows}, {'subdivision', 'stack_86400'})
        r = [r for r in rows if r['tag'] == 'subdivision'][0]
        self.assertEqual(r, dict(
            file=self.f, tag='subdivision', network='XX-XX',
            station='AAA-BBB', location='-', channel='HHZ-HHZ',
            starttime=T0, endtime=T0 + 43200))

    def test_filters(self):
        self.assertEqual(len(get_correlation_availability(
            self.dir, tag='subdivision')), 8)
        self.assertEqual(len(get_correlation_availability(
            self.f, tag='stack_*')), 2)
        self.assertEqual(len(get_correlation_availability(
            self.dir, tag='subdivision', starttime=T0 + 86400 * 3)), 2)
        self.assertEqual(get_correlation_availability(
            self.dir, channel='HHE-HHE'), [])
        self.assertEqual(get_correlation_availability(
            self.f, network='YY-YY'), [])

    def test_plot(self):
        rows = get_correlation_availability(self.dir)
        ax = plot_correlation_availability(rows)
        labels = [t.get_text() for t in ax.get_yticklabels()]
        self.assertEqual(labels, [
            'stack_86400: XX-XX.AAA-BBB.-.HHZ-HHZ',
            'subdivision: XX-XX.AAA-BBB.-.HHZ-HHZ'])
        ax = plot_correlation_availability(
            [r for r in rows if r['tag'] == 'subdivision'],
            group_by='station')
        self.assertEqual(
            [t.get_text() for t in ax.get_yticklabels()], ['XX-XX.AAA-BBB'])
        # contiguous windows are merged into one bar
        self.assertEqual(len(ax.collections[0].get_paths()), 1)
        with self.assertRaises(ValueError):
            plot_correlation_availability([])


if __name__ == '__main__':
    unittest.main()
