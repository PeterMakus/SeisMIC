'''
UnitTests for the local file system readers in the waveform module
(:func:`~seismic.trace_data.waveform.read_from_filesystem` and helpers).

The tests write a small SDS archive with miniSEED files into a
temporary directory.
'''

import datetime
import os
import tempfile
import unittest

import numpy as np
from obspy import Stream, Trace, UTCDateTime

from seismic.trace_data import waveform


ID = 'XX.STA1.00.HHZ'


def _make_trace(start: UTCDateTime, npts: int, seed_id: str = ID,
                delta: float = 1.) -> Trace:
    net, sta, loc, cha = seed_id.split('.')
    tr = Trace(data=np.arange(npts, dtype=np.int32))
    tr.stats.network = net
    tr.stats.station = sta
    tr.stats.location = loc
    tr.stats.channel = cha
    tr.stats.delta = delta
    tr.stats.starttime = start
    return tr


def _sds_path(base: str, tr: Trace, day: UTCDateTime) -> str:
    s = tr.stats
    folder = os.path.join(
        base, '%04d' % day.year, s.network, s.station, s.channel + '.D')
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, '%s.D.%04d.%03d' % (
        tr.id, day.year, day.julday))


class FSTestBase(unittest.TestCase):
    """Sets up an SDS archive with two full days of 1 Hz data
    (2020-01-01 and 2020-01-02) for two channels."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.day1 = UTCDateTime(2020, 1, 1)
        self.day2 = UTCDateTime(2020, 1, 2)
        for seed_id in (ID, 'XX.STA1.00.HHN'):
            for day in (self.day1, self.day2):
                tr = _make_trace(day, 86400, seed_id)
                tr.write(_sds_path(self.base, tr, day), format='MSEED')

    def tearDown(self):
        self.tmp.cleanup()


class TestFSTranslate(unittest.TestCase):
    def setUp(self):
        self.t = datetime.datetime(2010, 11, 13, 11, 36, 30)
        self.id = 'HEJSL.GJE.00.BHZ'

    def test_id_parts(self):
        for part, exp in zip(
                waveform.IDformat,
                ['HEJSL', 'hejsl', 'GJE', 'gje', '00', '00', 'BHZ', 'bhz']):
            with self.subTest(part=part):
                self.assertEqual(
                    waveform._fs_translate(part, self.id, self.t), exp)

    def test_time_parts(self):
        self.assertEqual(waveform._fs_translate('%Y', self.id, self.t), '2010')
        self.assertEqual(waveform._fs_translate('%j', self.id, self.t), '317')
        self.assertEqual(waveform._fs_translate('%b', self.id, self.t), 'Nov')
        self.assertEqual(waveform._fs_translate('%H', self.id, self.t), '11')

    def test_fixed_string(self):
        self.assertEqual(
            waveform._fs_translate('base_dir', self.id, self.t), 'base_dir')
        self.assertEqual(
            waveform._fs_translate('.D.', self.id, self.t), '.D.')

    def test_replacement(self):
        # Documented in read_from_filesystem: "%CHA('BH','')" turns
        # BHZ into Z (regression test, the bracket was not matched before)
        self.assertEqual(
            waveform._fs_translate("%CHA('BH','')", self.id, self.t), 'Z')
        self.assertEqual(
            waveform._fs_translate("%sta('g','G')", self.id, self.t), 'Gje')


class TestCurrentFilepattern(unittest.TestCase):
    def test_sds_pattern(self):
        fs = ['base', '%Y', '%NET', '%STA', ['%CHA', '.D'], [
            '%NET', '.', '%STA', '.', '%LOC', '.', '%CHA', '.D.', '%Y',
            '.', '%j']]
        t = datetime.datetime(2020, 2, 3, 4)
        self.assertEqual(
            waveform._current_filepattern(ID, t, fs),
            os.path.join(
                'base', '2020', 'XX', 'STA1', 'HHZ.D',
                'XX.STA1.00.HHZ.D.2020.034'))

    def test_docstring_example(self):
        fs = ['base_dir', '%Y', '%b', '%NET', [
            '%j', '_', '%STA', '_T_', "%CHA('BH','')", '.mseed']]
        t = datetime.datetime(2010, 11, 13, 11, 36, 30)
        self.assertEqual(
            waveform._current_filepattern('HEJSL.GJE.00.BHZ', t, fs),
            os.path.join(
                'base_dir', '2010', 'Nov', 'HEJSL', '317_GJE_T_Z.mseed'))


class TestAdjacentFilepattern(unittest.TestCase):
    def setUp(self):
        self.t = datetime.datetime(2020, 1, 1, 12)

    def test_wrong_inc(self):
        with self.assertRaises(AssertionError):
            waveform._adjacent_filepattern(ID, self.t, ['b', '%j'], 2)

    def test_day(self):
        for inc in (1, -1):
            with self.subTest(inc=inc):
                fname, t = waveform._adjacent_filepattern(
                    ID, self.t, ['b', ['%Y', '.', '%j']], inc)
                exp = self.t + inc*datetime.timedelta(days=1)
                self.assertEqual(t, exp)
                self.assertEqual(fname, os.path.join(
                    'b', exp.strftime('%Y.%j')))

    def test_hour(self):
        fname, t = waveform._adjacent_filepattern(
            ID, self.t, ['b', '%j', '%H'], 1)
        self.assertEqual(t, self.t + datetime.timedelta(hours=1))
        self.assertEqual(fname, os.path.join('b', '001', '13'))

    def test_half_day(self):
        _, t = waveform._adjacent_filepattern(ID, self.t, ['b', '%p'], -1)
        self.assertEqual(t, self.t - datetime.timedelta(hours=12))

    def test_week(self):
        _, t = waveform._adjacent_filepattern(ID, self.t, ['b', '%W'], 1)
        self.assertEqual(t, self.t + datetime.timedelta(days=7))

    def test_month(self):
        fs = ['b', '%Y', '%m']
        _, t = waveform._adjacent_filepattern(ID, self.t, fs, 1)
        self.assertEqual(t, datetime.datetime(2020, 2, 1, 12))
        # year change backwards
        _, t = waveform._adjacent_filepattern(ID, self.t, fs, -1)
        self.assertEqual(t, datetime.datetime(2019, 12, 1, 12))
        # year change forwards
        _, t = waveform._adjacent_filepattern(
            ID, datetime.datetime(2020, 12, 5), fs, 1)
        self.assertEqual(t, datetime.datetime(2021, 1, 5))

    def test_id_parts_are_skipped(self):
        # The last time specifier is used, ID parts after it are ignored
        _, t = waveform._adjacent_filepattern(
            ID, self.t, ['b', '%j', ['%STA', '%CHA']], 1)
        self.assertEqual(t, self.t + datetime.timedelta(days=1))

    def test_year(self):
        # regression test, the year used to step in the wrong direction
        _, t = waveform._adjacent_filepattern(ID, self.t, ['b', '%Y'], 1)
        self.assertEqual(t, datetime.datetime(2021, 1, 1, 12))
        _, t = waveform._adjacent_filepattern(ID, self.t, ['b', '%Y'], -1)
        self.assertEqual(t, datetime.datetime(2019, 1, 1, 12))


class TestReadFilepattern(FSTestBase):
    def test_no_files(self):
        st = waveform._read_filepattern(
            os.path.join(self.base, 'nothing*'), self.day1.datetime,
            self.day2.datetime, True, False)
        self.assertIsInstance(st, Stream)
        self.assertEqual(len(st), 0)

    def test_trim(self):
        fpattern = os.path.join(
            self.base, '2020', 'XX', 'STA1', 'HHZ.D', '*')
        start = (self.day1 + 3600).datetime
        end = (self.day1 + 7200).datetime
        st = waveform._read_filepattern(fpattern, start, end, True, True)
        self.assertEqual(len(st), 1)
        self.assertEqual(st[0].stats.starttime, UTCDateTime(start))
        self.assertEqual(st[0].stats.endtime, UTCDateTime(end))

    def test_no_trim_merges_files(self):
        fpattern = os.path.join(
            self.base, '2020', 'XX', 'STA1', 'HHZ.D', '*')
        start = (self.day1 + 3600).datetime
        end = (self.day2 + 3600).datetime
        st = waveform._read_filepattern(fpattern, start, end, False, False)
        # both day files overlap with the period and are merged into one
        self.assertEqual(len(st), 1)
        self.assertEqual(st[0].stats.starttime, self.day1)
        self.assertEqual(st[0].stats.npts, 2*86400)

    def test_file_outside_period_not_read(self):
        fpattern = os.path.join(
            self.base, '2020', 'XX', 'STA1', 'HHZ.D', '*')
        st = waveform._read_filepattern(
            fpattern, (self.day1 + 10).datetime, (self.day1 + 20).datetime,
            False, False)
        self.assertEqual(len(st), 1)
        self.assertEqual(st[0].stats.endtime, self.day1 + 86399)

    def test_merge_error_returns_empty(self):
        # Two traces with the same id but different sampling rates in one
        # file cannot be merged
        fname = os.path.join(self.base, 'mixed.mseed')
        st = Stream([
            _make_trace(self.day1, 100),
            _make_trace(self.day1 + 200, 100, delta=.5)])
        st.write(fname, format='MSEED')
        with self.assertLogs(waveform.module_logger, level='WARNING'):
            out = waveform._read_filepattern(
                fname, self.day1.datetime, (self.day1 + 1000).datetime,
                False, False)
        self.assertEqual(len(out), 0)


class TestReadFromFilesystem(FSTestBase):
    def test_wrong_time_types(self):
        with self.assertRaises(AssertionError):
            waveform.read_from_filesystem(
                ID, self.day1, self.day2.datetime, self.base)
        with self.assertRaises(AssertionError):
            waveform.read_from_filesystem(
                ID, self.day1.datetime, self.day2, self.base)

    def test_within_one_day(self):
        start = self.day1 + 3600
        end = self.day1 + 2*3600
        st = waveform.read_from_filesystem(
            ID, start.datetime, end.datetime, self.base)
        self.assertEqual(len(st), 1)
        self.assertEqual(st[0].id, ID)
        self.assertEqual(st[0].stats.starttime, start)
        self.assertEqual(st[0].stats.endtime, end)

    def test_across_midnight(self):
        start = self.day2 - 1800
        end = self.day2 + 1800
        st = waveform.read_from_filesystem(
            ID, start.datetime, end.datetime, self.base, debug=True)
        self.assertEqual(len(st), 1)
        self.assertEqual(st[0].stats.starttime, start)
        self.assertEqual(st[0].stats.endtime, end)
        self.assertEqual(st[0].stats.npts, 3601)

    def test_selects_requested_channel(self):
        st = waveform.read_from_filesystem(
            'XX.STA1.00.HHN', (self.day1 + 10).datetime,
            (self.day1 + 20).datetime, self.base)
        self.assertEqual(len(st), 1)
        self.assertEqual(st[0].id, 'XX.STA1.00.HHN')

    def test_no_trim(self):
        start = self.day1 + 3600
        end = self.day1 + 2*3600
        st = waveform.read_from_filesystem(
            ID, start.datetime, end.datetime, self.base, trim=False)
        self.assertEqual(st[0].stats.starttime, self.day1)
        self.assertEqual(st[0].stats.npts, 86400)

    def test_data_in_previous_file(self):
        # SDS files often begin a few samples before midnight. Here, the
        # beginning of day 3 is only in the file of day 2.
        tr = _make_trace(self.day2 + 86400 - 100, 200)
        day3 = self.day2 + 86400
        tr2 = _make_trace(day3 + 100, 3600)
        tr2.write(_sds_path(self.base, tr2, day3), format='MSEED')
        fname = _sds_path(self.base, tr, self.day2)
        st = Stream([_make_trace(self.day2, 86300), tr])
        st.merge()
        st.write(fname, format='MSEED')
        st = waveform.read_from_filesystem(
            ID, (day3 + 10).datetime, (day3 + 500).datetime, self.base)
        self.assertEqual(len(st), 1)
        self.assertEqual(st[0].stats.starttime, day3 + 10)
        self.assertEqual(st[0].stats.endtime, day3 + 500)

    def test_missing_data(self):
        st = waveform.read_from_filesystem(
            ID, datetime.datetime(2020, 3, 1), datetime.datetime(2020, 3, 2),
            self.base)
        self.assertEqual(len(st), 0)

    def test_custom_structure(self):
        fs = [self.base, 'custom', ['%sta', '_', '%Y', '%j', '.mseed']]
        os.makedirs(os.path.join(self.base, 'custom'))
        for day in (self.day1, self.day2):
            tr = _make_trace(day, 86400)
            tr.write(os.path.join(
                self.base, 'custom', 'sta1_%s.mseed' % day.strftime('%Y%j')),
                format='MSEED')
        start = self.day2 - 60
        end = self.day2 + 60
        st = waveform.read_from_filesystem(
            ID, start.datetime, end.datetime, fs)
        self.assertEqual(len(st), 1)
        self.assertEqual(st[0].stats.starttime, start)
        self.assertEqual(st[0].stats.endtime, end)


class TestFSClient(FSTestBase):
    def test_get_waveforms_utcdatetime(self):
        client = waveform.FS_Client(self.base)
        start = self.day2 - 60
        end = self.day2 + 60
        st = client.get_waveforms('XX', 'STA1', '00', 'HHZ', start, end)
        self.assertEqual(len(st), 1)
        self.assertEqual(st[0].stats.starttime, start)
        self.assertEqual(st[0].stats.endtime, end)

    def test_get_waveforms_datetime(self):
        client = waveform.FS_Client(self.base)
        st = client.get_waveforms(
            'XX', 'STA1', '00', 'HHN', (self.day1 + 5).datetime,
            (self.day1 + 10).datetime, trim=False)
        self.assertEqual(st[0].stats.npts, 86400)


if __name__ == "__main__":
    unittest.main()
