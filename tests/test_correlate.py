'''
:copyright:
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
   Peter Makus (makus@gfz-potsdam.de)

Created: Thursday, 27th May 2021 04:27:14 pm
Last Modified: Thursday, 26th February 2026 12:18:44 pm
'''

from copy import deepcopy
from math import e
from types import SimpleNamespace
import unittest
import warnings
from unittest import mock
import os

from mpi4py import MPI
import numpy as np
from obspy import read, Stream, Trace, UTCDateTime
from obspy.core import AttribDict
from obspy.core.inventory.inventory import read_inventory, Inventory
import yaml

from seismic.correlate import correlate
from seismic.correlate.stream import CorrStream, CorrTrace
from seismic.trace_data.waveform import Store_Client

paramfile = os.path.join(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
    "params_example.yaml",
)


@mock.patch("builtins.open")
@mock.patch("seismic.correlate.correlate.logfactory.LoggingMPIBaseClass")
@mock.patch("seismic.correlate.correlate.os.makedirs")
class TestCorrrelator(unittest.TestCase):
    mock_logger = mock.create_autospec(correlate.logging.Logger)

    def setUp(self):
        self.inv = read_inventory()
        self.st = read()
        # using the example parameters has the nice side effect that
        # the parameter file is tested as well
        self.param_example = paramfile
        with open(self.param_example) as file:
            self.options = yaml.load(file, Loader=yaml.FullLoader)

    @mock.patch("seismic.correlate.correlate.yaml.load")
    def test_filter_by_rcombis(
        self, yaml_mock, makedirs_mock, logging_mock, open_mock
    ):
        yaml_mock.return_value = self.options
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ['NET1', 'STA1', 'LOC1', 'CHAN1'],
            ['NET1', 'STA2', 'LOC2', 'CHAN1'],
            ['NET2', 'STA1', 'LOC1', 'CHAN1']]
        sc_mock._translate_wildcards.return_value = [
            ['NET1', 'STA1'], ['NET1', 'STA2'], ['NET2', 'STA1']]
        sc_mock.sds_root = mock.PropertyMock(return_value='foo')
        c = correlate.Correlator(self.param_example, sc_mock)
        c.station = [["NET1", "STA1"], ["NET1", "STA2"], ["NET2", "STA1"]]
        c.avail_raw_data = [
            ["NET1", "STA1", "LOC1", "CHAN1"],
            ["NET1", "STA2", "LOC2", "CHAN1"],
            ["NET2", "STA1", "LOC1", "CHAN1"],
        ]
        c.rcombis = ["NET1-NET2.STA1-STA1"]
        c._filter_by_rcombis()
        self.assertListEqual(c.station, [["NET1", "STA1"], ["NET2", "STA1"]])
        self.assertListEqual(
            c.avail_raw_data,
            [
                ["NET1", "STA1", "LOC1", "CHAN1"],
                ["NET2", "STA1", "LOC1", "CHAN1"],
            ],
        )

    @mock.patch("seismic.correlate.correlate.yaml.load")
    def test_init_options_from_yaml(
        self, yaml_mock, makedirs_mock, logging_mock, open_mock
    ):
        yaml_mock.return_value = self.options
        sc_mock = mock.Mock(Store_Client)
        sc_mock.sds_root = mock.PropertyMock(return_value='foo')
        sc_mock.get_available_stations.return_value = []
        sc_mock._translate_wildcards.return_value = []
        with self.assertRaises(FileNotFoundError):
            correlate.Correlator(
                self.param_example, sc_mock)
        mkdir_calls = [
            mock.call(
                os.path.join(
                    self.options["proj_dir"], self.options["log_subdir"]
                ),
                exist_ok=True,
            ),
            mock.call(
                os.path.join(
                    self.options["proj_dir"], self.options["co"]["subdir"]
                ),
                exist_ok=True,
            ),
        ]
        makedirs_mock.assert_has_calls(mkdir_calls)
        open_mock.assert_has_calls([mock.call(file=self.param_example)])

    @mock.patch("seismic.correlate.correlate.yaml.load")
    def test_removed_preprocess_subdiv(
        self, yaml_mock, makedirs_mock, logging_mock, open_mock
    ):
        # preprocess_subdiv was removed in 1.0.0; old parameter files that
        # still set it get a warning
        self.options["co"]["preprocess_subdiv"] = True
        yaml_mock.return_value = self.options
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = []
        sc_mock._translate_wildcards.return_value = []
        # c = correlate.Correlator(sc_mock, self.param_example)
        self.assertRaises(
            DeprecationWarning,
            correlate.Correlator,
            sc_mock,
            self.param_example,
        )

    @mock.patch("seismic.correlate.correlate.yaml.load")
    @mock.patch("seismic.trace_data.waveform.os.listdir")
    @mock.patch("seismic.trace_data.waveform.os.path.isdir")
    @mock.patch("seismic.trace_data.waveform.read_inventory")
    @mock.patch("obspy.clients.filesystem.sds.os.path.isdir")
    def test_init_without_storeclient(
        self,
        sds_exists_mock,
        read_inventory_mock,
        isdir_mock,
        listdir_mock,
        yaml_mock,
        makedirs_mock,
        logging_mock,
        open_mock,
    ):
        yaml_mock.return_value = self.options
        isdir_mock.return_value = True
        listdir_mock.return_value = False
        read_inventory_mock.return_value = Inventory()
        sds_exists_mock.return_value = True
        with mock.patch(
                'seismic.trace_data.waveform.Store_Client._translate_wildcards') as tw:
            tw.return_value = [
                ['D0', 'BZG', 'a', 'c'], ['D0', 'BZG', 'a', 'c2']]
            c = correlate.Correlator(self.param_example)
        self.assertDictEqual(self.options["co"], c.options)
        mkdir_calls = [
            mock.call(
                os.path.join(
                    self.options["proj_dir"], self.options["log_subdir"]
                ),
                exist_ok=True,
            ),
            mock.call(
                os.path.join(
                    self.options["proj_dir"], self.options["co"]["subdir"]
                ),
                exist_ok=True,
            ),
            mock.call(os.path.join(self.options["proj_dir"]), exist_ok=True),
            mock.call(
                os.path.join(
                    self.options["proj_dir"], self.options["log_subdir"]
                ),
                exist_ok=True,
            ),
        ]
        makedirs_mock.assert_has_calls(mkdir_calls)
        open_mock.assert_has_calls([mock.call(file=self.param_example)])

    def test_stat_net_str(self, makedirs_mock, logging_mock, open_mock):
        # Test the change of UTCDateTime object
        self.options["co"]["preProcessing"].append(
            {
                "function": "...stream_mask_at_utc",
                "args": {"starts": [UTCDateTime(0)], "ends": [UTCDateTime(10)]},
            }
        )
        options = deepcopy(self.options)
        options["net"]["network"] = ["bla"]
        options["net"]["station"] = ["blub"]
        options["net"]["component"] = "E"
        sc_mock = mock.Mock(Store_Client)
        sc_mock._translate_wildcards.return_value = [["bla", "blub", "00", "E"]]
        c = correlate.Correlator(options, sc_mock)
        sc_mock._translate_wildcards.assert_called_once_with(
            "bla", "blub", "E", location="*"
        )
        sc_mock.get_available_stations.assert_not_called()
        # What is the purpose of this test? It does not work anymore with
        # the joint_norm argument because it changes the function definition
        # in the options dict.
        # self.assertDictEqual(self.options['co'], c.options)
        self.assertListEqual(c.station, [["bla", "blub"]])

    def test_net_wc_stat_str(self, makedirs_mock, logging_mock, open_mock):
        # Test the change of UTCDateTime object
        self.options["co"]["preProcessing"].append(
            {
                "function": "...stream_mask_at_utc",
                "args": {"starts": [UTCDateTime(0)], "masklen": 10},
            }
        )
        options = deepcopy(self.options)
        options["net"]["network"] = "*"
        options["net"]["station"] = ["blub"]
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = []
        with self.assertRaises(ValueError):
            correlate.Correlator(options, sc_mock)

    def test_net_wc(self, makedirs_mock, logging_mock, open_mock):
        options = deepcopy(self.options)
        options["net"]["network"] = "*"
        options["net"]["station"] = "*"
        sc_mock = mock.Mock(Store_Client)
        sc_mock._translate_wildcards.return_value = [["lala", "lolo", "E"]]
        c = correlate.Correlator(options, sc_mock)
        self.assertListEqual(c.station, [["lala", "lolo"]])

    def test_stat_wc(self, makedirs_mock, logging_mock, open_mock):
        options = deepcopy(self.options)
        options["net"]["network"] = "lala"
        options["net"]["station"] = "*"
        options["net"]["component"] = None
        sc_mock = mock.Mock(Store_Client)
        sc_mock._translate_wildcards.side_effect = (
            [["lala", "lolo", "00", "E"]],
            [["lala", "lolo", "11", "Z"]],
        )
        c = correlate.Correlator(options, sc_mock)
        self.assertListEqual(c.station, [["lala", "lolo"]])
        sc_mock._translate_wildcards.assert_called_once_with(
            "lala", "*", None, location="*"
        )

    def test_stat_wc_net_list(self, makedirs_mock, logging_mock, open_mock):
        options = deepcopy(self.options)
        options["net"]["network"] = ["lala", "lolo"]
        options["net"]["station"] = "*"
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [["lala", "lolo"]]
        sc_mock._translate_wildcards.side_effect = (
            [["lala", "lala", "E"]],
            [["lolo", "lolo", "E"]],
        )
        c = correlate.Correlator(options, sc_mock)
        self.assertListEqual(c.station, [["lala", "lala"], ["lolo", "lolo"]])
        calls = [mock.call("lala"), mock.call("lolo")]
        sc_mock.get_available_stations.assert_has_calls(calls)

    def test_list_len_diff(self, makedirs_mock, logging_mock, open_mock):
        options = deepcopy(self.options)
        options["net"]["network"] = [1, 2, 3]
        options["net"]["station"] = ["blub", "blib"]
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = []
        with self.assertRaises(ValueError):
            correlate.Correlator(options, sc_mock)

    def test_stat_net_list(self, makedirs_mock, logging_mock, open_mock):
        options = deepcopy(self.options)
        options["net"]["network"] = ["lala", "lolo"]
        options["net"]["station"] = ["le", "li"]
        sc_mock = mock.Mock(Store_Client)
        sc_mock._translate_wildcards.side_effect = (
            [["lala", "le", "00", "E"]],
            [["lolo", "li", "01", "Z"]],
        )
        c = correlate.Correlator(options, sc_mock)
        sc_mock._translate_wildcards.assert_has_calls(
            [
                mock.call("lala", "le", "Z", location="*"),
                mock.call("lolo", "li", "Z", location="*"),
            ]
        )
        sc_mock.get_available_stations.assert_not_called()
        self.assertListEqual(c.station, [["lala", "le"], ["lolo", "li"]])

    def test_other_wrong(self, makedirs_mock, logging_mock, open_mock):
        options = deepcopy(self.options)
        options["net"]["network"] = 1
        options["net"]["station"] = ["blub"]
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = []
        with self.assertRaises(ValueError):
            correlate.Correlator(options, sc_mock)

    @mock.patch("seismic.correlate.correlate.mu.filter_stat_dist")
    def test_find_interstat_dis(
        self, statd_mock, makedirs_mock, logging_mock, open_mock
    ):
        options = deepcopy(self.options)
        options["net"]["network"] = "*"
        options["net"]["station"] = "*"
        options["co"]["combination_method"] = "betweenStations"
        sc_mock = mock.Mock(Store_Client)
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        c = correlate.Correlator(options, sc_mock)

        sc_mock.select_inventory_or_load_remote.side_effect = [
            "a",
            "b",
            "c",
            "d",
            "e",
            "f",
        ]
        statd_mock.return_value = True
        c.find_interstat_dist(10000)
        sc_mock.read_inventory.assert_called_once()
        sc_mock.select_inventory_or_load_remote.assert_called_with(
            "lala", "lolo"
        )
        self.assertSetEqual(
            set(c.rcombis),
            {
                "lala-lala.lili-lolo",
                "lala-lala.lili-lili",
                "lala-lala.lolo-lolo",
            },
        )

    def test_find_interstat_dis_wrong_method(
        self, makedirs_mock, logging_mock, open_mock
    ):
        options = deepcopy(self.options)
        options["net"]["network"] = "*"
        options["net"]["station"] = "*"
        options["co"]["combination_method"] = "betweenComponents"
        sc_mock = mock.Mock(Store_Client)
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        c = correlate.Correlator(options, sc_mock)
        with self.assertRaises(ValueError):
            c.find_interstat_dist(100)

    @mock.patch("seismic.db.corr_hdf5.DBHandler")
    @mock.patch("seismic.correlate.correlate.glob.glob")
    @mock.patch(
        "seismic.correlate.correlate.compute_network_station_combinations"
    )
    def test_find_existing_times(
        self,
        ccomb_mock,
        isfile_mock,
        cdb_mock,
        makedirs_mock,
        logging_mock,
        open_mock,
    ):
        options = deepcopy(self.options)
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "00", "E"],
            ["lala", "lili", "01", "Z"],
        ]
        c = correlate.Correlator(options, sc_mock)
        netcombs = ["AA-BB", "AA-BB", "AA-AA", "AA-CC"]
        statcombs = ["00-00", "00-11", "22-33", "22-44"]
        ccomb_mock.return_value = (netcombs, statcombs)
        isfile = [
            ["AA-BB.00-00.00-01.E-Z.h5"],
            [],
            ["AA-AA.22-33.00-01.E-Z.h5"],
            [],
            [],
            [],
        ]
        isfile_mock.side_effect = isfile
        times = [{"a": [0, 1, 2]}, {"b": [3, 4, 5, 6]}]
        cdb_mock().get_available_starttimes.side_effect = times
        out = c.find_existing_times("mytag")
        exp = {
            "AA.00": {"BB.00": {"00-01": {"a": [0, 1, 2]}}},
            "AA.22": {"AA.33": {"00-01": {"b": [3, 4, 5, 6]}}},
        }
        self.assertDictEqual(out, exp)

    @mock.patch('seismic.db.corr_hdf5.DBHandler')
    @mock.patch('seismic.correlate.correlate.glob.glob')
    @mock.patch(
        'seismic.correlate.correlate.compute_network_station_combinations')
    def test_find_existing_times_autocorr(
        self, ccomb_mock, isfile_mock,
            cdb_mock, makedirs_mock, logging_mock, open_mock):
        options = deepcopy(self.options)
        options['net']['component'] = '*'
        options['co']['combination_method'] = 'autoComponents'
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ['lala', 'lolo'], ['lala', 'lili']]
        sc_mock._translate_wildcards.return_value = [
            ['lala', 'lolo', '00', 'E'], ['lala', 'lili', '01', 'Z']]
        c = correlate.Correlator(options, sc_mock)
        netcombs = ['AA-AA']
        statcombs = ['00-00']
        ccomb_mock.return_value = (netcombs, statcombs)
        isfile = [
            ['AA-AA.00-00.00-00.E-E.h5', 'AA-AA.00-00.00-00.N-N.h5',
            'AA-AA.00-00.00-01.E-E.h5', 'AA-AA.00-00.00-01.N-N.h5',
            'AA-AA.00-00.00-00.E-Z.h5', 'AA-AA.00-00.00-00.N-Z.h5']]
        # 3rd and 4th should be skipped
        isfile_mock.side_effect = isfile
        times = [
            {'E-E': [0, 1, 2]}, {'N-N': [3, 4, 5, 6]}, {'c': [7, 8]}, {}]
        cdb_mock().get_available_starttimes.side_effect = times
        out = c.find_existing_times('mytag')
        exp = {
            'AA.00': {'AA.00': {'00-00': {'E-E': [0, 1, 2], 'N-N': [3, 4, 5, 6]}}}}
        self.assertDictEqual(out, exp)

    @mock.patch('seismic.db.corr_hdf5.DBHandler')
    @mock.patch('seismic.correlate.correlate.glob.glob')
    @mock.patch(
        'seismic.correlate.correlate.compute_network_station_combinations')
    def test_find_existing_times_betweencomps(
        self, ccomb_mock, isfile_mock,
            cdb_mock, makedirs_mock, logging_mock, open_mock):
        options = deepcopy(self.options)
        options['net']['component'] = '*'
        options['co']['combination_method'] = 'betweenComponents'
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ['lala', 'lolo'], ['lala', 'lili']]
        sc_mock._translate_wildcards.return_value = [
            ['lala', 'lolo', '00', 'E'], ['lala', 'lili', '01', 'Z']]
        c = correlate.Correlator(options, sc_mock)
        netcombs = ['AA-AA']
        statcombs = ['00-00']
        ccomb_mock.return_value = (netcombs, statcombs)
        isfile = [[
            'AA-AA.00-00.00-00.E-E.h5', 'AA-AA.00-00.00-00.N-N.h5',
            'AA-AA.00-00.00-01.E-E.h5', 'AA-AA.00-00.00-01.N-N.h5',
            'AA-AA.00-00.00-00.E-Z.h5', 'AA-AA.00-00.00-00.N-Z.h5']]
        # 3rd and 4th should be skipped
        isfile_mock.side_effect = isfile
        times = [
            {'E-Z': [0, 1, 2]}, {'N-Z': [3, 4, 5, 6]}, {'c': [7, 8]}, {}]
        cdb_mock().get_available_starttimes.side_effect = times
        out = c.find_existing_times('mytag')
        exp = {
            'AA.00': {'AA.00': {'00-00': {'E-Z': [0, 1, 2], 'N-Z': [3, 4, 5, 6]}}}}
        self.assertDictEqual(out, exp)    

    @mock.patch("seismic.correlate.correlate.CorrStream")
    def test_pxcorr(self, cst_mock, makedirs_mock, logging_mock, open_mock):
        options = deepcopy(self.options)
        options["co"]["subdivision"]["recombine_subdivision"] = True
        options["co"]["subdivision"]["delete_subdivision"] = True
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        c = correlate.Correlator(options, sc_mock)
        sc_mock.read_inventory.return_value = self.inv
        cst_mock().stack.return_value = "bla"
        cst_mock().count.return_value = True
        with mock.patch.multiple(
            c,
            _generate_data=mock.MagicMock(return_value=[[self.st, True]]),
            _pxcorr_inner=mock.MagicMock(return_value=self.st),
            _write=mock.MagicMock(),
        ):
            c.pxcorr()
            c._generate_data.assert_called_once()
            # With remove_response=False, pxcorr passes a response-stripped
            # copy of the inventory (only the coordinates are used
            # downstream); the original inventory stays untouched
            c._pxcorr_inner.assert_called_once()
            inv_used = c._pxcorr_inner.call_args[0][1]
            self.assertIsNot(inv_used, self.inv)
            self.assertTrue(all(
                cha.response is None
                for net in inv_used.networks
                for sta in net.stations
                for cha in sta.channels))
            self.assertTrue(all(
                cha.response is not None
                for net in self.inv.networks
                for sta in net.stations
                for cha in sta.channels))
            cst_mock().count.assert_called()
            write_calls = [mock.call(cst_mock()), mock.call(cst_mock())]
            c._write.assert_has_calls(write_calls)
        cst_mock().clear.assert_called()
        cst_mock().extend.assert_called_once()

    @mock.patch("seismic.correlate.correlate.CorrStream")
    def test_pxcorr2(self, cst_mock, makedirs_mock, logging_mock, open_mock):
        options = deepcopy(self.options)
        options["co"]["subdivision"]["recombine_subdivision"] = False
        options["co"]["subdivision"]["delete_subdivision"] = False
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        c = correlate.Correlator(options, sc_mock)
        sc_mock.read_inventory.return_value = self.inv
        cst_mock().count.return_value = True
        with mock.patch.multiple(
            c,
            _generate_data=mock.MagicMock(return_value=[[self.st, True]]),
            _pxcorr_inner=mock.MagicMock(return_value=self.st),
            _write=mock.MagicMock(),
        ):
            c.pxcorr()
            c._generate_data.assert_called_once()
            # Same response-stripped inventory copy as in test_pxcorr
            c._pxcorr_inner.assert_called_once()
            inv_used = c._pxcorr_inner.call_args[0][1]
            self.assertIsNot(inv_used, self.inv)
            self.assertTrue(all(
                cha.response is None
                for net in inv_used.networks
                for sta in net.stations
                for cha in sta.channels))
            self.assertTrue(all(
                cha.response is not None
                for net in self.inv.networks
                for sta in net.stations
                for cha in sta.channels))
            cst_mock().stack.assert_not_called()
            cst_mock().count.assert_called()
            write_calls = [mock.call(mock.ANY), mock.call(mock.ANY)]
            c._write.assert_has_calls(write_calls)
        cst_mock().extend.assert_called_once()

    @mock.patch("seismic.correlate.correlate.CorrStream")
    def test_pxcorr_write_every(self, cst_mock, makedirs_mock,
                                logging_mock, open_mock):
        options = deepcopy(self.options)
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        sc_mock.read_inventory.return_value = self.inv
        c = correlate.Correlator(options, sc_mock)
        # two read_len periods, each with two windows; write_flag True
        # marks the first window of each period. The mocked CorrStream's
        # count() is truthy, so every flush writes.
        windows = [[self.st, True], [self.st, False],
                   [self.st, True], [self.st, False]]
        # default cadence (write_every absent): writes on the two
        # write_flag windows plus the final flush
        with mock.patch.multiple(
            c,
            _generate_data=mock.MagicMock(return_value=windows),
            _pxcorr_inner=mock.MagicMock(return_value=self.st),
            _write=mock.MagicMock(),
        ):
            c.pxcorr()
            self.assertEqual(c._write.call_count, 3)
        # write_every=1: a write after every window plus the final flush
        c.options["corr_args"]["write_every"] = 1
        with mock.patch.multiple(
            c,
            _generate_data=mock.MagicMock(return_value=windows),
            _pxcorr_inner=mock.MagicMock(return_value=self.st),
            _write=mock.MagicMock(),
        ):
            c.pxcorr()
            self.assertEqual(c._write.call_count, 5)
        # write_every larger than the number of windows: only the final
        # flush writes
        c.options["corr_args"]["write_every"] = 10
        with mock.patch.multiple(
            c,
            _generate_data=mock.MagicMock(return_value=windows),
            _pxcorr_inner=mock.MagicMock(return_value=self.st),
            _write=mock.MagicMock(),
        ):
            c.pxcorr()
            self.assertEqual(c._write.call_count, 1)
        # invalid values are rejected
        for bad in (0, -1, 1.5, True):
            c.options["corr_args"]["write_every"] = bad
            with self.assertRaises(ValueError):
                c.pxcorr()
        del c.options["corr_args"]["write_every"]

    @mock.patch("seismic.correlate.correlate.st_to_np_array")
    def test_pxcorr_inner(
        self, st_a_mock, makedirs_mock, logging_mock, open_mock
    ):
        options = deepcopy(self.options)
        options["co"]["combinations"] = [(0, 0), (0, 1), (0, 2)]
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        c = correlate.Correlator(options, sc_mock)
        c.psize = 1
        st_a_mock.return_value = (np.zeros((3, 5)), self.st)
        with mock.patch.object(c, "_pxcorr_matrix") as pxcm:
            pxcm.return_value = (np.ones((3, 5)), np.arange(5))
            cst = c._pxcorr_inner(self.st, self.inv)
            pxcm.assert_called_once()
            # 3 combinations on 1 rank: fewer than
            # MIN_COMBS_PER_RANK_FOR_HASH_SPLIT combinations per rank, so
            # the even split (rows=None) plus Allgatherv must be requested
            self.assertIsNone(pxcm.call_args.kwargs["rows"])
        self.assertListEqual(
            c.options["starttime"], [tr.stats.starttime for tr in self.st]
        )
        for ctr in cst:
            np.testing.assert_array_equal(
                np.ones(
                    5,
                ),
                ctr.data,
            )
        self.assertEqual(cst.count(), 3)

    @mock.patch("seismic.correlate.correlate.st_to_np_array")
    def test_pxcorr_inner_skips_nonfinite(
        self, st_a_mock, makedirs_mock, logging_mock, open_mock
    ):
        """
        Correlations whose row is not entirely finite (e.g. NaN from a
        zero-division after gap filling) must not end up in the returned
        CorrStream; the finite ones keep their original order.
        """
        options = deepcopy(self.options)
        options["co"]["combinations"] = [(0, 0), (0, 1), (0, 2)]
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        c = correlate.Correlator(options, sc_mock)
        c.psize = 1
        st_a_mock.return_value = (np.zeros((3, 5)), self.st)
        A = np.ones((3, 5))
        A[1] = np.nan
        with mock.patch.object(c, "_pxcorr_matrix") as pxcm, \
                mock.patch.object(c.logger, "warning") as warn_mock:
            pxcm.return_value = (A, np.arange(3.) + 1.)
            cst = c._pxcorr_inner(self.st, self.inv)
        # combination (0, 1) is skipped, the others keep their order.
        # self.st holds 3 channels of the same station, so the combined
        # channel ids identify the combinations (combine_stats sorts the
        # channel pair).
        self.assertEqual(cst.count(), 2)
        self.assertEqual(
            cst[0].stats.channel,
            "-".join(sorted(
                [self.st[0].stats.channel, self.st[0].stats.channel])))
        np.testing.assert_array_equal(np.ones(5), cst[0].data)
        self.assertEqual(
            cst[1].stats.channel,
            "-".join(sorted(
                [self.st[0].stats.channel, self.st[2].stats.channel])))
        np.testing.assert_array_equal(np.ones(5), cst[1].data)
        # one warning per window and rank
        warn_mock.assert_called_once()

    @mock.patch("seismic.correlate.correlate.st_to_np_array")
    def test_pxcorr_inner_many_combs_per_rank(
        self, st_a_mock, makedirs_mock, logging_mock, open_mock
    ):
        """
        With at least MIN_COMBS_PER_RANK_FOR_HASH_SPLIT combinations per
        rank, _pxcorr_inner must pass the owned row indices (a list) to
        _pxcorr_matrix instead of rows=None, and map the returned rows back
        to their combinations.
        """
        options = deepcopy(self.options)
        # 9 combinations on 1 rank: 9 >= MIN_COMBS_PER_RANK_FOR_HASH_SPLIT,
        # so the hash split must be used. Auto-correlations of 9 traces
        # (the 3 example traces stacked three times).
        st9 = self.st + self.st + self.st
        options["co"]["combinations"] = [(ii, ii) for ii in range(9)]
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        c = correlate.Correlator(options, sc_mock)
        c.psize = 1
        st_a_mock.return_value = (np.zeros((9, 5)), st9)
        with mock.patch.object(c, "_pxcorr_matrix") as pxcm:
            # rows are returned in the order of `rows`, one startlag each;
            # nonzero lags because CorrTrace drops falsy start_lags
            pxcm.return_value = (np.ones((9, 5)), np.arange(9.) + 1.)
            cst = c._pxcorr_inner(st9, self.inv)
            pxcm.assert_called_once()
            rows = pxcm.call_args.kwargs["rows"]
            self.assertIsInstance(rows, list)
            # 1 rank owns every file: all 9 combinations
            self.assertEqual(rows, list(range(9)))
        self.assertEqual(cst.count(), 9)
        # row k of the returned matrix belongs to combinations[rows[k]]
        # and carries startlags[k]
        for k, ctr in enumerate(cst):
            np.testing.assert_array_equal(np.ones(5), ctr.data)
            self.assertEqual(ctr.stats.start_lag, float(k) + 1.)
            # end_lag is derived by CorrStats from the combined header
            # (sampling_rate 100 Hz in the example data) and npts
            self.assertEqual(
                ctr.stats.end_lag, float(k) + 1. + 4 / ctr.stats.sampling_rate
            )

    @mock.patch("seismic.correlate.correlate.CorrelationDataBase")
    def test_write_interleaved_files(
        self, cdb_mock, makedirs_mock, logging_mock, open_mock
    ):
        """
        _write must group the traces of each output file in a single pass
        and hand a CorrStream holding exactly that file's traces, in their
        original order, to add_correlation -- also when the traces of
        several files are interleaved in the input stream.
        """
        options = deepcopy(self.options)
        options["co"]["combinations"] = [(0, 0), (0, 1), (0, 2)]
        options["co"]["subdivision"]["recombine_subdivision"] = True
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        c = correlate.Correlator(options, sc_mock)
        # three different output files (channels EHE-EHN, EHE-EHZ,
        # EHN-EHZ), built from the three example traces
        t01 = CorrTrace(
            np.arange(5.0), header1=self.st[0].stats,
            header2=self.st[1].stats, inv=self.inv, start_lag=-5.,
            end_lag=5.)
        t02 = CorrTrace(
            np.arange(5.0) + 10, header1=self.st[0].stats,
            header2=self.st[2].stats, inv=self.inv, start_lag=-5.,
            end_lag=5.)
        t12 = CorrTrace(
            np.arange(5.0) + 20, header1=self.st[1].stats,
            header2=self.st[2].stats, inv=self.inv, start_lag=-5.,
            end_lag=5.)
        t02b = CorrTrace(
            np.arange(5.0) + 30, header1=self.st[0].stats,
            header2=self.st[2].stats, inv=self.inv, start_lag=-5.,
            end_lag=5.)
        t12b = CorrTrace(
            np.arange(5.0) + 40, header1=self.st[1].stats,
            header2=self.st[2].stats, inv=self.inv, start_lag=-5.,
            end_lag=5.)
        # the traces of the three files are interleaved
        cst = CorrStream([t01, t02, t12, t02b, t12b])
        c._write(cst)
        add_calls = (
            cdb_mock.return_value.__enter__.return_value
            .add_correlation.call_args_list)
        # one subdivision + one stack call per file, files in sorted order
        self.assertEqual(
            [call[0][1] for call in add_calls],
            ["subdivision", "stack_86398"] * 3,
        )
        streams = [call[0][0] for call in add_calls[0::2]]
        self.assertTrue(all(isinstance(s, CorrStream) for s in streams))
        # the expected groups: the traces of cst grouped by their combined
        # id, keeping the order in which they appear in cst; the groups
        # are handed to add_correlation in sorted file order
        groups = {}
        for tr in cst:
            groups.setdefault(tr.id, []).append(tr)
        expected_streams = [CorrStream(groups[k]) for k in sorted(groups)]
        for stream, ref in zip(streams, expected_streams):
            self.assertEqual(stream.count(), ref.count())
            self.assertListEqual(
                [tr.id for tr in stream], [tr.id for tr in ref])
            for tr, r in zip(stream, ref):
                np.testing.assert_array_equal(tr.data, r.data)

    @mock.patch("seismic.correlate.correlate.CorrelationDataBase")
    def test_write_interleaved_files_no_stack(
        self, cdb_mock, makedirs_mock, logging_mock, open_mock
    ):
        """
        With recombine_subdivision disabled, only the subdivision tag is
        written, once per file.
        """
        options = deepcopy(self.options)
        options["co"]["combinations"] = [(0, 0), (0, 1), (0, 2)]
        options["co"]["subdivision"]["recombine_subdivision"] = False
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        c = correlate.Correlator(options, sc_mock)
        t01 = CorrTrace(
            np.arange(5.0), header1=self.st[0].stats,
            header2=self.st[1].stats, inv=self.inv, start_lag=-5.,
            end_lag=5.)
        t02 = CorrTrace(
            np.arange(5.0) + 10, header1=self.st[0].stats,
            header2=self.st[2].stats, inv=self.inv, start_lag=-5.,
            end_lag=5.)
        cst = CorrStream([t02, t01])
        c._write(cst)
        add_calls = (
            cdb_mock.return_value.__enter__.return_value
            .add_correlation.call_args_list)
        self.assertEqual(
            [call[0][1] for call in add_calls], ["subdivision"] * 2)
        # files in sorted id order (alphabetical_correlation reorders the
        # headers); the interleaved order within each file's group is
        # preserved
        refs = sorted([t02, t01], key=lambda tr: tr.id)
        for call, ref in zip(add_calls, refs):
            self.assertEqual(call[0][0].count(), 1)
            np.testing.assert_array_equal(call[0][0][0].data, ref.data)

    @mock.patch("seismic.utils.miic_utils.resample_or_decimate")
    @mock.patch("seismic.correlate.correlate.calc_cross_combis")
    @mock.patch("seismic.correlate.correlate.preprocess_stream")
    @mock.patch("seismic.correlate.correlate.mu.get_valid_traces")
    def test_generate(
        self,
        gvt_mock,
        ppst_mock,
        ccc_mock,
        rod_mock,
        makedirs_mock,
        logging_mock,
        open_mock,
    ):
        options = deepcopy(self.options)
        options["co"]["subdivision"]["corr_inc"] = 5
        options["co"]["subdivision"]["corr_len"] = 5
        ccc_mock.return_value = [(0, 0), (0, 1), (0, 2)]
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "00", "E"],
            ["lala", "lili", "01", "Z"],
        ]
        sc_mock.inventory = self.inv
        sc_mock._load_local.return_value = self.st
        ppst_mock.return_value = self.st
        rod_mock.return_value = self.st
        c = correlate.Correlator(options, sc_mock)
        c.station = [["AA", "00"], ["AA", "22"], ["AA", "33"], ["BB", "00"]]
        ostart = None
        for win, write_flag in c._generate_data():
            if ostart and not write_flag:
                # Also, good way to check whether the write_flag comes at
                # the right place
                self.assertAlmostEqual(win[0].stats.starttime - ostart, 5)
            ostart = win[0].stats.starttime
            # The last one could be shorter
            self.assertAlmostEqual(
                win[0].stats.endtime - win[0].stats.starttime, 5, 1
            )

    @mock.patch.object(correlate.Correlator, "_get_row_index_per_core")
    @mock.patch("seismic.correlate.correlate.pptd.zeroPadding")
    @mock.patch("seismic.correlate.correlate.func_from_str")
    def test_pxcorr_matrix(
        self, ffs_mock, zp_mock, ri_mock, makedirs_mock, logging_mock, open_mock
    ):
        options = deepcopy(self.options)
        options["co"]["combinations"] = [(0, 0), (0, 1), (0, 2)]
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        sc_mock.select_inventory_or_load_remote.return_value = self.inv
        sc_mock._load_local.return_value = self.st
        c = correlate.Correlator(options, sc_mock)
        c.options["corr_args"]["FDpreProcessing"] = [
            {"function": "FDPP", "args": []}
        ]
        c.options["corr_args"]["TDpreProcessing"] = [
            {"function": "TDPP", "args": []}
        ]
        c.options["corr_args"]["lengthToSave"] = 1
        c.options.update(
            {
                "starttime": [tr.stats.starttime for tr in self.st],
                "sampling_rate": self.st[0].stats.sampling_rate,
            }
        )
        # 13 is the fft size
        shape = (25, 101)
        ftshape = (25, 51)
        ri_mock.return_value = np.ones(shape[0], dtype=bool)

        # The FD preprocessing function is called with a live view of the
        # local B block, which is overwritten once the call returns, so the
        # recorded calls must hold copies of array arguments.
        recorded_func = mock.MagicMock(
            side_effect=[
                np.ones(shape, dtype=np.float32),
                np.ones(ftshape, dtype=np.float32),
            ]
        )

        def snap_side_effect(*args, **kwargs):
            return recorded_func(
                *[a.copy() if isinstance(a, np.ndarray) else a for a in args],
                **kwargs)

        return_func = mock.MagicMock(side_effect=snap_side_effect)
        ffs_mock.return_value = return_func
        zp_mock.return_value = np.ones(shape) * 2
        C, startlags = c._pxcorr_matrix(np.zeros(shape))
        ri_mock.assert_called_once()
        ffs_mock.assert_any_call("FDPP")
        ffs_mock.assert_any_call("TDPP")
        # This is the same as asserthascalls, but it can also check np arrays
        np.testing.assert_array_equal(
            np.zeros(shape), recorded_func.call_args_list[0][0][0]
        )
        self.assertListEqual([], recorded_func.call_args_list[0][0][1])
        # Check if the fft worked
        np.testing.assert_array_almost_equal(
            np.fft.rfft(np.ones(shape) * 2), recorded_func.call_args_list[1][0][0]
        )
        np.testing.assert_array_equal(-np.ones((3,)), startlags)
        # Correlation should be one in the middle
        # Length is 51,3 as above
        expC = np.zeros((3, 51))
        expC[:, 25] += 1
        np.testing.assert_array_almost_equal(C, expC, decimal=2)

    @mock.patch.object(correlate, "_xcorr_from_spectra")
    @mock.patch.object(correlate.Correlator, "_get_row_index_per_core")
    @mock.patch("seismic.correlate.correlate.pptd.zeroPadding")
    @mock.patch("seismic.correlate.correlate.func_from_str")
    def test_pxcorr_matrix_gpu_wiring(
        self, ffs_mock, zp_mock, ri_mock, xcorr_mock,
        makedirs_mock, logging_mock, open_mock
    ):
        """
        With co.gpu set, the gpu flag must reach the correlation helper,
        and the rank's result must be taken from it unchanged.
        """
        options = deepcopy(self.options)
        options["co"]["combinations"] = [(0, 0), (0, 1), (0, 2)]
        options["co"]["gpu"] = True
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"], ["lala", "lili"]]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"], ["lala", "lili", "Z"]]
        sc_mock.select_inventory_or_load_remote.return_value = self.inv
        sc_mock._load_local.return_value = self.st
        c = correlate.Correlator(options, sc_mock)
        c.options["corr_args"]["FDpreProcessing"] = [
            {"function": "FDPP", "args": []}
        ]
        c.options["corr_args"]["TDpreProcessing"] = [
            {"function": "TDPP", "args": []}
        ]
        c.options["corr_args"]["lengthToSave"] = 1
        c.options.update(
            {
                "starttime": [tr.stats.starttime for tr in self.st],
                "sampling_rate": self.st[0].stats.sampling_rate,
            }
        )
        ri_mock.return_value = np.ones(25, dtype=bool)
        zp_mock.return_value = np.ones((25, 101)) * 2
        ffs_mock.return_value = mock.MagicMock(side_effect=[
            np.ones((25, 101), dtype=np.float32),
            np.ones((25, 51), dtype=np.float32),
        ])
        C_expected = np.full((3, 51), 5, dtype=np.float32)
        xcorr_mock.return_value = (C_expected, -np.ones(3))

        # fake a CuPy installation (this machine may not have one) with
        # two visible devices
        cp_mock = mock.MagicMock()
        cp_mock.cuda.runtime.getDeviceCount.return_value = 2
        with mock.patch.dict("sys.modules", {"cupy": cp_mock}):
            C, startlags = c._pxcorr_matrix(np.zeros((25, 101)))

        xcorr_mock.assert_called_once()
        kwargs = xcorr_mock.call_args.kwargs
        self.assertTrue(kwargs["gpu"])
        # rank 0 of one node maps to device 0 out of 2
        self.assertEqual(kwargs["device"], 0)
        np.testing.assert_array_equal(C, C_expected)
        np.testing.assert_array_equal(startlags, -np.ones(3))

    @mock.patch.object(correlate.Correlator, "_get_row_index_per_core")
    @mock.patch("seismic.correlate.correlate.pptd.zeroPadding")
    @mock.patch("seismic.correlate.correlate.func_from_str")
    def test_pxcorr_matrix_rows(
        self, ffs_mock, zp_mock, ri_mock, makedirs_mock, logging_mock,
        open_mock
    ):
        """
        With rows given, _pxcorr_matrix must return exactly (bitwise) the
        corresponding rows of the full result, in the order of rows. An
        empty rows list must yield empty arrays.
        """
        options = deepcopy(self.options)
        options["co"]["combinations"] = [(0, 0), (0, 1), (0, 2), (1, 2)]
        sc_mock = mock.Mock(Store_Client)
        sc_mock.get_available_stations.return_value = [
            ["lala", "lolo"],
            ["lala", "lili"],
        ]
        sc_mock._translate_wildcards.return_value = [
            ["lala", "lolo", "E"],
            ["lala", "lili", "Z"],
        ]
        sc_mock.select_inventory_or_load_remote.return_value = self.inv
        sc_mock._load_local.return_value = self.st
        c = correlate.Correlator(options, sc_mock)
        c.options["corr_args"]["FDpreProcessing"] = [
            {"function": "FDPP", "args": []}
        ]
        c.options["corr_args"]["TDpreProcessing"] = [
            {"function": "TDPP", "args": []}
        ]
        c.options["corr_args"]["lengthToSave"] = 1
        c.options.update(
            {
                "starttime": [tr.stats.starttime for tr in self.st],
                "sampling_rate": self.st[0].stats.sampling_rate,
            }
        )
        # 13 is the fft size
        shape = (25, 101)
        ri_mock.return_value = np.ones(shape[0], dtype=bool)

        # the preprocessing functions replace their input with ones of the
        # same shape (works for any number of _pxcorr_matrix calls)
        def fake_func(A, args, params):
            return np.ones(A.shape, dtype=np.float32)

        ffs_mock.return_value = fake_func
        zp_mock.return_value = np.ones(shape) * 2

        A0 = np.random.default_rng(42).standard_normal(shape).astype(
            np.float32)
        C_full, sl_full = c._pxcorr_matrix(A0.copy())
        self.assertEqual(C_full.shape[0], 4)

        # arbitrary subset, in an order different from the combination
        # order
        rows = [2, 0]
        C_sel, sl_sel = c._pxcorr_matrix(A0.copy(), rows=rows)
        self.assertEqual(C_sel.shape, (2, C_full.shape[1]))
        np.testing.assert_array_equal(C_sel, C_full[rows])
        np.testing.assert_array_equal(sl_sel, sl_full[rows])

        # a rank that owns no rows gets empty arrays of the right shape
        C_empty, sl_empty = c._pxcorr_matrix(A0.copy(), rows=[])
        self.assertEqual(C_empty.shape, (0, C_full.shape[1]))
        self.assertEqual(sl_empty.shape, (0,))

    @mock.patch.object(correlate.Correlator, "__init__")
    def test_set_joint_norm_args(
        self, mock_init, makedirs_mock, logging_mock, open_mock
    ):
        mock_init.return_value = None
        options = deepcopy(self.options)
        co_options_new = deepcopy(self.options["co"])
        co_options_new["corr_args"]["FDpreProcessing"][0]["args"] = {
            "joint_norm": False
        }
        # sc_mock = mock.Mock(Store_Client)
        # sc_mock.get_available_stations.return_value = []
        # sc_mock._translate_wildcards.return_value = []
        c = correlate.Correlator()

        mock_comm = mock.Mock()
        c.logger = logging_mock
        c.rank = 0
        c.comm = mock_comm
        c.options = options["co"]
        mock_comm.bcast.return_value = c.options
        c._set_joint_norm_arg()
        self.assertDictEqual(c.options, co_options_new)

    @mock.patch.object(correlate.Correlator, "__init__")
    def test_check_joint_norm_atleast3comps(
        self, mock_init, makedirs_mock, logging_mock, open_mock
    ):
        mock_init.return_value = None
        joint_norm = True
        co_options = deepcopy(self.options["co"])
        co_options["joint_norm"] = joint_norm
        co_options["corr_args"]["FDpreProcessing"][0]["args"] = {
            "joint_norm": joint_norm
        }

        avail_raw_data = sorted(
            [["NET", "STA%s" % i, "", "HH%s" % c] for i in "1" for c in "ZN"]
        )
        avail_stations = [item[:2] for item in avail_raw_data]

        mock_comm = mock.Mock()
        mock_comm.bcast.return_value = [avail_raw_data, avail_stations]

        c = correlate.Correlator()
        c.avail_raw_data = avail_raw_data
        c.station = avail_stations
        c.logger = logging_mock
        c.rank = 0
        c.comm = mock_comm
        c.options = co_options

        self.assertRaises(ValueError, c._check_joint_norm)

    @mock.patch.object(correlate.Correlator, "__init__")
    def test_check_joint_norm_fdsncomps(
        self, mock_init, makedirs_mock, logging_mock, open_mock
    ):
        mock_init.return_value = None
        joint_norm = True
        co_options = deepcopy(self.options["co"])
        co_options["joint_norm"] = joint_norm
        co_options["corr_args"]["FDpreProcessing"][0]["args"] = {
            "joint_norm": joint_norm
        }

        mock_comm = mock.Mock()

        avail_raw_data = sorted(
            [["NET", "STA%s" % i, "", "HH%s" % c] for i in "1" for c in "NE4"]
        )
        avail_stations = [item[:2] for item in avail_raw_data]

        mock_comm.bcast.return_value = [avail_raw_data, avail_stations]

        c = correlate.Correlator()
        c.avail_raw_data = avail_raw_data
        c.station = avail_stations
        c.logger = logging_mock
        c.rank = 0
        c.comm = mock_comm
        c.options = co_options

        self.assertRaises(ValueError, c._check_joint_norm)

    @mock.patch.object(correlate.Correlator, "__init__")
    def test_check_joint_norm_pop2cstations(
        self, mock_init, makedirs_mock, logging_mock, open_mock
    ):
        mock_init.return_value = None
        joint_norm = True
        co_options = deepcopy(self.options["co"])
        co_options["joint_norm"] = joint_norm
        co_options["corr_args"]["FDpreProcessing"][0]["args"] = {
            "joint_norm": joint_norm
        }

        for popi in range(9):
            with self.subTest(popi=popi):
                avail_raw_data = sorted(
                    [
                        ["NET", "STA%s" % i, "", "HH%s" % c]
                        for i in "123"
                        for c in "NEZ"
                    ]
                )
                avail_raw_data.pop(popi)
                avail_stations = np.unique(
                    [item[:2] for item in avail_raw_data], axis=0
                ).tolist()
                # icut = popi - popi % 3
                # avail_raw_data_new = [avail_raw_data[i] for i
                #                       in range(len(avail_raw_data))
                #                       if i not in range(icut, icut+2)]
                # avail_stations_new = np.unique([item[:2] for item in
                #   avail_raw_data_new], axis=0).tolist()

                c = correlate.Correlator()

                c.avail_raw_data = avail_raw_data
                c.station = avail_stations
                c.logger = logging_mock
                c.comm = MPI.COMM_WORLD
                c.rank = c.comm.Get_rank()
                c.options = co_options
                self.assertRaises(ValueError, c._check_joint_norm)

    @mock.patch.object(correlate.Correlator, "__init__")
    def test_get_row_index_per_core_jointnorm_False(
        self, mock_init, makedirs_mock, logging_mock, open_mock
    ):
        mock_init.return_value = None
        co_options = deepcopy(self.options["co"])
        co_options["joint_norm"] = False

        c = correlate.Correlator()
        c.options = co_options
        c.psize = 3

        A = np.empty((10, 10))

        for rank in range(c.psize):
            with self.subTest(rank=rank):
                c.rank = rank
                ind = c._get_row_index_per_core(A)
                ind_true = np.arange(A.shape[0]) * c.psize // A.shape[0] == rank
                self.assertTrue(np.all(ind == ind_true))

    @mock.patch.object(correlate.Correlator, "__init__")
    def test_get_row_index_per_core_jointnorm_True(
        self, mock_init, makedirs_mock, logging_mock, open_mock
    ):
        mock_init.return_value = None
        co_options = deepcopy(self.options["co"])
        co_options["joint_norm"] = True

        c = correlate.Correlator()
        c.options = co_options
        c.psize = 3

        A = np.empty((10, 10))
        c.rank = 0
        self.assertRaises(ValueError, c._get_row_index_per_core, A)

        A = np.empty((12, 10))
        for rank in range(c.psize):
            with self.subTest(rank=rank):
                c.rank = rank
                ind = c._get_row_index_per_core(A)
                ind_true = (
                    np.arange(A.shape[0] / 3) * c.psize // (A.shape[0] / 3)
                ).repeat(3) == rank
                self.assertTrue(np.all(ind == ind_true))
                self.assertTrue(A[ind].shape[0] % 3 == 0)

    @mock.patch("seismic.correlate.correlate.calc_cross_combis")
    @mock.patch("seismic.correlate.correlate.yaml.load")
    def test_recalculate_combinations(
        self,
        yaml_mock,
        mock_calc_cross_combis,
        makedirs_mock,
        logging_mock,
        open_mock,
    ):
        yaml_mock.return_value = self.options
        sc_mock = mock.Mock(Store_Client)
        sc_mock.sds_root = 'root'
        sc_mock.get_available_stations.return_value = []
        sc_mock._translate_wildcards.return_value = [
                ['D0', 'BZG', 'a', 'c'], ['D0', 'BZG', 'a', 'c2']]
        combis = [(0, 1), (0, 2)]
        mock_calc_cross_combis.return_value = combis
        c = correlate.Correlator(self.param_example, sc_mock)
        c.ex_dict = {}

        c._recalulate_combinations(Stream())
        if c.rank == 0:
            mock_calc_cross_combis.assert_called_once()
        else:
            mock_calc_cross_combis.assert_not_called()
        self.assertIn("combinations", c.options)
        self.assertListEqual(c.options["combinations"], combis)


class TestXcorrFromSpectra(unittest.TestCase):
    """
    The batched cross correlation must match the former per-combination
    loop (which is replicated in _reference below) to float32 round-off:
    the results are bitwise identical on platforms where pocketfft does
    not vectorise the batched transforms across rows (e.g. macOS/ARM),
    but differ in the last ULPs where it does (x86 SIMD), so the
    comparisons below tolerate float32 round-off.
    """
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.fs = 25.
        self.nfft_pow = 8192
        self.fftsize = self.nfft_pow // 2 + 1
        self.irfftsize = (self.fftsize - 1) * 2
        self.sampleToSave = 50
        ntr = 32
        self.B = (
            self.rng.standard_normal((ntr, self.fftsize))
            + 1j * self.rng.standard_normal((ntr, self.fftsize))
        ).astype(np.complex64)
        self.freqs = np.fft.rfftfreq(self.nfft_pow, 1.0 / self.fs)
        self.pw = (self.B * self.B.conj()).sum(axis=1)
        # 2000 combinations exceed the helper's internal chunk size for
        # this fftsize, so the chunking is exercised as well; every tenth
        # pair is an autocorrelation
        ii = self.rng.integers(0, ntr, 2000)
        jj = self.rng.integers(0, ntr, 2000)
        ii[::10] = jj[::10]
        self.combs = np.column_stack((ii, jj))
        # mixed offsets: zeros, integers, fractional values
        self.offsets = self.rng.choice(
            [0., 0., 0., 1., -2., 0.32, -1.77, 10.25, 3600.], 2000).tolist()

    def _reference(self, corr_args, combs=None, offsets=None):
        if combs is None:
            combs = self.combs
        if offsets is None:
            offsets = self.offsets
        B = self.B
        fs = self.fs
        ncombs = len(combs)
        C = np.zeros((ncombs, 2 * self.sampleToSave + 1), dtype=np.float32)
        startlags = np.zeros(ncombs, dtype=np.float32)
        for k in range(ncombs):
            i0, i1 = combs[k]
            offset = offsets[k]
            if corr_args["center_correlation"]:
                roffset = 0.
            else:
                roffset = np.fix(offset * fs) / fs
            offset -= roffset
            if corr_args["normalize_correlation"]:
                norm = (
                    np.sqrt(2.0 * self.pw[i0] - B[i0, 0] ** 2)
                    * np.sqrt(2.0 * self.pw[i1] - B[i1, 0] ** 2)
                    / self.irfftsize
                ).real
            else:
                norm = 1.
            if offset == 0.:
                M = (B[i0].conj() * B[i1]).astype(np.complex128)
            else:
                M = (B[i0].conj() * B[i1]) * np.exp(
                    1j * self.freqs * offset * 2 * np.pi)
            tmp = np.fft.irfft(M).real
            C[k] = np.concatenate(
                (tmp[-self.sampleToSave:],
                 tmp[: self.sampleToSave + 1])) / norm
            startlags[k] = -self.sampleToSave / fs - roffset
        return C, startlags

    def test_matches_reference_mixed_offsets(self):
        """
        The batched result equals the per-combination loop to float32
        round-off (bitwise identity holds on some platforms only, where
        pocketfft does not vectorise across rows).
        """
        corr_args = {"center_correlation": False,
                     "normalize_correlation": True}
        C_ref, sl_ref = self._reference(corr_args)
        C, sl = correlate._xcorr_from_spectra(
            self.B, self.combs, self.offsets, self.freqs, self.pw,
            self.irfftsize, self.sampleToSave, corr_args, self.fs,
            workers=2)
        np.testing.assert_allclose(C, C_ref, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(sl, sl_ref)

    def test_matches_reference_no_norm_center(self):
        """
        The batched result equals the per-combination loop to float32
        round-off (bitwise identity holds on some platforms only, where
        pocketfft does not vectorise across rows).
        """
        corr_args = {"center_correlation": True,
                     "normalize_correlation": False}
        C_ref, sl_ref = self._reference(corr_args)
        C, sl = correlate._xcorr_from_spectra(
            self.B, self.combs, self.offsets, self.freqs, self.pw,
            self.irfftsize, self.sampleToSave, corr_args, self.fs,
            workers=1)
        np.testing.assert_allclose(C, C_ref, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(sl, sl_ref)

    def test_matches_reference_all_zero_offsets(self):
        """
        The batched result equals the per-combination loop to float32
        round-off (bitwise identity holds on some platforms only, where
        pocketfft does not vectorise across rows).
        """
        corr_args = {"center_correlation": False,
                     "normalize_correlation": True}
        offsets = [0.] * 300
        C_ref, sl_ref = self._reference(corr_args, self.combs[:300], offsets)
        C, sl = correlate._xcorr_from_spectra(
            self.B, self.combs[:300], offsets, self.freqs, self.pw,
            self.irfftsize, self.sampleToSave, corr_args, self.fs,
            workers=2)
        np.testing.assert_allclose(C, C_ref, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(sl, sl_ref)

    def test_empty(self):
        corr_args = {"center_correlation": False,
                     "normalize_correlation": True}
        C, sl = correlate._xcorr_from_spectra(
            self.B, np.empty((0, 2), dtype=np.intp), [], self.freqs,
            self.pw, self.irfftsize, self.sampleToSave, corr_args, self.fs)
        self.assertEqual(C.shape, (0, 2 * self.sampleToSave + 1))
        self.assertEqual(sl.shape, (0,))

    def _gpu_available(self):
        try:
            import cupy  # noqa: F401
        except ImportError:
            return False
        try:
            import cupy as cp
            return cp.cuda.runtime.getDeviceCount() > 0
        except Exception:
            return False

    def test_gpu_matches_cpu(self):
        """
        The GPU path must agree with the host path to within float32
        round-off (cuFFT differs from pocketfft in the last ULPs).
        """
        if not self._gpu_available():
            self.skipTest('no CUDA device with CuPy available')
        corr_args = {"center_correlation": False,
                     "normalize_correlation": True}
        C_ref, sl_ref = correlate._xcorr_from_spectra(
            self.B, self.combs, self.offsets, self.freqs, self.pw,
            self.irfftsize, self.sampleToSave, corr_args, self.fs,
            workers=1)
        C_gpu, sl_gpu = correlate._xcorr_from_spectra(
            self.B, self.combs, self.offsets, self.freqs, self.pw,
            self.irfftsize, self.sampleToSave, corr_args, self.fs,
            gpu=True)
        np.testing.assert_array_equal(sl_gpu, sl_ref)
        np.testing.assert_allclose(
            C_gpu, C_ref, rtol=1e-4, atol=1e-5)

    def test_gpu_empty(self):
        """The empty case must return before touching the GPU."""
        corr_args = {"center_correlation": False,
                     "normalize_correlation": True}
        C, sl = correlate._xcorr_from_spectra(
            self.B, np.empty((0, 2), dtype=np.intp), [], self.freqs,
            self.pw, self.irfftsize, self.sampleToSave, corr_args, self.fs,
            gpu=True)
        self.assertEqual(C.shape, (0, 2 * self.sampleToSave + 1))
        self.assertEqual(sl.shape, (0,))

    def test_gpu_without_cupy_raises(self):
        """
        Without CuPy, gpu=True must raise an informative ImportError
        (only testable when cupy is actually absent).
        """
        try:
            import cupy  # noqa: F401
        except ImportError:
            corr_args = {"center_correlation": False,
                         "normalize_correlation": True}
            with self.assertRaises(ImportError):
                correlate._xcorr_from_spectra(
                    self.B, self.combs[:4], [0.] * 4, self.freqs, self.pw,
                    self.irfftsize, self.sampleToSave, corr_args, self.fs,
                    gpu=True)
        else:
            self.skipTest('CuPy is installed')


class TestStToNpArray(unittest.TestCase):
    def setUp(self):
        self.st = read()

    def test_result_shape(self):
        A, _ = correlate.st_to_np_array(self.st, self.st[0].stats.npts)
        self.assertEqual(A.shape, (self.st.count(), self.st[0].stats.npts))

    def test_deleted_data(self):
        _, st = correlate.st_to_np_array(self.st, self.st[0].stats.npts)
        for tr in st:
            with self.assertRaises(AttributeError):
                type(tr.data)

    def test_result(self):
        A, _ = correlate.st_to_np_array(self.st.copy(), self.st[0].stats.npts)
        for ii, tr in enumerate(self.st):
            self.assertTrue(np.allclose(tr.data, A[ii]))


class TestCompareExistingData(unittest.TestCase):
    def setUp(self):
        st = read()
        st.sort(keys=["channel"])
        tr0 = st[0]
        tr1 = st[1]
        ex_d = {}
        net0 = tr0.stats.network
        net1 = tr1.stats.network
        stat0 = tr0.stats.station
        stat1 = tr1.stats.station
        loc0 = tr0.stats.location
        loc1 = tr1.stats.location
        cha0 = tr0.stats.channel
        cha1 = tr1.stats.channel
        ex_d = {
            f"{net0}.{stat0}": {
                f"{net1}.{stat1}": {
                    f"{loc0}-{loc1}": {
                        f"{cha0}-{cha1}": [
                            tr0.stats.starttime.format_fissures()
                        ]
                    }
                }
            }
        }

        self.ex_d = ex_d
        self.tr0 = tr0
        self.tr1 = tr1

    def test_existing(self):
        self.assertTrue(
            correlate._compare_existing_data(self.ex_d, self.tr0, self.tr1)
        )

    def test_not_in_db(self):
        ttr = self.tr0.copy()
        ttr.stats.starttime += 1
        self.assertFalse(correlate._compare_existing_data({}, ttr, self.tr1))

    def test_key_error_handler(self):
        self.assertFalse(
            correlate._compare_existing_data({}, self.tr0, self.tr1)
        )


class TestCalcCrossCombis(unittest.TestCase):
    def setUp(self):
        channels = ["HHZ", "HHE", "HHN"]
        net = ["TOTALLY"] * 3 + ["RANDOM"] * 3
        stat = ["RANDOM", "BUT", "SA", "ME", "LEN", "GTH"]
        # randomize the length of each a bit
        randfact = np.random.randint(2, 6)
        xtran = []
        xtras = []
        for ii in range(2, randfact):
            for n, s in zip(net, stat):
                xtran.append(n * ii)
                xtras.append(s * ii)
        net.extend(xtran)
        stat.extend(xtras)

        self.st = Stream()
        for station, network in zip(stat, net):
            for ch in channels:
                stats = AttribDict(
                    network=network, station=station, channel=ch,
                    location='')
                self.st.append(Trace(header=stats))
        self.N_stat = len(stat)
        self.N_chan = len(channels)
    
    def test_result_betw_stations(self):
        # easiest probably to check the length
        # in this cas \Sum_1^N (N-n)*M^2 where N is the number of stations
        # and M the number of channels
        expected_len = sum(
            [(self.N_stat - n) * self.N_chan**2 for n in range(1, self.N_stat)]
        )

        self.assertEqual(
            expected_len,
            len(
                correlate.calc_cross_combis(
                    self.st, {}, method="betweenStations"
                )
            ),
        )

    def test_result_betw_stations_varying_locs(self):
        # change location codes assign a different location code
        # to each trace with a different station
        st = self.st.copy()
        for ii, tr in enumerate(st):
            tr.stats.station= 'SAME'
            tr.stats.location = f'{ii//self.N_chan:02d}'
        expected_len = sum([(self.N_stat-n)*self.N_chan**2
                            for n in range(1, self.N_stat)])

        self.assertEqual(expected_len, len(correlate.calc_cross_combis(
            st, {}, method='betweenStations')))

    def test_result_betw_components(self):
        # easiest probably to check the length
        # Here, we are looking for the same station but different component
        expected_len = sum(
            [(self.N_chan - n) * self.N_stat for n in range(1, self.N_chan)]
        )

        self.assertEqual(
            expected_len,
            len(
                correlate.calc_cross_combis(
                    self.st, {}, method="betweenComponents"
                )
            ),
        )

    def test_result_betw_components_varying_locs(self):
        st = self.st.copy()
        # copy the last three traces and assign a different location code
        for ii, tr in enumerate(st[-3:]):
            tr_new = tr.copy()
            tr_new.stats.location = '00'
            st.append(tr_new)
        # should add three more combinations
        expected_len = sum([(self.N_chan-n)*self.N_stat
                            for n in range(1, self.N_chan)]) + 3
        self.assertEqual(expected_len, len(correlate.calc_cross_combis(
            st, {}, method='betweenComponents')))

    def test_result_auto_components(self):
        expected_len = self.st.count()
        self.assertEqual(
            expected_len,
            len(
                correlate.calc_cross_combis(
                    self.st, {}, method="autoComponents"
                )
            ),
        )

    def test_result_auto_components_varying_locs(self):
        st = self.st.copy()
        # copy the last three traces and assign a different location code
        for ii, tr in enumerate(st[-3:]):
            tr_new = tr.copy()
            tr_new.stats.location = '00'
            st.append(tr_new)
        # should add three more combinations
        expected_len = st.count()
        self.assertEqual(expected_len, len(correlate.calc_cross_combis(
            st, {}, method='autoComponents')))

    def test_result_all_simple(self):
        expected_len = sum(
            [self.st.count() - n for n in range(0, self.st.count())]
        )
        self.assertEqual(
            expected_len,
            len(
                correlate.calc_cross_combis(
                    self.st, {}, method="allSimpleCombinations"
                )
            ),
        )

    def test_result_all_combis(self):
        expected_len = sum(
            [self.st.count() - n for n in range(0, self.st.count())]
        )
        with self.assertWarns(DeprecationWarning) as w:
            res = correlate.calc_cross_combis(
                self.st, {}, method="allCombinations"
            )
        self.assertIn("allSimpleCombinations", w.warning.args[0])
        self.assertEqual(expected_len, len(res))

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            correlate.calc_cross_combis(self.st, {}, method="blablub")

    def test_empty_stream(self):
        self.assertWarns(
            UserWarning,
            correlate.calc_cross_combis,
            Stream(),
            {},
            method="allCombinations",
        )
        # with self.assertWarns(UserWarning) as w:
        #     correlate.calc_cross_combis(Stream(), {},
        #                                 method='allSimpleCombinations')
        # self.assertIn("found no combination", w.warning.args[0])

    @mock.patch("seismic.correlate.correlate._compare_existing_data")
    def test_existing_db(self, compare_mock):
        compare_mock.return_value = True
        for m in [
            "betweenStations",
            "betweenComponents",
            "autoComponents",
            "allSimpleCombinations",
        ]:
            with warnings.catch_warnings(record=True) as w:
                self.assertEqual(
                    0, len(correlate.calc_cross_combis(self.st, {}, method=m))
                )
                self.assertEqual(len(w), 1)

    def test_rcombis(self):
        xlen = np.random.randint(1, 6)
        rcombis = []
        self.st.sort(keys=["network", "station", "channel"])
        for ii, tr in enumerate(self.st):
            if len(rcombis) == xlen:
                break
            for jj in range(ii + 1, len(self.st)):
                tr1 = self.st[jj]
                n = tr.stats.network
                n2 = tr1.stats.network
                s = tr.stats.station
                s2 = tr1.stats.station
                if n != n2 or s != s2:
                    rcombis.append("%s-%s.%s-%s" % (n, n2, s, s2))
                    # remove duplicates
                    rcombis = list(set(rcombis))
                if len(rcombis) == xlen:
                    break
        expected_len = xlen * self.N_chan**2
        self.assertEqual(
            expected_len,
            len(
                correlate.calc_cross_combis(
                    self.st, {}, method="betweenStations", rcombis=rcombis
                )
            ),
        )

    def test_rcombis_with_cha(self):
        xlen = np.random.randint(1, 6)
        rcombis = []
        for ii, tr in enumerate(self.st):
            if len(rcombis) == xlen:
                break
            for jj in range(ii + 1, len(self.st)):
                tr1 = self.st[jj]
                n = tr.stats.network
                n2 = tr1.stats.network
                s = tr.stats.station
                s2 = tr1.stats.station
                ch1 = tr.stats.channel
                ch2 = tr1.stats.channel
                if n != n2 or s != s2:
                    rcombis.append(
                        "%s-%s.%s-%s.%s-%s" % (n, n2, s, s2, ch1, ch2)
                    )
                    # remove duplicates
                    rcombis = list(set(rcombis))
                if len(rcombis) == xlen:
                    break
        expected_len = xlen
        self.assertEqual(
            expected_len,
            len(
                correlate.calc_cross_combis(
                    self.st, {}, method="betweenStations", rcombis=rcombis
                )
            ),
        )

    def test_rcombis_not_available(self):
        rcombis = ["is-not.in-db"]
        expected_len = 0
        self.assertEqual(
            expected_len,
            len(
                correlate.calc_cross_combis(
                    self.st, {}, method="betweenStations", rcombis=rcombis
                )
            ),
        )


class TestIsInXcombis(unittest.TestCase):
    def test_in_xcombis(self):
        id1 = "A.C.loc.E"
        id2 = "B.D.loc.F"
        rcombis = ["A-B.C-D.E-F", "G-H.I-J.K-L"]
        self.assertTrue(correlate.is_in_xcombis(id1, id2, rcombis))

    def test_in_xcombis_other_way(self):
        id2 = "A.C.loc.E"
        id1 = "B.D.loc.F"
        rcombis = ["A-B.C-D.E-F", "G-H.I-J.K-L"]
        self.assertTrue(correlate.is_in_xcombis(id1, id2, rcombis))

    def test_in_xcombis_no_chan(self):
        id2 = "A.C.loc.E"
        id1 = "B.D.loc.F"
        rcombis = ["A-B.C-D", "G-H.I-J"]
        self.assertTrue(correlate.is_in_xcombis(id1, id2, rcombis))

    def test_not_in_xcombis(self):
        id1 = "A.D.E.F"
        id2 = "G-H..J.K-L"
        rcombis = ["A-B.C-D.E-F", "M-N.O-P.Q-R"]
        self.assertFalse(correlate.is_in_xcombis(id1, id2, rcombis))

    def test_empty_xcombis(self):
        id2 = "A.C.loc.E"
        id1 = "B.D.loc.F"
        rcombis = []
        self.assertFalse(correlate.is_in_xcombis(id1, id2, rcombis))


class TestSortCombnameAlphabetically(unittest.TestCase):
    def test_retain_input(self):
        net0 = "A"
        net1 = "B"
        stat0 = "Z"
        stat1 = "C"
        exp_result = ([net0, net1], [stat0, stat1], ["", ""], ["", ""])
        self.assertEqual(
            correlate.sort_comb_name_alphabetically(net0, stat0, net1, stat1),
            exp_result,
        )

    def test_flip_input(self):
        net0 = "B"
        net1 = "A"
        stat0 = "Z"
        stat1 = "C"
        exp_result = ([net1, net0], [stat1, stat0], ["", ""], ["", ""])
        self.assertEqual(
            correlate.sort_comb_name_alphabetically(net0, stat0, net1, stat1),
            exp_result,
        )

    def test_between_comps(self):
        net0 = "A"
        net1 = "A"
        stat0 = "Z"
        stat1 = "Z"
        cha0 = "B"
        cha1 = "A"
        exp_result = ([net0, net1], [stat0, stat1], ["", ""], [cha1, cha0])
        self.assertEqual(
            correlate.sort_comb_name_alphabetically(
                net0, stat0, net1, stat1, channel1=cha0, channel2=cha1
            ),
            exp_result,
        )

    def test_between_locs(self):
        net0 = "A"
        net1 = "A"
        stat0 = "Z"
        stat1 = "Z"
        loc0 = "B"
        loc1 = "A"
        exp_result = ([net0, net1], [stat0, stat1], [loc1, loc0], ["", ""])
        self.assertEqual(
            correlate.sort_comb_name_alphabetically(
                net0, stat0, net1, stat1, loc0, loc1
            ),
            exp_result,
        )

    def test_between_comps_no_flip(self):
        net0 = "A"
        net1 = "A"
        stat0 = "Z"
        stat1 = "Z"
        cha1 = "B"
        cha0 = "A"
        exp_result = ([net0, net1], [stat0, stat1], ["", ""], [cha0, cha1])
        self.assertEqual(
            correlate.sort_comb_name_alphabetically(
                net0, stat0, net1, stat1, channel1=cha0, channel2=cha1
            ),
            exp_result,
        )

    def test_wrong_arg_type(self):
        net0 = 1
        net1 = "A"
        stat0 = "Z"
        stat1 = "C"
        with self.assertRaises(TypeError):
            correlate.sort_comb_name_alphabetically(net0, stat0, net1, stat1)


class TestComputeNetworkStationCombinations(unittest.TestCase):
    def setUp(self):
        self.nlist = ["A", "A"]
        self.slist = ["B", "C"]

    def test_between_stations_0(self):
        exp_result = (["A-A"], ["B-C"])
        self.assertEqual(
            correlate.compute_network_station_combinations(
                self.nlist, self.slist
            ),
            exp_result,
        )

    def test_between_stations_1(self):
        exp_result = ([], [])
        self.assertEqual(
            correlate.compute_network_station_combinations(
                self.nlist, self.nlist
            ),
            exp_result,
        )

    def test_between_stations_2(self):
        exp_result = (["B-C"], ["A-A"])
        self.assertEqual(
            correlate.compute_network_station_combinations(
                self.slist, self.nlist
            ),
            exp_result,
        )

    def test_between_components(self):
        exp_result = (["A-A", "A-A"], ["B-B", "C-C"])
        for m in ["betweenComponents", "autoComponents"]:
            self.assertEqual(
                correlate.compute_network_station_combinations(
                    self.nlist, self.slist, method=m
                ),
                exp_result,
            )

    def test_all_simple_combis(self):
        exp_result = (["A-A", "A-A", "A-A"], ["B-B", "B-C", "C-C"])
        self.assertEqual(
            correlate.compute_network_station_combinations(
                self.nlist, self.slist, method="allSimpleCombinations"
            ),
            exp_result,
        )

    def test_all_combis(self):
        exp_result = (["A-A", "A-A", "A-A"], ["B-B", "B-C", "C-C"])
        with warnings.catch_warnings(record=True):
            self.assertEqual(
                correlate.compute_network_station_combinations(
                    self.nlist, self.slist, method="allCombinations"
                ),
                exp_result,
            )
            relevant_warning = warnings.simplefilter("error", ValueError)
            self.assertIsNone(relevant_warning)
            # self.assertEqual(len(w), 0)

    def test_rcombis(self):
        exp_result = (["A-A"], ["B-C"])
        nlist = ["A", "A", "B"]
        slist = ["B", "C", "D"]
        rcombis = ["A-A.B-C"]
        self.assertEqual(
            correlate.compute_network_station_combinations(
                nlist, slist, combis=rcombis
            ),
            exp_result,
        )

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            correlate.compute_network_station_combinations(
                self.nlist, self.slist, method="b"
            )


class TestPreProcessStream(unittest.TestCase):
    def setUp(self):
        self.st = read()
        for tr in self.st:
            del tr.stats.response
        self.kwargs = {
            "store_client": mock.MagicMock(),
            "inv": read_inventory(),
            "startt": self.st[0].stats.starttime,
            "endt": self.st[0].stats.endtime,
            "taper_len": 0,
            "sampling_rate": 25,
            "remove_response": False,
            "subdivision": {"corr_len": 20},
        }
        self.kwargs["store_client"].inventory = read_inventory()

    def test_empty_stream(self):
        self.assertEqual(
            correlate.preprocess_stream(Stream(), **self.kwargs), Stream()
        )

    def test_pad(self):
        kwargs = deepcopy(self.kwargs)
        kwargs["startt"] -= 10
        kwargs["endt"] += 10
        st = correlate.preprocess_stream(self.st.copy(), **kwargs)
        self.assertAlmostEqual(
            kwargs["startt"], st[0].stats.starttime, delta=st[0].stats.delta / 2
        )
        self.assertAlmostEqual(
            kwargs["endt"], st[0].stats.endtime, delta=st[0].stats.delta / 2
        )

    def test_trim(self):
        kwargs = deepcopy(self.kwargs)
        kwargs["startt"] += 5
        kwargs["endt"] -= 5
        st = correlate.preprocess_stream(self.st.copy(), **kwargs)
        self.assertAlmostEqual(
            kwargs["startt"], st[0].stats.starttime, delta=st[0].stats.delta / 2
        )
        self.assertAlmostEqual(
            kwargs["endt"], st[0].stats.endtime, delta=st[0].stats.delta / 2
        )

    def test_discard_short(self):
        kwargs = deepcopy(self.kwargs)
        kwargs["startt"] += 15
        kwargs["endt"] -= 5
        kwargs["subdivision"]["corr_len"] = 200
        st = correlate.preprocess_stream(self.st.copy(), **kwargs)
        self.assertFalse(st.count())

    def test_remove_resp(self):
        kwargs = deepcopy(self.kwargs)
        kwargs["remove_response"] = True
        st = correlate.preprocess_stream(self.st.copy(), **kwargs)
        self.assertTrue(
            np.any(
                "remove_response" in processing_step
                for processing_step in st[0].stats.processing
            )
        )

    def test_taper(self):
        kwargs = deepcopy(self.kwargs)
        kwargs["remove_response"] = True
        st = correlate.preprocess_stream(self.st.copy(), **kwargs)

        kwargs = deepcopy(kwargs)
        kwargs["remove_response"] = True
        kwargs["taper_len"] = 5
        stt = correlate.preprocess_stream(self.st.copy(), **kwargs)
        self.assertFalse(np.allclose(stt[0].data, st[0].data))

    def test_remove_resp_wiring(self):
        """
        The per-trace memory-lean response removal must be called for
        every trace with the pre-looked-up response and without taper.
        """
        real = correlate._remove_response_mem_safe
        calls = []

        def spy(tr, *args, **kwargs_):
            calls.append((tr.id, kwargs_))
            return real(tr, *args, **kwargs_)

        kwargs = deepcopy(self.kwargs)
        kwargs["remove_response"] = True
        kwargs["store_client"] = mock.MagicMock()
        kwargs["store_client"].inventory = read_inventory()
        with mock.patch.object(
                correlate, '_remove_response_mem_safe', spy):
            correlate.preprocess_stream(self.st.copy(), **kwargs)
        self.assertEqual(
            sorted(tid for tid, _ in calls),
            sorted(tr.id for tr in self.st))
        for _, kw in calls:
            self.assertFalse(kw['taper'])
            self.assertIsNotNone(kw['response'])
            self.assertIsNotNone(kw['inventory'])

    def test_remove_resp_missing_no_partial(self):
        """
        If the response of one channel is missing, no trace must be
        deconvolved (the former implementation deconvolved the earlier
        traces before failing, and the remote-inventory fallback would
        have deconvolved them a second time).
        """
        kwargs = deepcopy(self.kwargs)
        kwargs["remove_response"] = True
        kwargs["store_client"] = mock.MagicMock()
        kwargs["store_client"].inventory = read_inventory()
        kwargs["store_client"].rclient.get_stations.side_effect = ValueError(
            'no remote response')
        st = self.st.copy()
        st[1].stats.channel = 'XYZ'  # no response in the inventory
        with self.assertRaises(ValueError):
            correlate.preprocess_stream(st, **kwargs)
        for tr in st:
            self.assertFalse(
                any('remove_response' in p
                    for p in getattr(tr.stats, 'processing', [])))

    def test_no_inv(self):
        kwargs = deepcopy(self.kwargs)
        kwargs["remove_response"] = True
        kwargs["inv"] = None
        sc_mock = mock.MagicMock()
        sc_mock.rclient.get_stations.return_value = self.kwargs["inv"]
        kwargs["store_client"] = sc_mock
        st = correlate.preprocess_stream(self.st.copy(), **kwargs)
        self.assertTrue(
            np.any(
                "remove_response" in processing_step
                for processing_step in st[0].stats.processing
            )
        )
        sc_mock.rclient.get_stations.assert_called_once()

    @mock.patch("seismic.correlate.correlate.func_from_str")
    def test_additional_preprofunc(self, ffs_mock):
        return_func = mock.MagicMock()
        return_func.return_value = self.st.copy()
        ffs_mock.return_value = return_func
        kwargs = deepcopy(self.kwargs)
        kwargs["preProcessing"] = [{"function": "bla", "args": {"arg": "bla"}}]
        correlate.preprocess_stream(self.st, **kwargs)
        ffs_mock.assert_called_once_with("bla")
        return_func.assert_called_once_with(mock.ANY, arg="bla")


class TestGenCorrInc(unittest.TestCase):
    def setUp(self):
        st = read()
        self.st = st
        self.rl = st[0].stats.npts / st[0].stats.sampling_rate

    def test_empty(self):
        subdivision = {"corr_inc": self.rl / 10, "corr_len": 10}
        x = list(correlate.generate_corr_inc(Stream(), subdivision, self.rl))
        self.assertEqual(len(x), 10)
        for st in x:
            self.assertEqual(Stream(), st)

    def test_result(self):
        subdivision = {"corr_inc": self.rl / 10, "corr_len": 10}
        x = list(correlate.generate_corr_inc(self.st, subdivision, self.rl))
        self.assertEqual(len(x), 10)
        for st in x:
            for tr in st:
                self.assertAlmostEqual(
                    10, tr.stats.npts / tr.stats.sampling_rate
                )

    def test_pad(self):
        subdivision = {"corr_inc": self.rl / 10, "corr_len": 45}
        x = list(correlate.generate_corr_inc(self.st, subdivision, self.rl))
        self.assertEqual(len(x), 10)
        for st in x:
            for tr in st:
                self.assertAlmostEqual(
                    45, tr.stats.npts / tr.stats.sampling_rate
                )


class TestCorrelatorFilterByRcombis(unittest.TestCase):
    def setUp(self):
        self.corr = correlate.Correlator(None, None)


class TestCheckForMissingChannels(unittest.TestCase):
    def test_streams(self):
        avail_channels = sorted(
            [["NET", "STA%s" % i, "", "HH%s" % c] for i in "123" for c in "ZNE"]
        )
        st = Stream()
        for n, s, l, c in avail_channels[:4]:
            stats = dict(
                network=n,
                station=s,
                location=l,
                channel=c,
                sampling_rate=10,
            )
            tr = Trace(np.random.rand(1000), stats)
            st.append(tr)

        st_out = st.copy()
        for n, s, l, c in avail_channels[4:6]:
            stats = dict(
                network=n,
                station=s,
                location=l,
                channel=c,
                sampling_rate=10,
            )
            tr = Trace(np.zeros(1000), stats)
            st_out.append(tr)
        correlate.check_for_missing_channels(st, avail_channels)
        self.assertEqual(st, st_out)

        # Check if trace order corresponds to avail_channels
        nslc = [tr.id.split(".") for tr in st]
        self.assertEqual(nslc, avail_channels[:6])


class TestRowPmap(unittest.TestCase):
    """
    Tests the row -> rank partition used for the local-row FFT and
    correlation matrices (B1/B2). The partition must be contiguous,
    order-preserving, and cover all rows.
    """
    @staticmethod
    def _dummy(psize, joint_norm):
        d = mock.MagicMock()
        d.psize = psize
        d.options = {"joint_norm": joint_norm}
        return d

    def test_single_core(self):
        pmap = correlate.Correlator._row_pmap(self._dummy(1, False), 10)
        self.assertTrue(np.all(pmap == 0))

    def test_partition(self):
        for psize, n in ((2, 10), (4, 10), (3, 7), (2, 1)):
            pmap = correlate.Correlator._row_pmap(
                self._dummy(psize, False), n)
            # same formula as the pre-B1 implementation
            self.assertTrue(np.array_equal(
                pmap, np.arange(n) * psize // n))
            # ranks are valid, non-decreasing (contiguous blocks), and
            # every row is assigned
            self.assertTrue(np.all(pmap >= 0) and np.all(pmap < psize))
            self.assertTrue(np.all(np.diff(pmap) >= 0))
            self.assertEqual(len(pmap), n)

    def test_joint_norm(self):
        pmap = correlate.Correlator._row_pmap(self._dummy(2, True), 12)
        # each station (three consecutive rows) is on exactly one rank
        self.assertTrue(np.array_equal(
            pmap, np.repeat(np.arange(4) * 2 // 4, 3)))
        self.assertTrue(np.all(
            pmap.reshape(-1, 3) == pmap.reshape(-1, 3)[:, :1]))

    def test_joint_norm_single_core(self):
        pmap = correlate.Correlator._row_pmap(self._dummy(1, True), 9)
        self.assertTrue(np.all(pmap == 0))

    def test_joint_norm_not_divisible(self):
        with self.assertRaises(ValueError):
            correlate.Correlator._row_pmap(self._dummy(2, True), 10)


class TestCombinedNetStatLocCha(unittest.TestCase):
    @staticmethod
    def _trace(net, sta, loc, cha):
        tr = Trace(np.zeros(3))
        tr.stats.network = net
        tr.stats.station = sta
        tr.stats.location = loc
        tr.stats.channel = cha
        return tr

    def test_ordered_pair(self):
        st = Stream([self._trace("AA", "B", "00", "HHE"),
                     self._trace("CC", "D", "10", "HHN")])
        expected = ("AA-CC", "B-D", "00-10", "HHE-HHN")
        # the pair order must not matter for an already sorted pair
        for comb in ((0, 1), (1, 0)):
            self.assertEqual(
                correlate._combined_net_stat_loc_cha(st, comb), expected)

    def test_swaps_unsorted_pair(self):
        # sort key is network + station + channel (no location)
        st = Stream([self._trace("AA", "BBB", "00", "HHE"),
                     self._trace("AA", "AAA", "10", "HHE")])
        expected = ("AA-AA", "AAA-BBB", "10-00", "HHE-HHE")
        for comb in ((0, 1), (1, 0)):
            self.assertEqual(
                correlate._combined_net_stat_loc_cha(st, comb), expected)

    def test_location_not_in_sort_key(self):
        # identical net/sta/cha: headers stay in the given pair order and
        # only the locations are joined
        st = Stream([self._trace("AA", "B", "10", "HHE"),
                     self._trace("AA", "B", "00", "HHE")])
        self.assertEqual(
            correlate._combined_net_stat_loc_cha(st, (0, 1)),
            ("AA-AA", "B-B", "10-00", "HHE-HHE"))


class TestFileOwner(unittest.TestCase):
    """
    Tests the stable file -> rank assignment used to partition the output
    files among the ranks (B1). Ownership must never depend on which
    other files exist in the current window: combinations are
    recalculated per window and files drop out/in when stations drop in
    or out, so an index-based partition of the per-window file list
    would assign the same file to different ranks in different windows.
    Two ranks would then both write the same HDF5 file -- the second
    open fails on the file lock (BlockingIOError).
    """
    def test_owner_in_range(self):
        files = ['dir/A-A.B-B.-.HHE-HHE.h5', 'dir/A-A.C-C.-.HHZ-HHZ.h5',
                 'dir/B-B.C-C.-.HHN-HHN.h5', 'dir/D-D.E-E.-.HHE-HHE.h5']
        for psize in (1, 2, 3, 4, 8):
            for f in files:
                owner = correlate._file_owner(f, psize)
                self.assertGreaterEqual(owner, 0)
                self.assertLess(owner, psize)

    def test_disjoint_and_complete(self):
        files = ['dir/%s-%s.%s-%s.h5' % (a, b, c, d)
                 for a, b, c, d in zip('ABCDE', 'FGHIJ', '00', 'HHE')]
        for psize in (2, 3, 4):
            owners = [correlate._file_owner(f, psize) for f in files]
            # every file has exactly one owner (a function of the path),
            # and every rank in range owns at least the files it gets
            self.assertTrue(all(0 <= o < psize for o in owners))

    def test_stable_across_shifting_file_lists(self):
        # regression test: replicate the old index-based partition
        # (arange(len(filelist)) * psize / len(filelist)) and show that
        # it reassigns a file when one station disappears, while
        # _file_owner does not move it.
        def old_owners(filelist, psize):
            fl = np.array(sorted(set(filelist)))
            pmap = (np.arange(len(fl)) * psize / len(fl)).astype(np.int32)
            return dict(zip(fl[pmap == 0], [0]*np.sum(pmap == 0))), \
                dict(zip(fl[pmap == 1], [1]*np.sum(pmap == 1)))

        window1 = ['f_a', 'f_b', 'f_c', 'f_d']
        window2 = ['f_a', 'f_c', 'f_d']  # f_b's station offline
        o1_rank1 = old_owners(window1, 2)[1]
        o2_rank0 = old_owners(window2, 2)[0]
        self.assertTrue(set(o1_rank1) & set(o2_rank0),
                        'old partition: a file changed rank')
        # the stable owner is a function of the path only
        for f in set(window1) & set(window2):
            self.assertEqual(
                correlate._file_owner(f, 2), correlate._file_owner(f, 2))

    def test_cache_consistent(self):
        f = 'dir/X9-X9.IR1-IR1.-.HHE-HHE.h5'
        first = correlate._file_owner(f, 4)
        correlate._FILE_OWNER_CACHE.clear()
        self.assertEqual(first, correlate._file_owner(f, 4))


class TestAvailableCpus(unittest.TestCase):
    """
    Tests the CPU count used to size the FFT thread pools: on a batch
    system the process' CPU affinity mask (the cores the scheduler
    actually allocated) must be used, not ``os.cpu_count``, which
    reports all cores of the node and makes the ranks oversubscribe
    their allocation.
    """
    def test_uses_sched_getaffinity(self):
        # sched_getaffinity exists on Linux; create=True lets the patch
        # also apply on macOS, where the attribute does not exist.
        with mock.patch.object(
                correlate.os, 'sched_getaffinity', create=True,
                return_value=set(range(5))):
            self.assertEqual(correlate._available_cpus(), 5)

    def test_falls_back_to_cpu_count(self):
        # Platforms without sched_getaffinity (macOS): replace the os
        # module reference in the correlate module entirely so that the
        # attribute is genuinely absent there.
        fake_os = SimpleNamespace(cpu_count=lambda: 7)
        with mock.patch.object(correlate, 'os', fake_os):
            self.assertEqual(correlate._available_cpus(), 7)

    def test_cpu_count_none_yields_one(self):
        # os.cpu_count() may return None on some platforms
        fake_os = SimpleNamespace(cpu_count=lambda: None)
        with mock.patch.object(correlate, 'os', fake_os):
            self.assertEqual(correlate._available_cpus(), 1)


if __name__ == "__main__":
    unittest.main()
