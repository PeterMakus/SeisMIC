'''
Tests for the spectrogram plotting functions.

:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Wednesday, 9th December 2026 04:00:00 pm
'''
import io
import unittest

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.image import NonUniformImage  # noqa: E402
import numpy as np  # noqa: E402
from obspy import UTCDateTime  # noqa: E402

from seismic.plot.plot_spectrum import (  # noqa: E402
    plot_spct_series, plot_spectrogram_split)


class TestPlotSpctSeries(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.nf, self.nt = 65, 300
        self.f = np.linspace(0, 10, self.nf)
        self.S = np.abs(rng.standard_normal((self.nf, self.nt))) + .1
        # a data gap
        self.S[:, 100:120] = np.nan
        self.t = np.array([
            UTCDateTime(2016, 1, 1) + 600 * ii for ii in range(self.nt)])

    def tearDown(self):
        plt.close('all')

    def test_image_instead_of_mesh(self):
        # drawn as one image (fast), not as a gouraud mesh
        ax = plot_spct_series(self.S, self.f, self.t, flim=(0.5, 8))
        ims = [im for im in ax.images if isinstance(im, NonUniformImage)]
        self.assertEqual(len(ims), 1)
        self.assertEqual(len(ax.collections), 0)
        self.assertEqual(ax.get_ylim(), (0.5, 8))
        # time axis covers the data
        x0, x1 = ax.get_xlim()
        self.assertAlmostEqual(
            x0, matplotlib.dates.date2num(self.t[0].datetime))
        self.assertAlmostEqual(
            x1, matplotlib.dates.date2num(self.t[-1].datetime))
        ax.figure.canvas.draw()

    def test_linear_and_log(self):
        ax = plot_spct_series(
            self.S, self.f, self.t, colorscale='linear', vmin=0, vmax=1,
            log_scale=True)
        self.assertEqual(ax.images[0].norm.vmax, 1)
        ax.figure.canvas.draw()

    def test_savefig_tight(self):
        # savefig(bbox_inches='tight') and the inline Jupyter backend need
        # the extent of the image
        ax = plot_spct_series(self.S, self.f, self.t, flim=(0.5, 8))
        buf = io.BytesIO()
        ax.figure.savefig(buf, format='png', bbox_inches='tight')
        self.assertGreater(buf.tell(), 0)
        fig, _ = plot_spectrogram_split(
            self.S, self.S, self.S - 1, self.f, self.t, flim=(0.5, 8))
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        self.assertGreater(buf.tell(), 0)

    def test_split(self):
        fig, axes = plot_spectrogram_split(
            self.S, self.S, self.S - 1, self.f, self.t, flim=(0.5, 8))
        for ax in axes:
            self.assertEqual(len(ax.images), 1)
        fig.canvas.draw()


if __name__ == '__main__':
    unittest.main()
