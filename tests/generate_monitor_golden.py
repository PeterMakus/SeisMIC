'''
:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Thursday, 18th December 2026

Regenerates the golden reference files for tests/test_monitor_golden.py:
the full-range pipeline (``monitor_dv_golden_<fingerprint>.npz``) and the
default lag-windowed path of ``compute_velocity_change``
(``monitor_dv_golden_win_<fingerprint>.npz``).

Run from the repository root::

    PYTHONPATH=src python tests/generate_monitor_golden.py

.. note:: The goldens are platform/BLAS dependent, so one file is written
    per platform fingerprint. Generate the full-range golden with
    unmodified code (e.g. on the base branch) so it checks bit-identity of
    later changes. The windowed golden must be generated from the branch
    that introduced the lag-windowed read, because it stores the values of
    that path.
'''

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

from test_monitor_golden import (  # noqa: E402
    GOLDEN_FILE, GOLDEN_WIN_FILE, build_golden, build_golden_windowed)

if __name__ == '__main__':
    os.makedirs(os.path.dirname(GOLDEN_FILE), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        out = {}
        out_win = {}
        for gaps, label in [(False, 'clean'), (True, 'nan')]:
            out.update(
                build_golden(os.path.join(tmp, label), gaps=gaps,
                             prefix=label))
            out_win.update(
                build_golden_windowed(
                    os.path.join(tmp, label + '_win'), gaps=gaps,
                    prefix=label))
    np.savez_compressed(GOLDEN_FILE, **out)
    print('wrote %s (%i keys)' % (GOLDEN_FILE, len(out)))
    np.savez_compressed(GOLDEN_WIN_FILE, **out_win)
    print('wrote %s (%i keys)' % (GOLDEN_WIN_FILE, len(out_win)))
