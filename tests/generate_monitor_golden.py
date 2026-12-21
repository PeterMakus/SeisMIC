'''
:copyright:
    The SeisMIC development team (makus@gfz-potsdam.de).
:license:
    `EUROPEAN UNION PUBLIC LICENCE v. 1.2
    <https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12>`_
:author:
    Peter Makus (makus@gfz-potsdam.de)

Created: Thursday, 18th December 2026

Regenerates the golden reference file for
tests/test_monitor_golden.py.

Run from the repository root::

    PYTHONPATH=src python tests/generate_monitor_golden.py

.. note:: The goldens are platform/BLAS dependent, so one file is written
    per platform fingerprint. Generate it with unmodified code (e.g. on
    the base branch) so it checks bit-identity of later changes.
'''

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

from test_monitor_golden import GOLDEN_FILE, build_golden  # noqa: E402

if __name__ == '__main__':
    os.makedirs(os.path.dirname(GOLDEN_FILE), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        out = {}
        for gaps, label in [(False, 'clean'), (True, 'nan')]:
            out.update(
                build_golden(os.path.join(tmp, label), gaps=gaps,
                             prefix=label))
    np.savez_compressed(GOLDEN_FILE, **out)
    print('wrote %s (%i keys)' % (GOLDEN_FILE, len(out)))
