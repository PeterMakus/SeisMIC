Our tutorials: From Zero to Noise-Hero
======================================

Note that to execute this notebooks on your own machine, you will havev to install jupyter:

.. code-block:: bash

    pip install jupyter

Basic Functionalities
---------------------
- obtain raw data
- analyse raw data
- compute correlations
- compute the waveform coherence
- compute your first dv/v curves

.. toctree::
    :maxdepth: 3

    tutorials/tutorial

Invert Velocity Changes onto a Map
----------------------------------
Learn the basics about spatial inversions of dv/v.

- set up your spatial grid
- create synthetic models
- forward modelling
- inverse modelling from real or synthetic data

.. toctree::
    :maxdepth: 3

    tutorials/spatial

Ambient Noise Spectroscopy
--------------------------
Measure dv/v from the fluctuating part of the noise spectrum, without
computing correlations (Sens-Schoenfelder, 2026).

- compute amplitude spectrograms
- split them into a smooth and a fluctuating part
- measure dv/v and compare it with coda stretching

.. toctree::
    :maxdepth: 3

    tutorials/spectroscopy
