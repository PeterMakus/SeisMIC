<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/PeterMakus/SeisMIC/5c2c38aaa3f07ba68920b02cef5a61cb6909bcfb/docs/source/figures/logo/seismic_logo_dark.png">
  <img src="https://raw.githubusercontent.com/PeterMakus/SeisMIC/5c2c38aaa3f07ba68920b02cef5a61cb6909bcfb/docs/source/figures/logo/seismic_logo.png" alt="SeisMIC logo" width="480"/>
</picture>

[![Build Status](https://github.com/PeterMakus/SeisMIC/actions/workflows/pytest.yaml/badge.svg)](https://github.com/PeterMakus/SeisMIC/actions/workflows/pytest.yaml?branch=main)
[![Documentation Status](https://github.com/PeterMakus/SeisMIC/actions/workflows/deploy_gh_pages.yml/badge.svg)](https://github.com/PeterMakus/SeisMIC/actions/workflows/deploy_gh_pages.yml)
[![License: EUPL v1.2](https://img.shields.io/badge/license-EUPL--1.2-blue)](https://joinup.ec.europa.eu/collection/eupl/introduction-eupl-licence)
[![codecov](https://codecov.io/gh/PeterMakus/SeisMIC/branch/main/graph/badge.svg?token=DYVHODB6LN)](https://codecov.io/gh/PeterMakus/SeisMIC)
[![DOI](https://img.shields.io/badge/DOI-10.26443/seismica.v3i1.1099-blue)](https://doi.org/10.26443/seismica.v3i1.1099)
[![PyPI](https://img.shields.io/pypi/v/seismic)](https://pypi.org/project/seismic/)
[![Python 3.10–3.14](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue.svg)](https://www.python.org/downloads/)

## Monitoring Velocity Changes using Ambient Seismic Noise
SeisMIC (**Seismological Monitoring using Interferometric Concepts**) is a Python software package that emerged from the miic library. **SeisMIC** provides functionality to apply some concepts of seismic interferometry to different data of elastic waves. Its main use case is the monitoring of temporal changes in a medium's Green's function (i.e., monitoring of temporal velocity changes).

<img src="https://github.com/PeterMakus/SeisMIC/raw/main/docs/source/figures/zhupanov_dv.png" alt="A velocity change time series" width="800"/>

**SeisMIC** will handle the whole workflow to create velocity-change time series, including:
+ Downloading raw data
+ Adaptable preprocessing of the waveform data
+ Computing cross- and/or autocorrelations
+ Plotting tools for correlations
+ Database management of ambient seismic noise correlations
+ Adaptable postprocessing of correlations
+ Computation of velocity change (dv/v) time series
+ Postprocessing of dv/v time series
+ Plotting of dv/v time series
+ Computing the waveform coherence
+ Inverting dv/v onto a spatial grid
+ **New (beta):** Ambient noise spectroscopy: dv/v from single-station spectra and cross-spectra, without computing correlations

All heavy computations are parallelised with MPI (`mpirun -n <N> python ...`).
The correlation step can optionally run on a CUDA GPU (`co.gpu`); see the
[correlation documentation](https://petermakus.github.io/SeisMIC/modules/correlate/get_started.html#running-the-correlation-on-a-gpu).

### Ambient Noise Spectroscopy
The `seismic.spectroscopy` module implements the method of
[Sens-Schoenfelder (2026)](https://doi.org/10.1093/gji/ggag333). It measures
velocity changes from the fluctuating part of amplitude spectra and
cross-spectra of the raw noise, so no correlations are needed. Spectrograms
are computed in parallel and stored in HDF5 databases that can be extended
later. The module is new in version 1.0.0 and still in **beta**: its interface
and defaults may change, and the inter-station cross-spectra have only been
tested on a few datasets so far. Feedback is very welcome. See the
[spectroscopy tutorial](https://github.com/PeterMakus/SeisMIC/blob/main/examples/spectroscopy.ipynb).

**SeisMIC** handles correlations and data in an [ObsPy](https://github.com/obspy/obspy)-like manner.

## Installation of this package

### Installation from PyPI (pip install)
**SeisMIC** is now deployed on PyPI and can simply be installed using:

```bash
# We recommend installing mpi4py from the conda-forge channel instead of PyPI
conda install -c conda-forge mpi4py

pip install seismic

# If you want to execute the tutorials, you will have to install jupyter as well
pip install jupyter
```
### Installation from Source Code
To obtain the latest features, you can install SeisMIC from its source code, available on GitHub.

**Developers should download the ``dev`` branch**

Download this package via GitHub and install it via bash terminal (the few steps shown below) or using the graphical user interface.

```bash
# Download via wget or web-browser
wget https://github.com/PeterMakus/SeisMIC/archive/refs/heads/main.zip

# For developers download the dev branch
wget https://github.com/PeterMakus/SeisMIC/archive/refs/heads/dev.zip

# unzip the package
unzip main.zip  # or dev.zip

# Change directory to the repository root
cd SeisMIC-main  # That's the standard name the folder should have

# Create the conda environment and install dependencies
conda install -c conda-forge mpi4py
conda env create -f environment.yml

# Activate the conda environment
conda activate seismic

# Install the package in editable mode
pip install -e .

# Or, with the test and documentation dependencies
pip install -e ".[tests,docs]"

# If you want to execute the tutorials, you will have to install jupyter as well
pip install jupyter
```

## Getting started
Access SeisMIC's documentation [here](https://petermakus.github.io/SeisMIC/index.html).

SeisMIC comes with tutorials as Jupyter notebooks in the `examples/` directory. Since version 1.0.0, they are also rendered with their outputs in the documentation.

+ [`tutorial.ipynb`](https://github.com/PeterMakus/SeisMIC/blob/main/examples/tutorial.ipynb): download data, compute correlations and the waveform coherence, and get your first dv/v curves
+ [`spatial.ipynb`](https://github.com/PeterMakus/SeisMIC/blob/main/examples/spatial.ipynb): invert dv/v onto a map
+ [`spectroscopy.ipynb`](https://github.com/PeterMakus/SeisMIC/blob/main/examples/spectroscopy.ipynb): measure dv/v with ambient noise spectroscopy and compare it with coda stretching

## What's new?
See the [changelog](https://github.com/PeterMakus/SeisMIC/blob/main/CHANGELOG.md) for the changes in each version, including what is on `dev` but not yet released.

## Acknowledging the Use of SeisMIC in your Work
If you use SeisMIC to create published scientific content, please cite the SeisMIC paper: [Makus, P., & Sens-Schönfelder, C. (2024). SeisMIC-an Open Source Python Toolset to Compute Velocity Changes from Ambient Seismic Noise.](https://doi.org/10.26443/seismica.v3i1.1099).

If you use the ambient noise spectroscopy module, please also cite [Sens-Schoenfelder, C. (2026). Ambient noise spectroscopy for efficient monitoring of unbiased seismic velocity changes. *Geophys. J. Int.*, 247, ggag333.](https://doi.org/10.1093/gji/ggag333)

## Reporting Bugs / Contact the developers
If you encounter any issues or unexpected behaviour, please [open an issue](https://github.com/PeterMakus/SeisMIC/issues/new/choose) here on GitHub.

## Questions?
If you have any questions that do not require any changes in the source code, please use the [discussions feature](https://github.com/PeterMakus/SeisMIC/discussions).

## Contributing
Thank you for contributing to SeisMIC! Have a look at our [guidelines for contributors](https://github.com/PeterMakus/SeisMIC/blob/main/CONTRIBUTING.md).
