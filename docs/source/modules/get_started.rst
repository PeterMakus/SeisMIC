Getting Started with SeisMIC
=============================

Download and Installation
-------------------------

Dependencies
++++++++++++

MPI
###

Multi-core operations in SeisMIC are supported using MPI. Therefore, you will have to install an MPI implementation.
Most likely, your system comes with a preinstalled MPI. Otherwise, we recommend `Open MPI <https://www.open-mpi.org/>`_
(head there for installation instructions).

Python Dependencies
###################

**SeisMIC** has been tested on Python 3.10 to 3.14.
If you follow the instructions below, it should not be necessary to install dependencies manually.
**SeisMIC** depends on the following modules:

- geographiclib
- h5py
- matplotlib
- mpi4py (see note below)
- numpy
- obspy
- pip
- prov
- pytest
- pyyaml
- scipy
- flake8
- sphinx
- sphinx-rtd-theme
- sphinxcontrib-mermaid
- tqdm

.. note::

    We recommend using the precompiled version of mpi4py from conda-forge. This might differ on your system. If you
    experience problems with mpi4py, try a different precompiled version (for instance, from PyPI).

.. note::

    Please make sure to install the same MPI version into your conda environment as you have installed on your system.
    For example, if you have installed OpenMPI on your system, you should install OpenMPI in your conda environment as well.

Via PyPI
++++++++

In general, we recommend using virtual environments (like conda or mamba).
You can install SeisMIC from PyPI simply by executing the following commands:

.. code-block:: bash

    # Install mpi4py, we recommend using the precompiled version from conda-forge
    conda install -c conda-forge mpi4py

    # Install SeisMIC
    pip install seismic

.. note::

    Developers should install SeisMIC from source code using GitHub's ``dev`` branch.
    You can also use this version if you want to explore the latest goodies.

Via GitHub
++++++++++

You can download the latest version of SeisMIC from `GitHub <https://github.com/PeterMakus/SeisMIC>`_.

After downloading, just run the following commands **in the repository's folder**:

.. code-block:: bash

    # Download via wget or web-browser
    wget https://github.com/PeterMakus/SeisMIC/archive/refs/heads/main.zip

    # For developers download the dev branch
    wget https://github.com/PeterMakus/SeisMIC/archive/refs/heads/dev.zip

    # unzip the package
    unzip main.zip  # or dev.zip

    # Change directory to the repository root
    cd $PathToThisRepo$

    # Create the conda environment and install dependencies
    conda env create -f environment.yml

    # Activate the conda environment
    conda activate seismic

    # Install your package
    pip install -e .

    # optional: run the tests to see if your installation was successful
    pytest tests

.. note::

    While a conda environment is certainly recommended, you can also just install the package into your system's Python
    or into the currently active environment by executing the last command.

Tutorial
--------

Along with the source code, **SeisMIC** is distributed with Jupyter notebooks that show how to use the code.
You can find them in ``examples`` on the `GitHub page <https://github.com/PeterMakus/SeisMIC>`_.
These tutorials cover more topics and functionalities than the documentation. If you simply want to see
a web version of those tutorials, you can find them at `tutorials <./tutorials>`_.

Aside from the tutorials, we recommend that you continue reading this documentation.