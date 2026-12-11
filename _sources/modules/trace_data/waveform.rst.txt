
.. currentmodule:: seismic.trace_data.waveform

.. mermaid::

    %%{init: { 'logLevel': 'debug', 'theme': 'base' } }%%
    graph LR
        waveform[Get Data]:::active --> correlate(Correlation)
        correlate -->|save| corrdb[(CorrDB/hdf5)]
        corrdb --> monitor
        monitor[Measure dv] -->|save| dv{{DV}}
        click waveform "../trace_data.html" "trace_data"
        click correlate "../correlate.html" "correlate"
        click monitor "../monitor.html" "monitor"
        click corrdb "../corrdb.html" "CorrDB"
        click dv "../monitor/dv.html" "DV"
        classDef active fill:#f666, stroke-width:4px, stroke:#f06;
    
    
Module to Download and Read Waveform Data
-----------------------------------------

The waveform module contains functions and classes that allow reading waveforms from a local database
or download waveform data from *FDSN servers* by using the `ObsPy Mass Downloader <https://docs.obspy.org/packages/autogen/obspy.clients.fdsn.mass_downloader.html>`_.
The downloaded data will then be written in a *SeisComP Data Structure (SDS)*.
Both data download and management of the raw database are handled using a :class:`~seismic.trace_data.waveform.Store_Client` object.

Download Data
+++++++++++++
The recommended way to download continuous data for noise correlations is the method
:func:`~seismic.trace_data.waveform.Store_Client.download_waveforms_mdl`. To use this method, we first need to initialise a :class:`~seismic.trace_data.waveform.Store_Client` object.
The code block below shows an example of downloading data from the **IU.HRV** station.

.. code-block:: python
    :linenos:

    from obspy.clients.fdsn import Client
    from obspy import UTCDateTime

    from seismic.trace_data.waveform import Store_Client

    root = '/path/to/project/'
    starttime = UTCDateTime(year=1990, julday=1)
    endtime = UTCDateTime.now()
    network = 'IU'
    station = 'HRV'

    # Note that you could initiate the client object with
    # an EIDA token if you should wish to download
    # restricted data.
    c = Client()
    sc = Store_Client(c, root, read_only=False)
    sc.download_waveforms_mdl(
        starttime, endtime, clients=[c], network=network,
        station=station, location='*', channel='*')

.. note::
    Instead of defining station and network codes, we could have used geographical coordinates
    to decide which stations to download. To do that, define the parameters ``minlon``, ``maxlon``,
    ``minlat``, and ``maxlat``.

.. note::
    :func:`~seismic.trace_data.waveform.Store_Client.download_waveforms_mdl` requires a list of clients
    as input.

Access Data
+++++++++++
.. note::
    If you just want to compute some noise correlations (i.e., Green's function estimations), you
    might not need this section.

Now that we have downloaded some waveform data, we might want to access it. This can also be done
using :class:`~seismic.trace_data.waveform.Store_Client`. In general, seismic data comes in two parts:
the waveform data in *.mseed* format and the station response information in *XML* format.
:class:`~seismic.trace_data.waveform.Store_Client` comes with several methods to fetch the two. There
are methods that will only read local data and methods that will check whether data is available locally
and, if not, download them from remote (i.e., the FDSN server that we defined when initialising the
:class:`~seismic.trace_data.waveform.Store_Client` object).

To access only data that are already available locally, use:
    * response information:

      * :meth:`~seismic.trace_data.waveform.Store_Client.read_inventory` to read all available response information.
      * :attr:`~seismic.trace_data.waveform.Store_Client.inventory` to access the pythonic inventory object
        (see `obspy's documentation <https://docs.obspy.org/packages/autogen/obspy.core.inventory.inventory.Inventory.html>`_ for available methods)
    * waveform data:

      * :meth:`~seismic.trace_data.waveform.Store_Client._load_local` to load local data

If you would like to download missing data, use the following methods:
    * response information:

      * :meth:`~seismic.trace_data.waveform.Store_Client.select_inventory_or_load_remote`
    * waveform data:

      * :meth:`~seismic.trace_data.waveform.Store_Client.get_waveforms`

Getting an overview of your database
====================================
Once your database grows in size, you might no longer know exactly which data you have available.
There are a couple of functions to help you:

    * :meth:`~seismic.trace_data.waveform.Store_Client.get_available_stations` returns all codes of stations
        for which data is available (a network may or may not be defined).
    * :meth:`~seismic.trace_data.waveform.Store_Client._get_times` returns the earliest and latest available
        starttimes for a certain station.
    * :meth:`~seismic.trace_data.waveform.Store_Client.compute_spectrogram` can be used to examine the spectral content of the
        data. Check out the `tutorial <../tutorials/tutorial>`_ for details on how to do that.

Data availability tables and plots
++++++++++++++++++++++++++++++++++
To see at a glance for which stations, channels and days raw data, instrument responses and
correlations are available, use the availability tables and plots. The tables are built from
file names and hdf5 group names only, so they are fast even for large archives.

    * :meth:`~seismic.trace_data.waveform.Store_Client.get_data_availability` returns one row per
      channel and day of raw data. With ``check_coverage=True``, the miniseed headers are read to
      compute which fraction of each day is actually covered.
    * :meth:`~seismic.trace_data.waveform.Store_Client.get_response_availability` returns one row per
      channel epoch of the station inventory and whether it holds an instrument response.
    * :func:`~seismic.db.corr_hdf5.get_correlation_availability` returns one row per correlation window
      found in the correlation databases.
    * :func:`~seismic.plot.plot_availability.plot_data_availability` and
      :func:`~seismic.plot.plot_availability.plot_correlation_availability` plot these tables.

All tables are lists of dictionaries or, with ``as_dataframe=True``, :class:`pandas.DataFrame` objects
(requires pandas).

.. code-block:: python
    :linenos:

    import os

    from seismic.trace_data.waveform import Store_Client
    from seismic.db.corr_hdf5 import get_correlation_availability
    from seismic.plot.plot_availability import (
        plot_data_availability, plot_correlation_availability)

    root = '/path/to/project/'
    sc = Store_Client('IRIS', root, read_only=True)

    raw = sc.get_data_availability(network='IU', check_coverage=True)
    resp = sc.get_response_availability(network='IU')
    # one row per station; use group_by='channel' for one row per channel
    plot_data_availability(raw, resp)

    corr = get_correlation_availability(
        os.path.join(root, 'corr'), tag='subdivision')
    plot_correlation_availability(corr)

    # export a table, e.g. to csv
    sc.get_data_availability(as_dataframe=True).to_csv('raw_availability.csv')

By default, the plots use a colour-blind friendly palette. Use the ``colors`` argument to change it.


Feed in Data in a Different Way
+++++++++++++++++++++++++++++++
There may be scenarios in which you will not need or won't be able to download waveform data
from an FDSN server. In such cases, it is easy to use your own mseed data to "mimic" SeisMIC's file
system structure.

You will need daily mseed files for each component of the seismometer.
If you need to convert/merge/split your files, we recommend using `Pyrocko <https://pyrocko.org/>`_.

Now you will have to sort your mseed files in the following way:

`path/to/project/mseed/{year}/{network}/{station}/{channel}.{sds_type}/{network}.{station}.{location}.{channel}.{sds_type}.{year}.{doy:03d}`

Where ``sds_type`` almost always corresponds to *D* (i.e., data). ``doy:03d`` is the "day of year"/Julian day in three digits.

For example,
`path/to/project/mseed/2010/IU/HRV/BHZ.D/IU.HRV.00.BHZ.D.2010.001`
is the mseed file corresponding to a waveform recording from station *IU.HRV* channel *BHZ* on January 1, 2010.

When using Pyrocko, you can use the following command to convert your data to the correct directory structure, daily length and format:

.. code-block:: bash

    $ squirrel jackseis --add /path/to/your/input/waveforms/ --out-sds-path myproject/mseed/ --out-format mseed

    # use this command to open the help page and see other options
    $ squirrel jackseis --help

.. note::
    The mseed files do not have file endings.

.. note::
    Files that do not correspond to this format won't be found by SeisMIC. Pay particular attention to
    always saving the mseed files for days 1 to 99 with leading zeros (i.e., day 1 has the file ending 001)!


Station Inventories
===================
You might require response files either to provide station coordinates or to provide response information. SeisMIC reads *StationXML* files,
which are saved in `/path/to/project/inventory/{network}.{station}.xml`. There should be exactly one file per station!
If you use SeisMIC's preimplemented methods to download data, station information will be downloaded automatically. Otherwise, add
it manually.




