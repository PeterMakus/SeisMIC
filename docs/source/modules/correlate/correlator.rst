.. mermaid::

    %%{init: { 'logLevel': 'debug', 'theme': 'base' } }%%
    graph LR
        waveform[Get Data] --> correlate(Correlation)
        correlate:::active -->|save| corrdb[(CorrDB/hdf5)]
        corrdb --> monitor
        monitor[Measure dv] -->|save| dv{{DV}}
        click waveform "../trace_data.html" "trace_data"
        click correlate "../correlate.html" "correlate"
        click monitor "../monitor.html" "monitor"
        click corrdb "../corrdb.html" "CorrDB"
        click dv "../monitor/dv.html" "DV"
        classDef active fill:#f666, stroke-width:4px, stroke:#f06;

The Correlator Object
---------------------

The object governing the actual computation is :py:class:`~seismic.correlate.correlate.Correlator`.
It takes only two input arguments; the most important one is the dictionary / yaml file that 
we created in `the preceding step <./get_started.html#download-data>`_.
The second input argument is the :py:class:`~seismic.trace_data.waveform.Store_Client` 
we used to `download <../trace_data/waveform.html#download-data>`_ our data.

As computing ambient noise correlations is computationally very expensive, 
**SeisMIC** can be used in conjunction with MPI (e.g., Open MPI) to enable processing 
with several cores or on HPCs.

A script to start your correlation could look like this:

.. code-block:: python
    :caption: mycorrelation.py
    :linenos:

    from time import time
    import os
    # This tells numpy to only use one thread
    # As we use MPI this is necessary to avoid oversubscribing threads
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

    from obspy.clients.fdsn import Client

    from seismic.correlate.correlate import Correlator
    from seismic.trace_data.waveform import Store_Client

    # Path to the parameter file we created in the step before
    params = '/path/to/my/params.yaml'
    # You don't have to set this (could be None)
    client = Client('MYFDSN')
    client.set_eida_token('/I/want/embargoed/data.txt')
    # root is the same as proj_dir in params.yaml
    root = '/path/to/project/'
    sc = Store_Client(client, root)

    c = Correlator(options=params, store_client=sc)
    print('Correlator initiated')
    x = time()
    st = c.pxcorr()
    print('Correlation finished after', time()-x, 'seconds')


If you did not download any data using **SeisMIC**, you can use the Correlator object
without setting a :py:class:`~seismic.trace_data.waveform.Store_Client` object.
In this case, the Correlator creates a :py:class:`~seismic.trace_data.waveform.Local_Store_Client` 
object internally from `options`. The above script would then look like this:

.. code-block:: python
    :caption: mycorrelation_noclient.py
    :linenos:

    from time import time
    import os
    # This tells numpy to only use one thread
    # As we use MPI this is necessary to avoid oversubscribing threads
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

    from seismic.correlate.correlate import Correlator

    # Path to the parameter file we created in the step before
    params = '/path/to/my/params.yaml'
    
    c = Correlator(options=params)
    print('Correlator initiated')
    x = time()
    st = c.pxcorr()
    print('Correlation finished after', time()-x, 'seconds')



This script can be started from bash using:

.. code-block:: bash

    mpirun -n $number_cores python mycorrelation.py

where ``$number_cores`` is the number of cores you want to use. The only method of :py:class:`~seismic.correlate.correlate.Correlator`
that you will want to use is :py:meth:`~seismic.correlate.correlate.Correlator.pxcorr()`, which does not require any (additional) input.

.. note::
    On some MPI versions, the parameters are named differently. For example, ``-n`` could correspond to ``-c``. When in doubt, refer to the help
    or man page of your `mpirun` or `mpiexec` command.