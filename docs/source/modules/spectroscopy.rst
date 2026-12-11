.. mermaid::

    %%{init: { 'logLevel': 'debug', 'theme': 'base' } }%%
    graph LR
        waveform[Get Data] --> spectroscope(Spectroscopy)
        spectroscope -->|save| specdb[(Spectrogram/hdf5)]
        specdb --> spectroscopy
        spectroscopy[Measure dv]:::active -->|save| dv{{DV}}
        click waveform "./trace_data.html" "trace_data"
        click spectroscopy "./spectroscopy.html" "spectroscopy"
        click specdb "./corrdb.html" "CorrDB"
        click dv "./monitor/dv.html" "DV"
        classDef active fill:#f666, stroke-width:4px, stroke:#f06;

Ambient Noise Spectroscopy
==========================

.. toctree::
    :maxdepth: 3

    spectroscopy/spectroscopy
