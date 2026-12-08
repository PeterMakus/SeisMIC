import os
# This tells numpy to only use one thread
# As we use MPI this is necessary to avoid overascribing threads
os.environ['OPENBLAS_NUM_THREADS'] = '1'

from obspy.clients.fdsn import Client

from seismic.spectroscopy.spectroscope import Spectroscope
from seismic.trace_data.waveform import Store_Client

# Path to the parameter file
params = 'params.yaml'
# root is the same as proj_dir in params.yaml
root = 'data'
client = Client('GEOFON')
sc = Store_Client(client, root)

s = Spectroscope(options=params, store_client=sc)
# Step 1: compute the spectrograms from the raw data archive
s.compute_spectra()
# Step 2: measure the spectral dv/v
s.compute_velocity_change_bulk()
