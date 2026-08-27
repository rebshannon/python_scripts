import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.interpolate import griddata
import glob
import os

# choose case
caseDir = '/projectnb/aeracous/REBECCA/DOD_CAVSYM/'
caseName = 'U267_D2_B1'
casePostProc = '/postProcessing/pvData/testCase/'

# Load all CSV files
csv_files = sorted(glob.glob(caseDir+caseName+casePostProc+'cellCenterData_*.csv'))  # Adjust pattern as needed
timesteps = []
data = {}

for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file)
    timesteps.append(i)
    data[i] = df
    print(f"Loaded {csv_file}: {len(df)} points")

print(f"Total timesteps: {len(timesteps)}")

# Extract interface for all timesteps
interfaces = {}
for t in timesteps:
    x_int, y_int = extract_interface(data[t])
    if x_int is not None:
        interfaces[t] = (x_int, y_int)