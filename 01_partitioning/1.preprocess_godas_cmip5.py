import xarray as xr
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import TensorDataset, random_split
import re
import os # Import os module

print("🔥 Loading PAIRED Input + Label datasets...")

from pathlib import Path
DATA_ROOT = Path(os.environ.get("DASTE_DATA", "./data"))

# ==============================================================================
# Define geographical bounds and resolution
# ==============================================================================
tropical_pacific_bounds = {'lat_min': -30, 'lat_max': 30, 'lon_min': 120, 'lon_max': 280} # 120E-60W (280) to 30S-30N
nino34_region_bounds = {'lat_min': -5, 'lat_max': 5, 'lon_min': 190, 'lon_max': 240} # 5N-5S, 170W-120W (190E-240E)
grid_resolution_degrees = 5 # 5x5 degree resolution as per problem description

# ==============================================================================
# Helper Functions
# ==============================================================================

# Helper function to convert time coordinates for an entire dataset
def decode_dataset_time_coords(dataset_raw):
    dataset_decoded = dataset_raw.copy(deep=True)
    if 'time' in dataset_decoded.coords and np.issubdtype(dataset_decoded.time.values.dtype, np.datetime64):
        # Already decoded, just ensure it's sorted
        return dataset_decoded.sortby('time')
    if 'time' in dataset_decoded.coords and np.issubdtype(dataset_decoded.time.values.dtype, np.number):
        time_units = dataset_raw['time'].attrs.get('units')
        if time_units is None:
            raise ValueError(f"Time units attribute not found in dataset_raw['time'].attrs.")

        match = re.search(r'since\s(.*?)(?:\s|$)', time_units)
        if not match:
            raise ValueError(f"Could not parse reference date from units: {time_units}")
        ref_date_str = match.group(1).strip()
        ref_date_np = np.datetime64(ref_date_str)

        numerical_time_values = dataset_raw.time.values

        if 'hours' in time_units:
            timedeltas_np = np.array(numerical_time_values, dtype='timedelta64[h]')
        elif 'days' in time_units:
            timedeltas_np = np.array(numerical_time_values, dtype='timedelta64[D]')
        else:
            timedeltas_np = np.array(numerical_time_values, dtype='timedelta64[M]')

        datetime_coords = ref_date_np + timedeltas_np
        dataset_decoded = dataset_decoded.assign_coords(time=datetime_coords.astype('datetime64[ns]'))
        # Ensure time is sorted after decoding
        dataset_decoded = dataset_decoded.sortby('time')
    return dataset_decoded

# Helper function to calculate area-weighted Nino3.4 index
def calculate_nino34_index(sst_dataarray, bounds):
    # Select the Nino3.4 region
    nino_region_sst = sst_dataarray.sel(
        lat=slice(bounds['lat_min'], bounds['lat_max']),
        lon=slice(bounds['lon_min'], bounds['lon_max'])
    )

    # Calculate area weights for latitude (cosine of latitude)
    weights = np.cos(np.deg2rad(nino_region_sst.lat))
    weights.name = "weights"

    # Calculate area-weighted mean over latitude and longitude
    nino34_index = nino_region_sst.weighted(weights).mean(('lon', 'lat'))

    # Crucially, if there are other dimensions (like 'member' or 'lev'), average or select one
    # For a single Nino3.4 index, we want a 1D time series.
    if 'member' in nino34_index.dims:
        nino34_index = nino34_index.mean('member') # Average across ensemble members
    if 'lev' in nino34_index.dims:
        nino34_index = nino34_index.mean('lev') # Average across vertical levels (if any remain)

    # Ensure the result is a 1D DataArray with a datetime64[ns] time coordinate
    # and fill NaNs explicitly.
    final_nino_index = nino34_index.copy()
    final_nino_index = final_nino_index.fillna(0) # Fill NaNs in the data values
    final_nino_index = final_nino_index.assign_coords(time=final_nino_index.time.astype('datetime64[ns]'))

    return final_nino_index

# New function to prepare spatial data for ConvLSTM
def prepare_convlstm_spatial_inputs(dataset, all_possible_variable_names, bounds, target_resolution):
    spatial_data_list = []

    # Define new latitude and longitude coordinates for resampling
    new_lats = np.arange(bounds['lat_min'], bounds['lat_max'] + target_resolution, target_resolution)
    new_lons = np.arange(bounds['lon_min'], bounds['lon_max'] + target_resolution, target_resolution)

    # Dictionary to store processed dataarrays for available variables
    available_vars_data = {}

    # Process each variable that *could* be present
    for var_name in all_possible_variable_names:
        if var_name in dataset.data_vars:
            da = dataset[var_name]

            # Assume dataset.time is already decoded and sorted
            # No need for convert_time_coords or da.sortby('time') here

            # Handle 'lev' dimension specifically for 't300' or average for others
            if var_name == 't300' and 'lev' in da.dims:
                if 300 in da['lev'].values:
                    da = da.sel(lev=300, method='nearest')
                else:
                    print(f"Warning: 'lev=300' not found for 't300' in {dataset.attrs.get('id', 'unknown')}, averaging over 'lev' instead.")
                    da = da.mean('lev')
            elif 'lev' in da.dims and len(da['lev']) > 1: # Only average if there's more than one level
                da = da.mean('lev')
            elif 'lev' in da.dims and len(da['lev']) == 1: # If only one level, just select it
                da = da.squeeze('lev')

            # Select the geographical region
            da_sel = da.sel(
                lat=slice(bounds['lat_min'], bounds['lat_max']),
                lon=slice(bounds['lon_min'], bounds['lon_max'])
            )

            # Resample to target resolution using nearest-neighbor interpolation
            da_resampled = da_sel.interp(lat=new_lats, lon=new_lons, method='nearest', kwargs={"fill_value": np.nan})
            available_vars_data[var_name] = da_resampled
        else:
            print(f"Variable '{var_name}' not found in dataset {dataset.attrs.get('id', 'unknown')}. It will be filled with zeros.")

    if not available_vars_data: # If no variables were found or processed
        return np.array([]), np.array([])

    # Use the time coordinates of the first available variable as the common base
    first_var_name = list(available_vars_data.keys())[0]
    common_time_coords = available_vars_data[first_var_name].time.values

    # Now, assemble the final list, including zero-filled variables, and align to common_time_coords
    stacked_channel_data = []
    for var_name in all_possible_variable_names:
        if var_name in available_vars_data:
            # Select only common time points from the resampled data
            data_to_add = available_vars_data[var_name].sel(time=common_time_coords, method='nearest')
            stacked_channel_data.append(data_to_add)
        else:
            # Create a zero-filled DataArray for the missing variable, with common time, lat, lon
            zero_da = xr.DataArray(
                np.zeros((len(common_time_coords), len(new_lats), len(new_lons)), dtype=np.float32),
                coords={
                    'time': common_time_coords,
                    'lat': new_lats,
                    'lon': new_lons
                },
                dims=['time', 'lat', 'lon'],
                name=var_name # Assign a name for the channel dimension
            )
            stacked_channel_data.append(zero_da)

    # Concatenate along a new 'channel' dimension
    stacked_data = xr.concat(stacked_channel_data, dim=pd.Index(all_possible_variable_names, name='channel'))

    # Transpose to (time, channel, lat, lon) for ConvLSTM
    stacked_data = stacked_data.transpose('time', 'channel', 'lat', 'lon')

    return stacked_data.values, stacked_data.time.values

def extract_enso_indices(dataset):
    """
    Extract additional ENSO-related indices from the dataset, ensuring 1D output.
    """
    # print("Extracting comprehensive ENSO indices...") # Removed to reduce verbose output during full execution

    indices = xr.Dataset() # Use an xarray Dataset to store results naturally aligned by time

    # 1. Niño indices
    nino_regions = {
        'Nino12': {'lat': slice(-10, 0), 'lon': slice(270, 280)},  # 90-80W, 0-10S
        'Nino3': {'lat': slice(-5, 5), 'lon': slice(210, 270)},     # 150-90W, 5N-5S
        'Nino4': {'lat': slice(-5, 5), 'lon': slice(160, 210)},     # 160E-150W, 5N-5S
        'Nino34': {'lat': slice(-5, 5), 'lon': slice(190, 240)}     # 170-120W, 5N-5S
    }

    if 'sst' in dataset:
        for name, bounds in nino_regions.items():
            sst_region = dataset['sst'].sel(bounds)
            weights = np.cos(np.deg2rad(sst_region.lat))
            # Ensure 1D output (time series) by taking mean over lat/lon
            indices[f'{name}_SST'] = sst_region.weighted(weights).mean(dim=['lat', 'lon'])

    # 2. Thermocline depth indices (using T300 as a proxy for D20 - depth of 20 degree isotherm)
    if 't300' in dataset:
        # D20 index (20°C isotherm depth proxy)
        t300_region = dataset['t300'].sel({'lat': slice(-5, 5), 'lon': slice(190, 240)})
        # Ensure 1D output by taking mean over lat/lon/lev
        indices['D20_anom'] = t300_region.mean(dim=['lat', 'lon', 'lev'], skipna=True)

    # 3. Ocean heat content (0-300m) - using T300 as a proxy
    if 't300' in dataset:
        # Simple OHC proxy (average temperature in upper 300m)
        ohc_region = dataset['t300'].sel({'lat': slice(-5, 5), 'lon': slice(190, 240)})
        # Ensure 1D output by taking mean over lat/lon/lev
        indices['OHC_proxy'] = ohc_region.mean(dim=['lat', 'lon', 'lev'], skipna=True)

    # 4. Gradient features
    if 'sst' in dataset:
        sst = dataset['sst']
        # East-West gradient
        sst_west = sst.sel(lat=slice(-5, 5), lon=slice(120, 140)).mean(dim=['lat', 'lon'], skipna=True)
        sst_east = sst.sel(lat=slice(-5, 5), lon=slice(190, 240)).mean(dim=['lat', 'lon'], skipna=True)
        indices['sst_gradient'] = sst_east - sst_west

        # North-South gradient
        sst_north = sst.sel(lat=slice(5, 10), lon=slice(190, 240)).mean(dim=['lat', 'lon'], skipna=True)
        sst_south = sst.sel(lat=slice(-10, -5), lon=slice(190, 240)).mean(dim=['lat', 'lon'], skipna=True)
        indices['sst_meridional_gradient'] = sst_north - sst_south

    # print(f"Added indices: {list(indices.data_vars.keys())}")
    return indices

# New helper function to classify ENSO phases numerically
def classify_enso_phase_numeric(nino_index_values, threshold=0.5):
    """
    Classifies continuous Nino3.4 index values into numerical ENSO phase IDs.
    0: La Niña (index <= -threshold)
    1: Neutral (-threshold < index < threshold)
    2: El Niño (index >= threshold)
    """
    phases = np.empty_like(nino_index_values, dtype=int)
    phases[nino_index_values >= threshold] = 2  # El Niño
    phases[nino_index_values <= -threshold] = 0 # La Niña
    phases[(nino_index_values > -threshold) & (nino_index_values < threshold)] = 1 # Neutral
    return phases

# Define the full set of variables that should be present in all spatial inputs
ALL_SPATIAL_VARIABLES = ['sst', 't300'] # Assuming these are the max number of channels required

# ==============================================================================
# 1. CMIP5: Input (36mn) + Training Labels (140 years!) (SST and Nino3.4)
# ==============================================================================
# --- Start file existence checks ---
cmip5_input_path = basepath + 'CMIP5.input.36mn.1861_2001.nc'
cmip5_label_path = basepath + 'cmip5_tr.label.1861_2001.nc'
godas_input_path = basepath + 'godas.input.1980_2017.nc'
godas_label_path = basepath + 'godas.label.1980_2017.nc'
soda_input_path = basepath + 'soda.input.1871_1970.nc'
soda_label_path = basepath + 'soda.label.1871_1970.nc'

for path in [cmip5_input_path, cmip5_label_path, godas_input_path, godas_label_path, soda_input_path, soda_label_path]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}. Please check your Google Drive mount and file path.")
# --- End file existence checks ---

cmip5_input_raw = xr.open_dataset(cmip5_input_path, decode_times=False)
if 'sst1' in cmip5_input_raw and 'sst' not in cmip5_input_raw:
    cmip5_input_raw = cmip5_input_raw.rename({'sst1': 'sst'})
if 'sst' not in cmip5_input_raw:
    raise ValueError("CMIP5 input dataset does not contain 'sst' or 'sst1' variable.")
cmip5_input_decoded = decode_dataset_time_coords(cmip5_input_raw)
cmip5_indices = extract_enso_indices(cmip5_input_decoded) # Call new function

cmip5_label_ds_raw = xr.open_dataset(cmip5_label_path, decode_times=False)
if 'sst1' in cmip5_label_ds_raw and 'sst' not in cmip5_label_ds_raw:
    cmip5_label_ds_raw = cmip5_label_ds_raw.rename({'sst1': 'sst'})
cmip5_label_ds_decoded = decode_dataset_time_coords(cmip5_label_ds_raw)

# Calculate Nino3.4 from SST in the *input* dataset (for targets).
cmip5_nino_label = calculate_nino34_index(cmip5_input_decoded['sst'], nino34_region_bounds)

# --- CMIP5: Prepare 1D Temporal Features (including new indices) ---
cmip5_temporal_data_arrays = []
cmip5_temporal_data_arrays.append(cmip5_input_decoded['sst'].sel(
    lat=slice(nino34_region_bounds['lat_min'], nino34_region_bounds['lat_max']),
    lon=slice(nino34_region_bounds['lon_min'], nino34_region_bounds['lon_max'])
).mean(['lat', 'lon', 'lev'], skipna=True).rename('Nino34_SST_mean')) # Ensure it's 1D

for key, da in cmip5_indices.data_vars.items():
    if da.ndim > 1: # Ensure indices are 1D (time series)
        if 'lev' in da.dims: da = da.mean('lev', skipna=True)
        if 'member' in da.dims: da = da.mean('member', skipna=True)
        da = da.squeeze() # Remove any singleton dimensions
    cmip5_temporal_data_arrays.append(da)

# Align all 1D features and target to common time
all_cmip5_time_coords = [da.time.values for da in cmip5_temporal_data_arrays] + [cmip5_nino_label.time.values]
common_time_cmip5_1d = np.intersect1d(all_cmip5_time_coords[0], all_cmip5_time_coords[1])
for i in range(2, len(all_cmip5_time_coords)): # Intersect with remaining time coords
    common_time_cmip5_1d = np.intersect1d(common_time_cmip5_1d, all_cmip5_time_coords[i])

cmip5_temporal_features_1d_aligned_list = []
for da in cmip5_temporal_data_arrays:
    # Select and fill NaNs that might arise from intersection/selection
    feature_data = da.sel(time=common_time_cmip5_1d, method='nearest').values
    cmip5_temporal_features_1d_aligned_list.append(np.nan_to_num(feature_data.reshape(-1, 1), nan=0.0))

cmip5_temporal_features_1d_aligned = np.hstack(cmip5_temporal_features_1d_aligned_list)
cmip5_temporal_targets_1d_aligned = cmip5_nino_label.sel(time=common_time_cmip5_1d).values
print(f"✅ CMIP5 1D Temporal: {len(cmip5_temporal_features_1d_aligned)} aligned timesteps with {cmip5_temporal_features_1d_aligned.shape[-1]} features")

# Prepare spatial input features for ConvLSTM using the new function
cmip5_spatial_features_raw, cmip5_spatial_features_time = prepare_convlstm_spatial_inputs(
    cmip5_input_decoded, ALL_SPATIAL_VARIABLES, tropical_pacific_bounds, grid_resolution_degrees
)

# Time alignment for CMIP5 spatial features and labels
common_time_cmip5_spatial = np.intersect1d(cmip5_spatial_features_time, cmip5_nino_label.time.values)

# Select spatial features and targets based on common time
cmip5_features_aligned = cmip5_spatial_features_raw[np.isin(cmip5_spatial_features_time, common_time_cmip5_spatial)]
# Use the targets aligned for 1D features as they are the same actual target (Nino3.4)
cmip5_targets = cmip5_nino_label.sel(time=common_time_cmip5_spatial).values
print(f"✅ CMIP5 Spatial ConvLSTM: {len(cmip5_features_aligned)} aligned timesteps with shape {cmip5_features_aligned.shape[1:]} per timestep")

# ==============================================================================
# 2. GODAS: Input + Label + CSV (high-res + smoothed) (SST, T300 and Nino3.4)
# ==============================================================================
godas_input_raw = xr.open_dataset(godas_input_path, decode_times=False)
if 'sst1' in godas_input_raw and 'sst' not in godas_input_raw:
    godas_input_raw = godas_input_raw.rename({'sst1': 'sst'})
godas_input_decoded = decode_dataset_time_coords(godas_input_raw)
godas_indices = extract_enso_indices(godas_input_decoded) # Call new function

godas_label_ds_raw = xr.open_dataset(godas_label_path, decode_times=False)
if 'sst1' in godas_label_ds_raw and 'sst' not in godas_label_ds_raw:
    godas_label_ds_raw = godas_label_ds_raw.rename({'sst1': 'sst'})
godas_label_ds_decoded = decode_dataset_time_coords(godas_label_ds_raw)

# Calculate Nino3.4 from SST in the *input* dataset (for targets).
godas_nino_label = calculate_nino34_index(godas_input_decoded['sst'], nino34_region_bounds)

# --- GODAS: Prepare 1D Temporal Features (including new indices) ---
godas_temporal_data_arrays = []
godas_temporal_data_arrays.append(godas_input_decoded['sst'].sel(
    lat=slice(nino34_region_bounds['lat_min'], nino34_region_bounds['lat_max']),
    lon=slice(nino34_region_bounds['lon_min'], nino34_region_bounds['lon_max'])
).mean(['lat', 'lon', 'lev'], skipna=True).rename('Nino34_SST_mean')) # Ensure it's 1D
godas_temporal_data_arrays.append(godas_input_decoded['t300'].sel(
    lat=slice(nino34_region_bounds['lat_min'], nino34_region_bounds['lat_max']),
    lon=slice(nino34_region_bounds['lon_min'], nino34_region_bounds['lon_max'])
).mean(['lat', 'lon', 'lev'], skipna=True).rename('Nino34_T300_mean')) # Ensure it's 1D

for key, da in godas_indices.data_vars.items():
    if da.ndim > 1: # Ensure indices are 1D (time series)
        if 'lev' in da.dims: da = da.mean('lev', skipna=True)
        if 'member' in da.dims: da = da.mean('member', skipna=True)
        da = da.squeeze() # Remove any singleton dimensions
    godas_temporal_data_arrays.append(da)

# Align all 1D features and target to common time
all_godas_time_coords = [da.time.values for da in godas_temporal_data_arrays] + [godas_nino_label.time.values]
common_time_godas_1d = np.intersect1d(all_godas_time_coords[0], all_godas_time_coords[1])
for i in range(2, len(all_godas_time_coords)): # Intersect with remaining time coords
    common_time_godas_1d = np.intersect1d(common_time_godas_1d, all_godas_time_coords[i])

godas_temporal_features_1d_aligned_list = []
for da in godas_temporal_data_arrays:
    feature_data = da.sel(time=common_time_godas_1d, method='nearest').values
    godas_temporal_features_1d_aligned_list.append(np.nan_to_num(feature_data.reshape(-1, 1), nan=0.0))

godas_temporal_features_1d_aligned = np.hstack(godas_temporal_features_1d_aligned_list)
godas_temporal_targets_1d_aligned = godas_nino_label.sel(time=common_time_godas_1d).values
print(f"✅ GODAS 1D Temporal: {len(godas_temporal_features_1d_aligned)} aligned timesteps with {godas_temporal_features_1d_aligned.shape[-1]} features")

# Prepare spatial input features for ConvLSTM using the new function
godas_spatial_features_raw, godas_spatial_features_time = prepare_convlstm_spatial_inputs(
    godas_input_decoded, ALL_SPATIAL_VARIABLES, tropical_pacific_bounds, grid_resolution_degrees
)

# Time alignment for GODAS spatial features and labels
common_time_godas_spatial = np.intersect1d(godas_spatial_features_time, godas_nino_label.time.values)

# Select spatial features and targets based on common time
godas_features_aligned = godas_spatial_features_raw[np.isin(godas_spatial_features_time, common_time_godas_spatial)]
# Use the targets aligned for 1D features as they are the same actual target (Nino3.4)
godas_targets = godas_nino_label.sel(time=common_time_godas_spatial).values
print(f"✅ GODAS Spatial ConvLSTM: {len(godas_features_aligned)} aligned timesteps with shape {godas_features_aligned.shape[1:]} per timestep")

# ==============================================================================
# 3. SODA: Input + Label (independent validation) (SST and Nino3.4)
# ==============================================================================
soda_input_raw = xr.open_dataset(soda_input_path, decode_times=False)
if 'sst1' in soda_input_raw and 'sst' not in soda_input_raw:
    soda_input_raw = soda_input_raw.rename({'sst1': 'sst'})
soda_input_decoded = decode_dataset_time_coords(soda_input_raw)
soda_indices = extract_enso_indices(soda_input_decoded) # Call new function

soda_label_ds_raw = xr.open_dataset(soda_label_path, decode_times=False)
if 'sst1' in soda_label_ds_raw and 'sst' not in soda_label_ds_raw:
    soda_label_ds_raw = soda_label_ds_raw.rename({'sst1': 'sst'})
soda_label_ds_decoded = decode_dataset_time_coords(soda_label_ds_raw)

# Calculate Nino3.4 from SST in the *input* dataset (for targets).
soda_nino_label = calculate_nino34_index(soda_input_decoded['sst'], nino34_region_bounds)

# --- SODA: Prepare 1D Temporal Features (including new indices) ---
soda_temporal_data_arrays = []
soda_temporal_data_arrays.append(soda_input_decoded['sst'].sel(
    lat=slice(nino34_region_bounds['lat_min'], nino34_region_bounds['lat_max']),
    lon=slice(nino34_region_bounds['lon_min'], nino34_region_bounds['lon_max'])
).mean(['lat', 'lon', 'lev'], skipna=True).rename('Nino34_SST_mean')) # Ensure it's 1D

for key, da in soda_indices.data_vars.items():
    if da.ndim > 1: # Ensure indices are 1D (time series)
        if 'lev' in da.dims: da = da.mean('lev', skipna=True)
        if 'member' in da.dims: da = da.mean('member', skipna=True)
        da = da.squeeze() # Remove any singleton dimensions
    soda_temporal_data_arrays.append(da)

# Align all 1D features and target to common time
all_soda_time_coords = [da.time.values for da in soda_temporal_data_arrays] + [soda_nino_label.time.values]
common_time_soda_1d = np.intersect1d(all_soda_time_coords[0], all_soda_time_coords[1])
for i in range(2, len(all_soda_time_coords)): # Intersect with remaining time coords
    common_time_soda_1d = np.intersect1d(common_time_soda_1d, all_soda_time_coords[i])

soda_temporal_features_1d_aligned_list = []
for da in soda_temporal_data_arrays:
    feature_data = da.sel(time=common_time_soda_1d, method='nearest').values
    soda_temporal_features_1d_aligned_list.append(np.nan_to_num(feature_data.reshape(-1, 1), nan=0.0))

soda_temporal_features_1d_aligned = np.hstack(soda_temporal_features_1d_aligned_list)
soda_temporal_targets_1d_aligned = soda_nino_label.sel(time=common_time_soda_1d).values
print(f"✅ SODA 1D Temporal: {len(soda_temporal_features_1d_aligned)} aligned timesteps with {soda_temporal_features_1d_aligned.shape[-1]} features")

# Prepare spatial input features for ConvLSTM using the new function
soda_spatial_features_raw, soda_spatial_features_time = prepare_convlstm_spatial_inputs(
    soda_input_decoded, ALL_SPATIAL_VARIABLES, tropical_pacific_bounds, grid_resolution_degrees
)

# Time alignment for SODA spatial features and labels
common_time_soda_spatial = np.intersect1d(soda_spatial_features_time, soda_nino_label.time.values)

# Select spatial features and targets based on common time
soda_features_aligned = soda_spatial_features_raw[np.isin(soda_spatial_features_time, common_time_soda_spatial)]
# Use the targets aligned for 1D features as they are the same actual target (Nino3.4)
soda_targets = soda_nino_label.sel(time=common_time_soda_spatial).values
print(f"✅ SODA Spatial ConvLSTM: {len(soda_features_aligned)} aligned timesteps with shape {soda_features_aligned.shape[1:]} per timestep")



# ==============================================================================
# 4. Sequence Creation + Normalization (Unified)
# ==============================================================================
def create_sequences(features, targets, seq_len=12, pred_horizon=3):
    """Create perfectly aligned sequences, handling 2D, 3D, and 4D features.
    Returns both continuous regression targets and numerical classification labels.
    """
    # Ensure targets are also numpy array for consistent length check
    targets = np.asarray(targets)

    # Determine the number of features per timestep
    if features.ndim == 4: # (time, channels, lat, lon) for spatial ConvLSTM
        feature_shape_per_timestep = features.shape[1:]
    elif features.ndim == 3: # (time, num_nodes, num_features_per_node) for graph inputs
        feature_shape_per_timestep = features.shape[1:] # This will be (num_nodes, num_features_per_node)
    elif features.ndim == 2: # (time, num_features) for 1D temporal inputs
        feature_shape_per_timestep = features.shape[1:]
    else:
        raise ValueError(f"Unsupported feature dimension: {features.ndim}. Expected 2, 3, or 4.")

    n_samples = min(len(features), len(targets)) - seq_len - pred_horizon + 1
    if n_samples <= 0:
        print(f"Warning: Not enough data ({len(features)} features, {len(targets)} targets) to create sequences for seq_len={seq_len}, pred_horizon={pred_horizon}. Returning empty arrays.")
        return np.array([]), np.array([]), np.array([]) # Return three empty arrays

    X = np.empty((n_samples, seq_len, *feature_shape_per_timestep), dtype=features.dtype)
    for i in range(n_samples):
        X[i] = features[i:i+seq_len]

    y_regression = targets[seq_len + pred_horizon - 1 : seq_len + pred_horizon - 1 + n_samples]
    y_classification = classify_enso_phase_numeric(y_regression) # Classify targets for classification task

    return X, y_regression, y_classification

seq_len, pred_horizon = 12, 3

# Create sequences for ConvLSTM with spatial features
X_cmip5_spatial, y_cmip5_spatial_reg, y_cmip5_spatial_class = create_sequences(cmip5_features_aligned, cmip5_targets, seq_len, pred_horizon)
X_godas_spatial, y_godas_spatial_reg, y_godas_spatial_class = create_sequences(godas_features_aligned, godas_targets, seq_len, pred_horizon)
X_soda_spatial, y_soda_spatial_reg, y_soda_spatial_class = create_sequences(soda_features_aligned, soda_targets, seq_len, pred_horizon)

print(f"\n📊 Spatial ConvLSTM Sequences Created:")
print(f"  CMIP5: X{X_cmip5_spatial.shape} \u2192 y_reg{y_cmip5_spatial_reg.shape} y_class{y_cmip5_spatial_class.shape}")
print(f"  GODAS: X{X_godas_spatial.shape} \u2192 y_reg{y_godas_spatial_reg.shape} y_class{y_godas_spatial_class.shape}")
print(f"  SODA:  X{X_soda_spatial.shape} \u2192 y_reg{y_soda_spatial_reg.shape} y_class{y_soda_spatial_class.shape}")

# Global normalization for Spatial ConvLSTM (fit on all data, transform all)
scaler_spatial = StandardScaler()

def reshape_for_scaler_spatial(arr):
    if arr.ndim == 5: # (num_sequences, seq_len, channel, lat, lon)
        original_shape = arr.shape
        new_shape = (original_shape[0] * original_shape[1], np.prod(original_shape[2:])) # (num_sequences * seq_len, channels * lat * lon)
        return arr.reshape(new_shape), original_shape
    else:
        raise ValueError(f"Unsupported array dimension for spatial scaler reshaping: {arr.ndim}. Expected 5.")

X_cmip5_spatial_flat, cmip5_spatial_orig_shape = reshape_for_scaler_spatial(X_cmip5_spatial)
X_godas_spatial_flat, godas_spatial_orig_shape = reshape_for_scaler_spatial(X_godas_spatial)
X_soda_spatial_flat, soda_spatial_orig_shape = reshape_for_scaler_spatial(X_soda_spatial)

X_all_spatial_for_fit = np.concatenate([
    X_cmip5_spatial_flat,
    X_godas_spatial_flat,
    X_soda_spatial_flat
])

X_all_spatial_for_fit_cleaned = np.nan_to_num(X_all_spatial_for_fit, nan=0.0)

# MODIFIED: Fit scaler exclusively on CMIP5 spatial training data
scaler_spatial.fit(np.nan_to_num(X_cmip5_spatial_flat, nan=0.0))

X_cmip5_spatial_n = scaler_spatial.transform(np.nan_to_num(X_cmip5_spatial_flat, nan=0.0)).reshape(cmip5_spatial_orig_shape)
X_godas_spatial_n = scaler_spatial.transform(np.nan_to_num(X_godas_spatial_flat, nan=0.0)).reshape(godas_spatial_orig_shape)
X_soda_spatial_n = scaler_spatial.transform(np.nan_to_num(X_soda_spatial_flat, nan=0.0)).reshape(soda_spatial_orig_shape)


# PyTorch Datasets for ConvLSTM spatial inputs
cmip5_dataset_convlstm_spatial = TensorDataset(torch.FloatTensor(X_cmip5_spatial_n), torch.FloatTensor(y_cmip5_spatial_reg), torch.LongTensor(y_cmip5_spatial_class)) # Added y_class
godas_dataset_convlstm_spatial = TensorDataset(torch.FloatTensor(X_godas_spatial_n), torch.FloatTensor(y_godas_spatial_reg), torch.LongTensor(y_godas_spatial_class)) # Added y_class
soda_dataset_convlstm_spatial = TensorDataset(torch.FloatTensor(X_soda_spatial_n), torch.FloatTensor(y_soda_spatial_reg), torch.LongTensor(y_soda_spatial_class)) # Added y_class


# Determine maximum number of features across all 1D temporal datasets for consistent padding
max_features_1d = max(
    cmip5_temporal_features_1d_aligned.shape[-1],
    godas_temporal_features_1d_aligned.shape[-1],
    soda_temporal_features_1d_aligned.shape[-1]
)

# Pad 1D temporal features to match max_features_1d
def pad_1d_temporal_features(features_array, target_features):
    current_features = features_array.shape[-1]
    if current_features < target_features:
        padding_size = target_features - current_features
        # Pad with zeros on the last dimension
        return np.pad(features_array, ((0,0), (0, padding_size)), 'constant', constant_values=0)
    elif current_features > target_features:
        print(f"Warning: Truncating 1D temporal features from {current_features} to {target_features}.")
        return features_array[:, :target_features]
    return features_array

cmip5_temporal_features_1d_padded = pad_1d_temporal_features(cmip5_temporal_features_1d_aligned, max_features_1d)
godas_temporal_features_1d_padded = pad_1d_temporal_features(godas_temporal_features_1d_aligned, max_features_1d)
soda_temporal_features_1d_padded = pad_1d_temporal_features(soda_temporal_features_1d_aligned, max_features_1d)


# --- Create 1D Temporal Sequences ---
X_cmip5_temporal_1d, y_cmip5_temporal_1d_reg, y_cmip5_temporal_1d_class = create_sequences(cmip5_temporal_features_1d_padded, cmip5_temporal_targets_1d_aligned, seq_len, pred_horizon)
X_godas_temporal_1d, y_godas_temporal_1d_reg, y_godas_temporal_1d_class = create_sequences(godas_temporal_features_1d_padded, godas_temporal_targets_1d_aligned, seq_len, pred_horizon)
X_soda_temporal_1d, y_soda_temporal_1d_reg, y_soda_temporal_1d_class = create_sequences(soda_temporal_features_1d_padded, soda_temporal_targets_1d_aligned, seq_len, pred_horizon)

print(f"\n📊 1D Temporal Sequences Created:")
print(f"  CMIP5: X{X_cmip5_temporal_1d.shape} \u2192 y_reg{y_cmip5_temporal_1d_reg.shape} y_class{y_cmip5_temporal_1d_class.shape}")
print(f"  GODAS: X{X_godas_temporal_1d.shape} \u2192 y_reg{y_godas_temporal_1d_reg.shape} y_class{y_godas_temporal_1d_class.shape}")
print(f"  SODA:  X{X_soda_temporal_1d.shape} \u2192 y_reg{y_soda_temporal_1d_reg.shape} y_class{y_soda_temporal_1d_class.shape}")


# --- Normalize 1D Temporal Sequences ---
scaler_temporal_1d = StandardScaler()

def reshape_for_scaler_1d(arr):
    if arr.ndim == 3: # (num_sequences, seq_len, num_features)
        original_shape = arr.shape
        new_shape = (original_shape[0] * original_shape[1], original_shape[2])
        return arr.reshape(new_shape), original_shape
    else:
        raise ValueError(f"Unsupported array dimension for 1D temporal scaler reshaping: {arr.ndim}. Expected 3.")

X_cmip5_temporal_1d_flat, cmip5_temporal_1d_orig_shape = reshape_for_scaler_1d(X_cmip5_temporal_1d)
X_godas_temporal_1d_flat, godas_temporal_1d_orig_shape = reshape_for_scaler_1d(X_godas_temporal_1d)
X_soda_temporal_1d_flat, soda_temporal_1d_orig_shape = reshape_for_scaler_1d(X_soda_temporal_1d)

X_all_temporal_1d_for_fit = np.concatenate([
    X_cmip5_temporal_1d_flat,
    X_godas_temporal_1d_flat,
    X_soda_temporal_1d_flat
])

X_all_temporal_1d_for_fit_cleaned = np.nan_to_num(X_all_temporal_1d_for_fit, nan=0.0)
scaler_temporal_1d.fit(X_all_temporal_1d_for_fit_cleaned)

# MODIFIED: Fit scaler exclusively on CMIP5 1D temporal training data
scaler_temporal_1d.fit(np.nan_to_num(X_cmip5_temporal_1d_flat, nan=0.0))

X_cmip5_temporal_1d_n = scaler_temporal_1d.transform(np.nan_to_num(X_cmip5_temporal_1d_flat, nan=0.0)).reshape(cmip5_temporal_1d_orig_shape)
X_godas_temporal_1d_n = scaler_temporal_1d.transform(np.nan_to_num(X_godas_temporal_1d_flat, nan=0.0)).reshape(godas_temporal_1d_orig_shape)
X_soda_temporal_1d_n = scaler_temporal_1d.transform(np.nan_to_num(X_soda_temporal_1d_flat, nan=0.0)).reshape(soda_temporal_1d_orig_shape)

# Reshape regression targets to (N, 1) to ensure they are treated as 2D tensors for PyTorch Dataset
y_cmip5_temporal_1d_reg_n = np.nan_to_num(y_cmip5_temporal_1d_reg, nan=0.0).reshape(-1, 1)
y_godas_temporal_1d_reg_n = np.nan_to_num(y_godas_temporal_1d_reg, nan=0.0).reshape(-1, 1)
y_soda_temporal_1d_reg_n = np.nan_to_num(y_soda_temporal_1d_reg, nan=0.0).reshape(-1, 1)

# Classification targets are already 1D but convert to LongTensor
y_cmip5_temporal_1d_class_n = y_cmip5_temporal_1d_class
y_godas_temporal_1d_class_n = y_godas_temporal_1d_class
y_soda_temporal_1d_class_n = y_soda_temporal_1d_class


# --- Create PyTorch Datasets for 1D Temporal Data ---
cmip5_dataset_temporal_1d = TensorDataset(torch.FloatTensor(X_cmip5_temporal_1d_n), torch.FloatTensor(y_cmip5_temporal_1d_reg_n), torch.LongTensor(y_cmip5_temporal_1d_class_n)) # Added y_class
godas_dataset_temporal_1d = TensorDataset(torch.FloatTensor(X_godas_temporal_1d_n), torch.FloatTensor(y_godas_temporal_1d_reg_n), torch.LongTensor(y_godas_temporal_1d_class_n)) # Added y_class
soda_dataset_temporal_1d = TensorDataset(torch.FloatTensor(X_soda_temporal_1d_n), torch.FloatTensor(y_soda_temporal_1d_reg_n), torch.LongTensor(y_soda_temporal_1d_class_n)) # Added y_class

print(f"\n\u212f\ufe0f PyTorch 1D Temporal Datasets Created:")
print(f"  CMIP5 1D Temporal Dataset (Features): {X_cmip5_temporal_1d_n.shape}, (Targets_reg): {y_cmip5_temporal_1d_reg_n.shape}, (Targets_class): {y_cmip5_temporal_1d_class_n.shape}")
print(f"  GODAS 1D Temporal Dataset (Features): {X_godas_temporal_1d_n.shape}, (Targets_reg): {y_godas_temporal_1d_reg_n.shape}, (Targets_class): {y_godas_temporal_1d_class_n.shape}")
print(f"  SODA 1D Temporal Dataset (Features): {X_soda_temporal_1d_n.shape}, (Targets_reg): {y_soda_temporal_1d_reg_n.shape}, (Targets_class): {y_soda_temporal_1d_class_n.shape}")


# ==============================================================================
# 5. Prepare Data for Adaptive Graph Neural Network
# ==============================================================================
# Define node coordinates (33 nodes)
# Based on the tropical_pacific_bounds and grid_resolution_degrees (5x5 degrees)
# latitudes from -30 to 30 (inclusive) at 5-degree intervals: -30, -25, ..., 25, 30 (13 values)
# longitudes from 120 to 280 (inclusive) at 5-degree intervals: 120, 125, ..., 275, 280 (33 values)
# We need to select 33 specific nodes, not the entire grid. The prompt implies a selection of 33 *nodes* not a full grid of 13x33.
# For now, let's assume '33 regions' implies a specific selection, and for a concrete example, we'll select 33 unique (lat, lon) pairs.
# A simple approach is to take a subset of the grid points.

def generate_graph_node_coordinates(tropical_pacific_bounds, grid_resolution_degrees, num_nodes=33):
    lats = np.arange(tropical_pacific_bounds['lat_min'], tropical_pacific_bounds['lat_max'] + grid_resolution_degrees, grid_resolution_degrees)
    lons = np.arange(tropical_pacific_bounds['lon_min'], tropical_pacific_bounds['lon_max'] + grid_resolution_degrees, grid_resolution_degrees)

    # Flatten the grid and select a subset. For exactly 33, we'll pick them uniformly or in a specific pattern.
    # A straightforward way to get 33 distinct nodes for demonstration:
    # Use all 33 longitudes, and pick a central latitude or a few key latitudes.
    # This assumes the intent for '33 ocean regions' is to cover the entire longitudinal span at a representative latitude.

    final_nodes = []
    # The 'lons' list already has 33 elements if tropical_pacific_bounds and grid_resolution_degrees are used:
    # (280-120)/5 + 1 = 160/5 + 1 = 32+1 = 33 points.
    # We'll take these 33 longitudes at the equator (0 latitude).
    for lon in lons:
        final_nodes.append((0, lon))
    return final_nodes

graph_node_coordinates = generate_graph_node_coordinates(tropical_pacific_bounds, grid_resolution_degrees)
print(f"✅ Defined {len(graph_node_coordinates)} graph node coordinates.")

def extract_graph_node_features(dataset, node_coords, variable_names):
    time_steps = len(dataset.time)
    num_nodes = len(node_coords)
    num_features_per_node = len(variable_names)

    # Initialize an array to store all node features across all timesteps
    all_node_features = np.zeros((time_steps, num_nodes, num_features_per_node), dtype=np.float32)

    # Iterate through each timestep
    for t_idx, time_val in enumerate(dataset.time.values):
        # For each timestep, extract features for all nodes
        node_features_at_t = []
        for node_idx, (lat, lon) in enumerate(node_coords):
            features_for_node = []
            for var_name in variable_names:
                if var_name in dataset.data_vars:
                    # Select data at the current time and nearest lat/lon
                    # Handle 'lev' dimension for t300
                    data_slice = dataset[var_name].sel(time=time_val, lat=lat, lon=lon, method='nearest')
                    if var_name == 't300' and 'lev' in data_slice.dims:
                        if 300 in dataset[var_name]['lev'].values:
                            data_slice = dataset[var_name].sel(time=time_val, lat=lat, lon=lon, lev=300, method='nearest')
                        else:
                            # If lev=300 not found, average over lev for this point
                            data_slice = data_slice.mean('lev')
                    elif 'lev' in data_slice.dims and len(data_slice['lev']) > 1:
                        data_slice = data_slice.mean('lev') # Average if multiple levels present
                    elif 'lev' in data_slice.dims and len(data_slice['lev']) == 1:
                         data_slice = data_slice.squeeze('lev')

                    # Ensure it's a scalar value, handle if it's still an array (e.g., from member dimension)
                    if data_slice.ndim > 0:
                        value = data_slice.mean().item() # Take mean if it's still a DataArray/array
                    else:
                        value = data_slice.item() # Extract scalar value
                    features_for_node.append(value)
                else:
                    # If variable not in dataset, fill with zero
                    features_for_node.append(0.0)
            node_features_at_t.append(features_for_node)
        all_node_features[t_idx, :, :] = np.array(node_features_at_t)

    # Fill any remaining NaNs (if any due to initial interpolation or other issues) with 0
    all_node_features = np.nan_to_num(all_node_features, nan=0.0)

    return all_node_features, dataset.time.values

# --- CMIP5 Graph Data Preparation ---
cmip5_graph_node_features_raw, cmip5_graph_features_time = extract_graph_node_features(
    cmip5_input_decoded, graph_node_coordinates, ALL_SPATIAL_VARIABLES
)

common_time_cmip5_graph = np.intersect1d(cmip5_graph_features_time, cmip5_nino_label.time.values)

cmip5_graph_node_features_aligned = cmip5_graph_node_features_raw[
    np.isin(cmip5_graph_features_time, common_time_cmip5_graph)
]
cmip5_graph_targets_aligned = cmip5_nino_label.sel(time=common_time_cmip5_graph).values

print(f"\n✅ CMIP5 Graph Node Features Aligned: {cmip5_graph_node_features_aligned.shape}")
print(f"✅ CMIP5 Graph Targets Aligned: {cmip5_graph_targets_aligned.shape}")

# --- GODAS Graph Data Preparation ---
godas_graph_node_features_raw, godas_graph_features_time = extract_graph_node_features(
    godas_input_decoded, graph_node_coordinates, ALL_SPATIAL_VARIABLES
)

common_time_godas_graph = np.intersect1d(godas_graph_features_time, godas_nino_label.time.values)

godas_graph_node_features_aligned = godas_graph_node_features_raw[
    np.isin(godas_graph_features_time, common_time_godas_graph)
]
godas_graph_targets_aligned = godas_nino_label.sel(time=common_time_godas_graph).values

print(f"✅ GODAS Graph Node Features Aligned: {godas_graph_node_features_aligned.shape}")
print(f"✅ GODAS Graph Targets Aligned: {godas_graph_targets_aligned.shape}")

# --- SODA Graph Data Preparation ---
soda_graph_node_features_raw, soda_graph_features_time = extract_graph_node_features(
    soda_input_decoded, graph_node_coordinates, ALL_SPATIAL_VARIABLES
)

common_time_soda_graph = np.intersect1d(soda_graph_features_time, soda_nino_label.time.values)

soda_graph_node_features_aligned = soda_graph_node_features_raw[
    np.isin(soda_graph_features_time, common_time_soda_graph)
]
soda_graph_targets_aligned = soda_nino_label.sel(time=common_time_soda_graph).values

print(f"✅ SODA Graph Node Features Aligned: {soda_graph_node_features_aligned.shape}")
print(f"✅ SODA Graph Targets Aligned: {soda_graph_targets_aligned.shape}")

# Define a new maximum number of features for 2D graph node data
max_features_graph_nodes = cmip5_graph_node_features_aligned.shape[1] * cmip5_graph_node_features_aligned.shape[2]

# Create sequences for graph node features
X_cmip5_graph_nodes, y_cmip5_graph_nodes_reg, y_cmip5_graph_nodes_class = create_sequences(cmip5_graph_node_features_aligned, cmip5_graph_targets_aligned, seq_len, pred_horizon)
X_godas_graph_nodes, y_godas_graph_nodes_reg, y_godas_graph_nodes_class = create_sequences(godas_graph_node_features_aligned, godas_graph_targets_aligned, seq_len, pred_horizon)
X_soda_graph_nodes, y_soda_graph_nodes_reg, y_soda_graph_nodes_class = create_sequences(soda_graph_node_features_aligned, soda_graph_targets_aligned, seq_len, pred_horizon)

print(f"\n📊 Graph Node Sequences Created:")
print(f"  CMIP5: X{X_cmip5_graph_nodes.shape} \u2192 y_reg{y_cmip5_graph_nodes_reg.shape} y_class{y_cmip5_graph_nodes_class.shape}")
print(f"  GODAS: X{X_godas_graph_nodes.shape} \u2192 y_reg{y_godas_graph_nodes_reg.shape} y_class{y_godas_graph_nodes_class.shape}")
print(f"  SODA:  X{X_soda_graph_nodes.shape} \u2192 y_reg{y_soda_graph_nodes_reg.shape} y_class{y_soda_graph_nodes_class.shape}")

# Initialize a new StandardScaler for graph node features
scaler_graph_nodes = StandardScaler()

# Helper function to reshape graph node sequences for scaler fitting/transforming
def reshape_for_scaler_graph_nodes(arr):
    # Input arr is (num_sequences, seq_len, num_nodes, num_features_per_node)
    original_shape = arr.shape
    # Reshape to (num_sequences * seq_len, num_nodes * num_features_per_node)
    new_shape = (original_shape[0] * original_shape[1], original_shape[2] * original_shape[3])
    return arr.reshape(new_shape), original_shape

# Reshape and concatenate flattened arrays for fitting scaler
X_cmip5_graph_nodes_flat, cmip5_graph_orig_shape = reshape_for_scaler_graph_nodes(X_cmip5_graph_nodes)
X_godas_graph_nodes_flat, godas_graph_orig_shape = reshape_for_scaler_graph_nodes(X_godas_graph_nodes)
X_soda_graph_nodes_flat, soda_graph_orig_shape = reshape_for_scaler_graph_nodes(X_soda_graph_nodes)

# MODIFIED: Fit scaler exclusively on CMIP5 graph node training data
scaler_graph_nodes.fit(np.nan_to_num(X_cmip5_graph_nodes_flat, nan=0.0))

# Transform and reshape back to original sequence shape for all datasets
X_cmip5_graph_nodes_n = scaler_graph_nodes.transform(np.nan_to_num(X_cmip5_graph_nodes_flat, nan=0.0)).reshape(cmip5_graph_orig_shape)
X_godas_graph_nodes_n = scaler_graph_nodes.transform(np.nan_to_num(X_godas_graph_nodes_flat, nan=0.0)).reshape(godas_graph_orig_shape)
X_soda_graph_nodes_n = scaler_graph_nodes.transform(np.nan_to_num(X_soda_graph_nodes_flat, nan=0.0)).reshape(soda_graph_orig_shape)

# Reshape target arrays to (num_sequences, 1) and handle NaNs
y_cmip5_graph_nodes_reg_n = np.nan_to_num(y_cmip5_graph_nodes_reg, nan=0.0).reshape(-1, 1)
y_godas_graph_nodes_reg_n = np.nan_to_num(y_godas_graph_nodes_reg, nan=0.0).reshape(-1, 1)
y_soda_graph_nodes_reg_n = np.nan_to_num(y_soda_graph_nodes_reg, nan=0.0).reshape(-1, 1)

# Classification targets are already 1D but convert to LongTensor
y_cmip5_graph_nodes_class_n = y_cmip5_graph_nodes_class
y_godas_graph_nodes_class_n = y_godas_graph_nodes_class
y_soda_graph_nodes_class_n = y_soda_graph_nodes_class

# Create new TensorDataset objects
cmip5_dataset_graph = TensorDataset(torch.FloatTensor(X_cmip5_graph_nodes_n), torch.FloatTensor(y_cmip5_graph_nodes_reg_n), torch.LongTensor(y_cmip5_graph_nodes_class_n)) # Added y_class
godas_dataset_graph = TensorDataset(torch.FloatTensor(X_godas_graph_nodes_n), torch.FloatTensor(y_godas_graph_nodes_reg_n), torch.LongTensor(y_godas_graph_nodes_class_n)) # Added y_class
soda_dataset_graph = TensorDataset(torch.FloatTensor(X_soda_graph_nodes_n), torch.FloatTensor(y_soda_graph_nodes_reg_n), torch.LongTensor(y_soda_graph_nodes_class_n)) # Added y_class

# NEW: Split cmip5_dataset_graph into cmip5_train_val_dataset (80%) and cmip5_meta_dataset (20%)
n_total_cmip5_graph = len(cmip5_dataset_graph)
n_train_val_cmip5_graph = int(n_total_cmip5_graph * 0.8) # 80%
n_meta_cmip5_graph = n_total_cmip5_graph - n_train_val_cmip5_graph # 20%

torch.manual_seed(42) # For reproducibility
cmip5_train_val_dataset, cmip5_meta_dataset = random_split(cmip5_dataset_graph, [n_train_val_cmip5_graph, n_meta_cmip5_graph])

print(f"\n\u212f\ufe0f PyTorch Graph Node Datasets Created:")
print(f"  CMIP5 Graph Dataset (Features): {X_cmip5_graph_nodes_n.shape}, (Targets_reg): {y_cmip5_graph_nodes_reg_n.shape}, (Targets_class): {y_cmip5_graph_nodes_class_n.shape}")
print(f"  GODAS Graph Dataset (Features): {X_godas_graph_nodes_n.shape}, (Targets_reg): {y_godas_graph_nodes_reg_n.shape}, (Targets_class): {y_godas_graph_nodes_class_n.shape}")
print(f"  SODA Graph Dataset (Features): {X_soda_graph_nodes_n.shape}, (Targets_reg): {y_soda_graph_nodes_reg_n.shape}, (Targets_class): {y_soda_graph_nodes_class_n.shape}")
print(f"  CMIP5 Train/Val Graph Dataset (for AGSTNN training): {len(cmip5_train_val_dataset)} samples")
print(f"  CMIP5 Meta Graph Dataset (for AGSTNN testing & Meta-Model training): {len(cmip5_meta_dataset)} samples")

# 12. Update the globals() dictionary
globals().update({
    # Spatial ConvLSTM data
    'X_cmip5_spatial': X_cmip5_spatial_n, 'y_cmip5_spatial_reg': y_cmip5_spatial_reg, 'y_cmip5_spatial_class': y_cmip5_spatial_class,
    'cmip5_dataset_convlstm_spatial': cmip5_dataset_convlstm_spatial,
    'X_godas_spatial': X_godas_spatial_n, 'y_godas_spatial_reg': y_godas_spatial_reg, 'y_godas_spatial_class': y_godas_spatial_class,
    'godas_dataset_convlstm_spatial': godas_dataset_convlstm_spatial,
    'X_soda_spatial': X_soda_spatial_n, 'y_soda_spatial_reg': y_soda_spatial_reg, 'y_soda_spatial_class': y_soda_spatial_class,
    'soda_dataset_convlstm_spatial': soda_dataset_convlstm_spatial,
    'scaler_spatial': scaler_spatial,

    # Raw decoded input datasets and nino labels
    'cmip5_input_decoded': cmip5_input_decoded, 'godas_input_decoded': godas_input_decoded,
    'soda_input_decoded': soda_input_decoded,
    'cmip5_input_raw': cmip5_input_raw, 'godas_input_raw': godas_input_raw,
    'soda_input_raw': soda_input_raw,
    'cmip5_nino_label': cmip5_nino_label, 'godas_nino_label': godas_nino_label,
    'soda_nino_label': soda_nino_label,

    # New 1D Temporal Features and Targets (aligned, sequenced, normalized, and datasets)
    'cmip5_temporal_1d_reg': y_cmip5_temporal_1d_reg, 'y_cmip5_temporal_1d_class': y_cmip5_temporal_1d_class,
    'cmip5_temporal_features_1d_aligned': cmip5_temporal_features_1d_aligned,
    'cmip5_temporal_targets_1d_aligned': cmip5_temporal_targets_1d_aligned,
    'X_cmip5_temporal_1d': X_cmip5_temporal_1d_n,
    'y_cmip5_temporal_1d_reg': y_cmip5_temporal_1d_reg_n, 'y_cmip5_temporal_1d_class': y_cmip5_temporal_1d_class_n,
    'cmip5_dataset_temporal_1d': cmip5_dataset_temporal_1d,

    'godas_temporal_features_1d_aligned': godas_temporal_features_1d_aligned,
    'godas_temporal_targets_1d_aligned': godas_temporal_targets_1d_aligned,
    'X_godas_temporal_1d': X_godas_temporal_1d_n,
    'y_godas_temporal_1d_reg': y_godas_temporal_1d_reg_n, 'y_godas_temporal_1d_class': y_godas_temporal_1d_class_n,
    'godas_dataset_temporal_1d': godas_dataset_temporal_1d,

    'soda_temporal_features_1d_aligned': soda_temporal_features_1d_aligned,
    'soda_temporal_targets_1d_aligned': soda_temporal_targets_1d_aligned,
    'X_soda_temporal_1d': X_soda_temporal_1d_n,
    'y_soda_temporal_1d_reg': y_soda_temporal_1d_reg_n, 'y_soda_temporal_1d_class': y_soda_temporal_1d_class_n,
    'soda_dataset_temporal_1d': soda_dataset_temporal_1d,
    'scaler_temporal_1d': scaler_temporal_1d,

    # Graph Node Features and Targets
    'cmip5_graph_node_features_aligned': cmip5_graph_node_features_aligned,
    'cmip5_graph_targets_aligned': cmip5_graph_targets_aligned,
    'X_cmip5_graph_nodes_n': X_cmip5_graph_nodes_n,
    'y_cmip5_graph_nodes_reg_n': y_cmip5_graph_nodes_reg_n, 'y_cmip5_graph_nodes_class_n': y_cmip5_graph_nodes_class_n,
    'cmip5_dataset_graph': cmip5_dataset_graph,
    'cmip5_train_val_dataset': cmip5_train_val_dataset, # New global variable
    'cmip5_meta_dataset': cmip5_meta_dataset, # New global variable

    'godas_graph_node_features_aligned': godas_graph_node_features_aligned,
    'godas_graph_targets_aligned': godas_graph_targets_aligned,
    'X_godas_graph_nodes_n': X_godas_graph_nodes_n,
    'y_godas_graph_nodes_reg_n': y_godas_graph_nodes_reg_n, 'y_godas_graph_nodes_class_n': y_godas_graph_nodes_class_n,
    'godas_dataset_graph': godas_dataset_graph,

    'soda_graph_node_features_aligned': soda_graph_node_features_aligned,
    'soda_graph_targets_aligned': soda_graph_targets_aligned,
    'X_soda_graph_nodes_n': X_soda_graph_nodes_n,
    'y_soda_graph_nodes_reg_n': y_soda_graph_nodes_reg_n, 'y_soda_graph_nodes_class_n': y_soda_graph_nodes_class_n,
    'soda_dataset_graph': soda_dataset_graph,
    'scaler_graph_nodes': scaler_graph_nodes
})