from nilearn import datasets
from nilearn.connectome import ConnectivityMeasure
import numpy as np
import pandas as pd
import os

# 1. Setup
output_folder = "validation_data_200x200"
os.makedirs(output_folder, exist_ok=True)

print("Fetching ABIDE CC200 Time-series...")

# 2. Fetch data
data = datasets.fetch_abide_pcp(
    n_subjects=10, 
    pipeline='cpac', 
    band_pass_filtering=True,
    global_signal_regression=False,
    derivatives=['rois_cc200'], 
    quality_checked=False
)

# 3. Get Metadata
df = pd.DataFrame(data.phenotypic)
df = df[['SUB_ID', 'DX_GROUP']] 

correlation_measure = ConnectivityMeasure(kind='correlation')

print(f"Processing {len(data.rois_cc200)} subjects...")
valid_count = 0

for i, subject_data in enumerate(data.rois_cc200):
    try:
        # Get metadata
        sub_id = df.iloc[i]['SUB_ID']
        dx = df.iloc[i]['DX_GROUP']
        label = "AUTISM" if dx == 1 else "CONTROL"
        
        # --- ROBUST LOAD LOGIC ---
        # 1. If it's a String, load it from disk
        if isinstance(subject_data, (str, np.str_)):
            timeseries = np.genfromtxt(str(subject_data))
        # 2. If it's already an Array, just use it!
        else:
            timeseries = subject_data
        
        # Calculate Pearson Correlation
        # Input shape: (Timepoints, 200) -> Output: (200, 200)
        matrix = correlation_measure.fit_transform([timeseries])[0]
        
        # Verify shape
        if matrix.shape == (200, 200):
            filename = f"{output_folder}/{sub_id}_{label}.npy"
            np.save(filename, matrix)
            print(f"   ✅ Generated: {filename} (Shape: 200x200)")
            valid_count += 1
        else:
            print(f"   ⚠️  Skipping {sub_id}: Shape mismatch {matrix.shape}")
            
    except Exception as e:
        print(f"   ❌ Error on subject {i}: {e}")

print("-" * 50)
print(f"Done! Created {valid_count} validation files in '{output_folder}/'")