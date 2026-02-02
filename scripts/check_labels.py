from nilearn import datasets
import pandas as pd

print("Checking diagnosis labels for the downloaded subjects...")

# 1. Fetch the SAME dataset metadata (This will be instant due to caching)
data = datasets.fetch_abide_pcp(
    n_subjects=5, 
    pipeline='cpac', 
    band_pass_filtering=True,
    quality_checked=False 
)

# 2. FIX: Convert immediately to a Pandas DataFrame
# This ensures we can access columns by name ('DX_GROUP', etc.)
df = pd.DataFrame(data.phenotypic)

print("\n" + "="*65)
print(f"{'SUBJECT FILE':<30} | {'TRUE LABEL':<15} | {'CODE'}")
print("="*65)

# 3. Iterate through the DataFrame rows
for i, row in df.iterrows():
    # Now we can safely access columns by name
    subject_id = row['SUB_ID'] 
    dx_code = row['DX_GROUP']
    
    # Decode the label (DX_GROUP: 1=Autism, 2=Control)
    if dx_code == 1:
        label = "AUTISM (ASD)"
    elif dx_code == 2:
        label = "CONTROL"
    else:
        label = f"Unknown ({dx_code})"
        
    print(f"test_subject_{i}.npy (ID: {subject_id}) | {label:<15} | {dx_code}")

print("="*65 + "\n")
print("Write these down to validate your Streamlit demo!")