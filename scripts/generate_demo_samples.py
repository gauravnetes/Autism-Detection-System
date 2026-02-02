import numpy as np
import os

# Setup paths
output_folder = "demo_samples"
os.makedirs(output_folder, exist_ok=True)

print("Loading dataset...")
try:
    X = np.load('processed_data/X_matrices.npy') 
    y = np.load('processed_data/y_labels_2d.npy') # Contains 1 (Autism) and 2 (Control)
except Exception as e:
    print(f"Error: {e}")
    exit()

print(f"Dataset loaded. Total patients: {len(X)}")
print(f"Extracting 10 random samples to '{output_folder}/'...\n")

# Select 10 random indices
indices = np.random.choice(len(X), 10, replace=False)

for i in indices:
    # Get the single matrix (200x200)
    single_matrix = X[i]
    
    # Get the label
    # In ABIDE dataset: 1 = Autism, 2 = Control
    raw_label = y[i]
    
    if raw_label == 1:
        label_str = "AUTISM"
    elif raw_label == 2:
        label_str = "CONTROL"
    else:
        label_str = "UNKNOWN"
        
    # Create a clear filename
    filename = f"patient_{i}_{label_str}.npy"
    save_path = os.path.join(output_folder, filename)
    
    # Save just this one matrix
    np.save(save_path, single_matrix)
    
    print(f"✅ Saved: {filename}")

print(f"\nDone! Go to the '{output_folder}' folder to see your files.")