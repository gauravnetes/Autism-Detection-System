import numpy as np
import torch
import os
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
DATA_DIR = 'processed_data'
OUTPUT_DIR = 'pytorch_data'

def prepare_connectivity_data_properly():
    """
    Properly prepare fMRI connectivity matrices for PyTorch
    WITHOUT losing numerical precision
    """
    
    print("="*60)
    print("PROPER DATA PREPARATION FOR CONNECTIVITY MATRICES")
    print("="*60)
    
    # 1. Load the numpy data
    print("\n1. Loading .npy files...")
    X_path = os.path.join(DATA_DIR, 'X_matrices.npy')
    y_path = os.path.join(DATA_DIR, 'y_labels_2d.npy')
    
    if not os.path.exists(X_path):
        print(f"❌ Error: {X_path} not found!")
        return
    
    X = np.load(X_path)
    y = np.load(y_path)
    
    print(f"   Loaded X shape: {X.shape}")
    print(f"   Loaded y shape: {y.shape}")
    
    # 2. Data validation
    print("\n2. Validating data...")
    print(f"   X dtype: {X.dtype}")
    print(f"   X range: [{X.min():.6f}, {X.max():.6f}]")
    print(f"   X mean: {X.mean():.6f}, std: {X.std():.6f}")
    print(f"   Unique labels: {np.unique(y)}")
    print(f"   Label counts: {np.bincount(y)}")
    
    # Check for issues
    if np.isnan(X).any():
        print("   ⚠️  WARNING: NaN values detected!")
        X = np.nan_to_num(X, nan=0.0)
        print("   → Replaced NaN with 0")
    
    if np.isinf(X).any():
        print("   ⚠️  WARNING: Inf values detected!")
        X = np.nan_to_num(X, posinf=1.0, neginf=-1.0)
        print("   → Clipped Inf values")
    
    # 3. Fix labels (convert 1,2 to 0,1)
    print("\n3. Fixing labels...")
    if set(np.unique(y)) == {1, 2}:
        print("   Labels are 1,2 → converting to 0,1")
        y = y - 1  # Convert 1,2 to 0,1
        print(f"   New labels: {np.unique(y)}")
        print(f"   Control (0): {sum(y==0)}, Autism (1): {sum(y==1)}")
    elif set(np.unique(y)) == {0, 1}:
        print("   ✓ Labels already 0,1")
    else:
        print(f"   ❌ ERROR: Unexpected label values: {np.unique(y)}")
        return
    
    # 4. Check matrix properties
    print("\n4. Checking connectivity matrix properties...")
    sample_matrix = X[0] if len(X.shape) == 3 else X[0, 0]
    
    # Check symmetry
    is_symmetric = np.allclose(sample_matrix, sample_matrix.T, rtol=1e-5)
    print(f"   Symmetric: {is_symmetric}")
    
    # Check diagonal
    diag_mean = np.mean(np.diag(sample_matrix))
    print(f"   Diagonal mean: {diag_mean:.6f}")
    
    # Check if values are in correlation range
    if X.min() >= -1.1 and X.max() <= 1.1:
        print("   ✓ Values in correlation range [-1, 1]")
    else:
        print(f"   ⚠️  Values outside typical correlation range")
    
    # 5. Reshape if needed
    print("\n5. Preparing tensor format...")
    if len(X.shape) == 3:
        # Shape is (N, 200, 200) → need (N, 1, 200, 200)
        X = X[:, np.newaxis, :, :]
        print(f"   Reshaped to: {X.shape}")
    elif len(X.shape) == 4:
        print(f"   Already 4D: {X.shape}")
    else:
        print(f"   ❌ ERROR: Unexpected shape: {X.shape}")
        return
    
    # 6. Convert to PyTorch tensors
    print("\n6. Converting to PyTorch tensors...")
    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).long()
    
    print(f"   X_tensor: {X_tensor.shape}, dtype={X_tensor.dtype}")
    print(f"   y_tensor: {y_tensor.shape}, dtype={y_tensor.dtype}")
    
    # 7. Apply preprocessing
    print("\n7. Applying preprocessing...")
    
    # Method 1: Fisher Z-transformation (recommended for correlation matrices)
    print("   Applying Fisher Z-transformation...")
    X_fisher = X_tensor.clone()
    X_fisher = torch.clamp(X_fisher, -0.999, 0.999)  # Avoid arctanh(±1) = ±inf
    X_fisher = torch.atanh(X_fisher)
    X_fisher = torch.nan_to_num(X_fisher, nan=0.0, posinf=3.0, neginf=-3.0)
    
    print(f"   Fisher-Z range: [{X_fisher.min():.4f}, {X_fisher.max():.4f}]")
    print(f"   Fisher-Z mean: {X_fisher.mean():.4f}, std: {X_fisher.std():.4f}")
    
    # Method 2: Standardization per sample
    print("   Computing standardized version...")
    X_std = X_tensor.clone()
    X_flat = X_std.view(X_std.shape[0], -1)
    means = X_flat.mean(dim=1, keepdim=True)
    stds = X_flat.std(dim=1, keepdim=True)
    stds = torch.where(stds == 0, torch.ones_like(stds), stds)
    X_flat_std = (X_flat - means) / stds
    X_std = X_flat_std.view(X_std.shape)
    
    print(f"   Standardized range: [{X_std.min():.4f}, {X_std.max():.4f}]")
    
    # 8. Create train/val splits (stratified)
    print("\n8. Creating train/validation splits...")
    
    # Split indices (not data) to maintain correspondence
    indices = np.arange(len(X_tensor))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, stratify=y_tensor.numpy(), random_state=42
    )
    
    print(f"   Train: {len(train_idx)} samples")
    print(f"   Val: {len(val_idx)} samples")
    
    # 9. Save processed data
    print("\n9. Saving processed data...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Convert numpy arrays to python types for train/val indices
    train_idx_list = train_idx.tolist()
    val_idx_list = val_idx.tolist()
    
    # Save original (no preprocessing)
    torch.save({
        'X': X_tensor,
        'y': y_tensor,
        'train_idx': train_idx_list,
        'val_idx': val_idx_list
    }, os.path.join(OUTPUT_DIR, 'data_original.pt'))
    print(f"   ✓ Saved: {OUTPUT_DIR}/data_original.pt")
    
    # Save Fisher-Z transformed
    torch.save({
        'X': X_fisher,
        'y': y_tensor,
        'train_idx': train_idx_list,
        'val_idx': val_idx_list
    }, os.path.join(OUTPUT_DIR, 'data_fisher_z.pt'))
    print(f"   ✓ Saved: {OUTPUT_DIR}/data_fisher_z.pt")
    
    # Save standardized
    torch.save({
        'X': X_std,
        'y': y_tensor,
        'train_idx': train_idx_list,
        'val_idx': val_idx_list
    }, os.path.join(OUTPUT_DIR, 'data_standardized.pt'))
    print(f"   ✓ Saved: {OUTPUT_DIR}/data_standardized.pt")
    
    # Save metadata
    metadata = {
        'n_samples': len(X_tensor),
        'n_controls': int(sum(y_tensor == 0)),
        'n_autism': int(sum(y_tensor == 1)),
        'matrix_size': X_tensor.shape[2],
        'preprocessing_methods': ['original', 'fisher_z', 'standardized']
    }
    
    import json
    with open(os.path.join(OUTPUT_DIR, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"   ✓ Saved: {OUTPUT_DIR}/metadata.json")
    
    # 10. Create visualization
    print("\n10. Creating visualization samples...")
    visualize_samples(X_tensor, X_fisher, y_tensor, OUTPUT_DIR)
    
    print("\n" + "="*60)
    print("✅ DATA PREPARATION COMPLETE!")
    print("="*60)
    print(f"\nSaved files in: {OUTPUT_DIR}/")
    print("\nTo load in your training script:")
    print("  data = torch.load('pytorch_data/data_fisher_z.pt')")
    print("  X = data['X']")
    print("  y = data['y']")
    print("  train_idx = data['train_idx']")
    print("  val_idx = data['val_idx']")
    print("  X_train = X[train_idx]")
    print("  y_train = y[train_idx]")
    print("  X_val = X[val_idx]")
    print("  y_val = y[val_idx]")
    
    return X_tensor, X_fisher, y_tensor, train_idx, val_idx

def visualize_samples(X_original, X_fisher, y, output_dir):
    """Create comparison visualizations"""
    import matplotlib.pyplot as plt
    
    # Pick one sample from each class
    autism_idx = np.where(y == 1)[0][0]
    control_idx = np.where(y == 0)[0][0]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Autism samples
    axes[0, 0].imshow(X_original[autism_idx, 0], cmap='coolwarm', vmin=-1, vmax=1)
    axes[0, 0].set_title('Autism - Original')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(X_fisher[autism_idx, 0], cmap='coolwarm')
    axes[0, 1].set_title('Autism - Fisher-Z')
    axes[0, 1].axis('off')
    
    axes[0, 2].hist(X_original[autism_idx, 0].flatten(), bins=50, alpha=0.7)
    axes[0, 2].set_title('Autism - Value Distribution')
    
    # Control samples
    axes[1, 0].imshow(X_original[control_idx, 0], cmap='coolwarm', vmin=-1, vmax=1)
    axes[1, 0].set_title('Control - Original')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(X_fisher[control_idx, 0], cmap='coolwarm')
    axes[1, 1].set_title('Control - Fisher-Z')
    axes[1, 1].axis('off')
    
    axes[1, 2].hist(X_original[control_idx, 0].flatten(), bins=50, alpha=0.7)
    axes[1, 2].set_title('Control - Value Distribution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'data_visualization.png'), dpi=150, bbox_inches='tight')
    print(f"   ✓ Saved visualization: {output_dir}/data_visualization.png")
    plt.close()

if __name__ == "__main__":
    # Run the proper data preparation
    X_original, X_fisher, y, train_idx, val_idx = prepare_connectivity_data_properly()
    
    print("\n" + "="*60)
    print("NEXT STEP: Use the prepared data in your training script")
    print("="*60)
    print("\nRecommended: Start with 'data_fisher_z.pt'")
    print("Fisher-Z transformation is standard for correlation matrices")