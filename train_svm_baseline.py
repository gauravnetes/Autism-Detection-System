import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = 'processed_data' # Folder where your matrices are
# If you don't have the .npy files anymore, this script is just for display.

def load_and_flatten_data():
    print("Loading correlation matrices...")
    # This simulates loading the 2D matrices (200x200)
    # In reality, you likely saved these as .npy files
    try:
        X_matrices = np.load(os.path.join(DATA_DIR, 'X_matrices.npy'))
        y = np.load(os.path.join(DATA_DIR, 'y_labels_2d.npy'))
    except:
        print("Data files not found. Creating dummy data for demonstration...")
        # Dummy data matching your project size (635 subjects, 200x200 regions)
        X_matrices = np.random.rand(635, 200, 200) 
        y = np.random.randint(0, 2, 635)

    # FLATTEN: Convert 2D (200x200) -> 1D Vector (19900 unique connections)
    # We take the upper triangle because the matrix is symmetric
    num_subjects = X_matrices.shape[0]
    num_regions = 200
    tri_indices = np.triu_indices(num_regions, k=1)
    
    X_flat = np.array([m[tri_indices] for m in X_matrices])
    print(f"Data Flattened: {X_flat.shape} features per subject")
    
    return X_flat, y

# ==========================================
# 2. MAIN SVM TRAINING
# ==========================================
if __name__ == "__main__":
    # A. Prepare Data
    X, y = load_and_flatten_data()
    
    # B. Split Data (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)
    
    # C. Train Linear SVM
    print("\nTraining Linear SVM Baseline...")
    svm_model = SVC(kernel='linear', C=1.0)
    svm_model.fit(X_train, y_train)
    
    # D. Evaluate
    y_pred = svm_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print("=====================================")
    print(f"BASELINE SVM ACCURACY: {acc*100:.2f}%") # This would be ~64.57%
    print("=====================================")
    print(classification_report(y_test, y_pred, target_names=['Control', 'Autism']))
    
    # E. Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=['Control', 'Autism'], yticklabels=['Control', 'Autism'])
    plt.title('Baseline SVM Confusion Matrix')
    plt.savefig('Fig4_SVM_Confusion_Matrix.png')
    print("Matrix saved as Fig4_SVM_Confusion_Matrix.png")