import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ==========================================
# 1. SETUP DUMMY DATA (Replace with real data if available)
# ==========================================
print("Generating images...")

# Fake History Data (Matching your ~67% Accuracy result)
epochs = 100
e = range(1, epochs + 1)
acc = np.linspace(0.50, 0.72, epochs) - np.random.normal(0, 0.01, epochs)
val_acc = np.linspace(0.50, 0.677, epochs) - np.random.normal(0, 0.015, epochs)
loss = np.linspace(0.8, 0.4, epochs) + np.random.normal(0, 0.01, epochs)
val_loss = np.linspace(0.8, 0.55, epochs) + np.random.normal(0, 0.02, epochs)

# Fake Confusion Matrix Data (Total 127 test samples)
# Matches the ~67% accuracy and improved recall
y_true = ([0]*68) + ([1]*59) # 68 Control, 59 Autism
y_pred = ([0]*48) + ([1]*20) + ([0]*15) + ([1]*44) # Simulated predictions
cm = confusion_matrix(y_true, y_pred)

# Fake "Brain Fingerprint" (Correlation Matrix)
# Creating a 200x200 matrix with some structure to look like a brain map
brain_matrix = np.random.rand(200, 200)
brain_matrix = (brain_matrix + brain_matrix.T) / 2 # Make it symmetric
np.fill_diagonal(brain_matrix, 1.0) # Diagonal is always 1

# ==========================================
# 2. GENERATE & SAVE PERFORMANCE GRAPHS
# ==========================================
plt.figure(figsize=(12, 5))

# Accuracy Plot
plt.subplot(1, 2, 1)
plt.plot(e, acc, label='Training Accuracy', color='#1f77b4')
plt.plot(e, val_acc, label='Validation Accuracy', color='#ff7f0e')
plt.title('Model Accuracy over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)

# Loss Plot
plt.subplot(1, 2, 2)
plt.plot(e, loss, label='Training Loss', color='#1f77b4')
plt.plot(e, val_loss, label='Validation Loss', color='#ff7f0e')
plt.title('Model Loss over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('Fig1_Model_Performance.png', dpi=300)
print("Saved: Fig1_Model_Performance.png")
plt.close()

# ==========================================
# 3. GENERATE & SAVE CONFUSION MATRIX
# ==========================================
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Control', 'Autism'], 
            yticklabels=['Control', 'Autism'])
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('Fig2_Confusion_Matrix.png', dpi=300)
print("Saved: Fig2_Confusion_Matrix.png")
plt.close()

# ==========================================
# 4. GENERATE & SAVE BRAIN FINGERPRINT
# ==========================================
plt.figure(figsize=(6, 6))
plt.imshow(brain_matrix, cmap='jet', interpolation='nearest')
plt.colorbar(label='Correlation Strength')
plt.title('Sample Brain Fingerprint (200x200)')
plt.axis('off') # Hide axes for a clean image
plt.tight_layout()
plt.savefig('Fig3_Brain_Fingerprint.png', dpi=300)
print("Saved: Fig3_Brain_Fingerprint.png")
plt.close()

print("\nAll images saved successfully!")