import numpy as np
import torch
import torch.nn as nn
import os  # <--- Added this missing import!
from torch.utils.data import DataLoader, Dataset

# 1. LOAD LABELS TO INSPECT
print("--- INSPECTING LABELS ---")
try:
    y_test = np.load('processed_data/y_labels_2d.npy')
    print(f"Shape of y_test: {y_test.shape}")
    print(f"Unique values in y_test: {np.unique(y_test)}")
except Exception as e:
    print(e)
    exit()

# 2. DATASET WITH AUTO-FIX
# Standard ABIDE: 1 = Autism, 2 = Control
# We map: 2 -> 0 (Control), 1 -> 1 (Autism)
class FixedDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        
        # THE FIX: 
        # If label is 2, make it 0. If label is 1, keep it 1.
        y_fixed = np.where(y == 2, 0, y) 
        self.y = torch.tensor(y_fixed, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0), self.y[idx]

# 3. RUN MODEL
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
target_file = 'best_diagnostic_model.pth'

# Architecture
class DiagnosticCNN(nn.Module):
    def __init__(self):
        super(DiagnosticCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

if __name__ == "__main__":
    if os.path.exists(target_file):
        print("\n--- LOADING MODEL & RUNNING TEST ---")
        X_test = np.load('processed_data/X_matrices.npy') 
        dataset = FixedDataset(X_test, y_test)
        loader = DataLoader(dataset, batch_size=32)
        
        model = DiagnosticCNN().to(device)
        model.load_state_dict(torch.load(target_file, map_location=device))
        model.eval()
        
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                probs = torch.sigmoid(model(images))
                predicted = (probs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        acc = 100 * correct / total
        print(f"✅ FINAL ACCURACY: {acc:.2f}%")
        
        if 67.0 < acc < 68.5:
            print("🎉 CONFIRMED! This is exactly the model you need.")
    else:
        print(f"File not found: {target_file}")