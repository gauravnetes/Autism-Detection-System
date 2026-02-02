import numpy as np
import torch
import torch.nn as nn
import os
from torch.utils.data import DataLoader, Dataset

# 1. DATASET WITH INVERTED FIX
class FixedDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        
        # STANDARD MAPPING (LabelEncoder style)
        # Class 1 (Autism) -> 0
        # Class 2 (Control) -> 1
        y_fixed = np.where(y == 1, 0, 1) 
        
        self.y = torch.tensor(y_fixed, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0), self.y[idx]

# 2. RUN MODEL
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
        print(f"Testing {target_file} with Standard Mapping (1->0, 2->1)...")
        
        try:
            X_test = np.load('processed_data/X_matrices.npy') 
            y_test = np.load('processed_data/y_labels_2d.npy')
            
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
            print(f"📊 ACCURACY: {acc:.2f}%")
            
            if acc > 60:
                print("✅ Found it! The labels were just flipped.")
            else:
                print("Note: If accuracy is still ~50%, this model might be an early checkpoint.")
                
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Model file not found.")
        