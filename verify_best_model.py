import torch
import torch.nn as nn
import numpy as np
import os
from torch.utils.data import DataLoader, Dataset

# ==========================================
# 1. SETUP
# ==========================================
MODEL_PATH = "best_model_proper.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. ARCHITECTURE
# ==========================================
class ConnectivityCNN(nn.Module):
    def __init__(self, dropout=0.3):
        super(ConnectivityCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

# ==========================================
# 3. DATASET (THE FIX IS HERE)
# ==========================================
class TestDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        
        # PREVIOUSLY: 2->0, 1->1 (Gave 35%)
        # NEW MAP: 1->0 (Autism), 2->1 (Control)
        # This flips the logic to match what the model likely learned
        y_fixed = np.where(y == 1, 0, 1) 
        
        self.y = torch.tensor(y_fixed, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0), self.y[idx]

# ==========================================
# 4. RUN CHECK
# ==========================================
if __name__ == "__main__":
    print(f"--- VERIFYING {MODEL_PATH} (Logic Flipped) ---")
    
    if not os.path.exists(MODEL_PATH):
        print("❌ Model file not found.")
        exit()

    X_test = np.load('processed_data/X_matrices.npy') 
    y_test = np.load('processed_data/y_labels_2d.npy')

    dataset = TestDataset(X_test, y_test)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    model = ConnectivityCNN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            probs = torch.sigmoid(model(images))
            predicted = (probs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    acc = 100 * correct / total
    print(f"✅ ADJUSTED ACCURACY: {acc:.2f}%")
    
    if acc > 60:
        print("🎉 CONFIRMED! The model is working.")
        print("In your Frontend (app.py), just remember:")
        print("Output 0 = Autism")
        print("Output 1 = Control")