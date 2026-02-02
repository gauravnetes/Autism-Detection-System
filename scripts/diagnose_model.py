import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import accuracy_score
import os
import glob

# --- MODEL ARCHITECTURE ---
class ConnectivityCNN(nn.Module):
    """Optimized for fMRI connectivity matrices"""
    def __init__(self, dropout=0.3):
        super(ConnectivityCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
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
        x = self.features(x)
        x = self.classifier(x)
        return x


def evaluate_model(model_path, data_path):
    """Evaluate a single model file"""
    # Load data
    data = torch.load(data_path, weights_only=False)
    X = data['X']
    y = data['y']
    val_idx = data['val_idx']
    
    if isinstance(val_idx, list):
        val_idx = torch.tensor(val_idx)
    
    X_val = X[val_idx]
    y_val = y[val_idx]
    
    val_dataset = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Load model
    device = torch.device('cpu')
    model = ConnectivityCNN(dropout=0.3).to(device)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        return None, str(e)
    
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            probs = torch.sigmoid(outputs)
            preds = probs > 0.5
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    
    # Get class distribution of predictions
    control_count = sum(1 for p in all_preds if p == 0)
    autism_count = sum(1 for p in all_preds if p == 1)
    
    return {
        'accuracy': accuracy,
        'control_preds': control_count,
        'autism_preds': autism_count,
        'total': len(all_preds),
        'avg_prob': np.mean(all_probs)
    }, None


def find_all_models():
    """Find all .pth and .pt model files"""
    print("="*70)
    print("SEARCHING FOR MODEL FILES")
    print("="*70)
    
    # Search patterns
    patterns = [
        '*.pth',
        '*.pt',
        'models/*.pth',
        'models/*.pt',
        'checkpoints/*.pth',
        'checkpoints/*.pt',
        '**/*.pth',  # Recursive search
    ]
    
    model_files = set()
    for pattern in patterns:
        files = glob.glob(pattern, recursive=True)
        model_files.update(files)
    
    # Filter out data files
    model_files = [f for f in model_files if 'data' not in f.lower() 
                   and os.path.isfile(f)]
    
    print(f"Found {len(model_files)} potential model files:\n")
    for f in sorted(model_files):
        size_mb = os.path.getsize(f) / (1024 * 1024)
        print(f"  - {f} ({size_mb:.2f} MB)")
    
    return sorted(model_files)


def main():
    data_path = 'pytorch_data/data_fisher_z.pt'
    
    print("="*70)
    print("MODEL DIAGNOSTIC TOOL")
    print("="*70)
    print("Finding which model actually achieved 64.4% accuracy...")
    print()
    
    # Find all models
    model_files = find_all_models()
    
    if not model_files:
        print("\n❌ No model files found!")
        print("\nPlease check:")
        print("  1. Are you in the correct directory?")
        print("  2. What's the exact filename of your 64.4% model?")
        print("  3. Run: dir *.pth  (or ls *.pth on Linux/Mac)")
        return
    
    print("\n" + "="*70)
    print("TESTING ALL MODELS")
    print("="*70)
    
    results = []
    
    for model_path in model_files:
        print(f"\nTesting: {model_path}")
        result, error = evaluate_model(model_path, data_path)
        
        if error:
            print(f"  ❌ Error: {error}")
            continue
        
        if result:
            acc = result['accuracy']
            print(f"  Accuracy: {acc:.4f} ({acc*100:.2f}%)")
            print(f"  Predictions: {result['control_preds']} Control, {result['autism_preds']} Autism")
            print(f"  Avg probability: {result['avg_prob']:.4f}")
            
            results.append({
                'file': model_path,
                'accuracy': acc,
                **result
            })
    
    # Summary
    if results:
        print("\n" + "="*70)
        print("SUMMARY - ALL MODELS RANKED")
        print("="*70)
        print(f"{'Rank':<6} {'Accuracy':<12} {'Model File'}")
        print("-" * 70)
        
        results.sort(key=lambda x: x['accuracy'], reverse=True)
        
        for i, r in enumerate(results, 1):
            acc = r['accuracy']
            symbol = "🏆" if i == 1 else "✓" if acc > 0.60 else "⚠️" if acc > 0.55 else "❌"
            print(f"{i:<6} {acc:.4f} ({acc*100:.2f}%)  {symbol} {r['file']}")
        
        print("\n" + "="*70)
        print("DIAGNOSIS")
        print("="*70)
        
        best = results[0]
        
        if best['accuracy'] >= 0.644:
            print(f"✅ FOUND IT! Use this model:")
            print(f"   {best['file']}")
            print(f"   Accuracy: {best['accuracy']:.4f} ({best['accuracy']*100:.2f}%)")
        elif best['accuracy'] >= 0.60:
            print(f"✓ Best model found: {best['file']}")
            print(f"  Accuracy: {best['accuracy']:.4f} ({best['accuracy']*100:.2f}%)")
            print("\n  This is below 64.4%. Possible reasons:")
            print("  1. The 64.4% model wasn't saved")
            print("  2. It was evaluated on different data")
            print("  3. It used test-time augmentation or ensembling")
        else:
            print("❌ No good models found!")
            print("\nPossible issues:")
            print("  1. Models are from different preprocessing method")
            print(f"     Current data: {data_path}")
            print("  2. Models were trained on different train/val split")
            print("  3. Need to retrain from scratch")
            
            print("\nTo retrain with proper tracking:")
            print("  python train_cnn.py")
    else:
        print("\n❌ Could not evaluate any models!")
        print("Check that the model architecture matches")


if __name__ == "__main__":
    main()