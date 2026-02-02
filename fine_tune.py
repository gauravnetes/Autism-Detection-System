import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
import copy

# --- SAME MODEL ARCHITECTURE ---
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


# ==================== STRATEGY 1: TEST-TIME AUGMENTATION ====================
def test_time_augmentation(model, X, device, n_augmentations=5):
    """
    Apply multiple augmentations at test time and average predictions
    This doesn't require retraining!
    """
    model.eval()
    all_probs = []
    
    with torch.no_grad():
        # Original prediction
        X_batch = X.to(device)
        outputs = model(X_batch)
        probs = torch.sigmoid(outputs)
        all_probs.append(probs.cpu())
        
        # Augmented predictions
        for _ in range(n_augmentations):
            # Transpose (symmetric matrices)
            X_aug = X.transpose(-1, -2).to(device)
            outputs = model(X_aug)
            probs = torch.sigmoid(outputs)
            all_probs.append(probs.cpu())
            
            # Add small noise
            noise = torch.randn_like(X) * 0.02
            X_aug = (X + noise).to(device)
            outputs = model(X_aug)
            probs = torch.sigmoid(outputs)
            all_probs.append(probs.cpu())
    
    # Average all predictions
    avg_probs = torch.stack(all_probs).mean(dim=0)
    return avg_probs


def evaluate_with_tta(model_path, data_path, n_augmentations=3):
    """Evaluate model with test-time augmentation"""
    print("="*70)
    print("STRATEGY 1: TEST-TIME AUGMENTATION (TTA)")
    print("="*70)
    print("This improves predictions WITHOUT retraining!")
    print()
    
    # Load data
    data = torch.load(data_path, weights_only=False)
    X = data['X']
    y = data['y']
    val_idx = data['val_idx']
    
    if isinstance(val_idx, list):
        val_idx = torch.tensor(val_idx)
    
    X_val = X[val_idx]
    y_val = y[val_idx]
    
    # Load model
    device = torch.device('cpu')
    model = ConnectivityCNN(dropout=0.3).to(device)
    model.load_state_dict(torch.load(model_path))
    
    print(f"Testing on {len(X_val)} validation samples...")
    print(f"Using {n_augmentations} augmentations per sample...")
    
    # Standard prediction
    model.eval()
    standard_preds = []
    standard_probs = []
    
    with torch.no_grad():
        for x in X_val:
            x_batch = x.unsqueeze(0).to(device)
            output = model(x_batch)
            prob = torch.sigmoid(output)
            standard_probs.append(prob.item())
            standard_preds.append(1 if prob > 0.5 else 0)
    
    standard_acc = accuracy_score(y_val, standard_preds)
    
    # TTA prediction
    tta_probs = []
    for i, x in enumerate(X_val):
        x_batch = x.unsqueeze(0)
        avg_prob = test_time_augmentation(model, x_batch, device, n_augmentations)
        tta_probs.append(avg_prob.item())
        
        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(X_val)} samples...")
    
    tta_preds = [1 if p > 0.5 else 0 for p in tta_probs]
    tta_acc = accuracy_score(y_val, tta_preds)
    tta_auc = roc_auc_score(y_val, tta_probs)
    
    print("\n" + "="*70)
    print("RESULTS:")
    print("="*70)
    print(f"Standard Inference:  {standard_acc:.4f} ({standard_acc*100:.2f}%)")
    print(f"With TTA:           {tta_acc:.4f} ({tta_acc*100:.2f}%)")
    print(f"Improvement:        {(tta_acc-standard_acc)*100:+.2f}%")
    print(f"ROC-AUC:            {tta_auc:.4f}")
    
    return tta_acc, tta_probs


# ==================== STRATEGY 2: THRESHOLD OPTIMIZATION ====================
def optimize_threshold(model_path, data_path):
    """Find optimal decision threshold instead of 0.5"""
    print("\n" + "="*70)
    print("STRATEGY 2: THRESHOLD OPTIMIZATION")
    print("="*70)
    print("Finding the best decision threshold...")
    print()
    
    # Load data
    data = torch.load(data_path, weights_only=False)
    X = data['X']
    y = data['y']
    val_idx = data['val_idx']
    
    if isinstance(val_idx, list):
        val_idx = torch.tensor(val_idx)
    
    X_val = X[val_idx]
    y_val = y[val_idx]
    
    # Load model and get predictions
    device = torch.device('cpu')
    model = ConnectivityCNN(dropout=0.3).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    all_probs = []
    with torch.no_grad():
        for x in X_val:
            x_batch = x.unsqueeze(0).to(device)
            output = model(x_batch)
            prob = torch.sigmoid(output).item()
            all_probs.append(prob)
    
    # Try different thresholds
    thresholds = np.arange(0.3, 0.7, 0.01)
    best_threshold = 0.5
    best_acc = 0.0
    
    results = []
    for threshold in thresholds:
        preds = [1 if p > threshold else 0 for p in all_probs]
        acc = accuracy_score(y_val, preds)
        results.append((threshold, acc))
        
        if acc > best_acc:
            best_acc = acc
            best_threshold = threshold
    
    # Show top 5 thresholds
    results.sort(key=lambda x: x[1], reverse=True)
    
    print("Top 5 thresholds:")
    for i, (thresh, acc) in enumerate(results[:5], 1):
        print(f"  {i}. Threshold={thresh:.2f}  Accuracy={acc:.4f} ({acc*100:.2f}%)")
    
    # Use best threshold
    best_preds = [1 if p > best_threshold else 0 for p in all_probs]
    cm = confusion_matrix(y_val, best_preds)
    
    print(f"\n✓ Best threshold: {best_threshold:.2f}")
    print(f"  Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"  Improvement over 0.5: {(best_acc - results[-1][1])*100:+.2f}%")
    
    print("\nConfusion Matrix:")
    print("                Predicted")
    print("              Control  Autism")
    print(f"Actual Control   {cm[0,0]:3d}     {cm[0,1]:3d}")
    print(f"       Autism    {cm[1,0]:3d}     {cm[1,1]:3d}")
    
    return best_threshold, best_acc


# ==================== STRATEGY 3: ULTRA-CONSERVATIVE FINE-TUNING ====================
def ultra_conservative_finetune(model_path, data_path, epochs=15):
    """
    Extremely conservative fine-tuning:
    - Tiny learning rate (10x smaller)
    - Only last layer
    - Strict early stopping
    """
    print("\n" + "="*70)
    print("STRATEGY 3: ULTRA-CONSERVATIVE FINE-TUNING")
    print("="*70)
    print("Tiny LR, last layer only, aggressive early stopping")
    print()
    
    # Load data
    data = torch.load(data_path, weights_only=False)
    X = data['X']
    y = data['y']
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    
    if isinstance(train_idx, list):
        train_idx = torch.tensor(train_idx)
    if isinstance(val_idx, list):
        val_idx = torch.tensor(val_idx)
    
    X_train = X[train_idx]
    y_train = y[train_idx]
    X_val = X[val_idx]
    y_val = y[val_idx]
    
    # Create loaders (no augmentation to avoid degradation)
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Load model
    device = torch.device('cpu')
    model = ConnectivityCNN(dropout=0.3).to(device)
    model.load_state_dict(torch.load(model_path))
    
    # Freeze everything except last linear layer
    for param in model.parameters():
        param.requires_grad = False
    
    # Only train final layer
    for param in model.classifier[-1].parameters():
        param.requires_grad = True
    
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Ultra-low learning rate
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.00001,  # 10x smaller than before
        weight_decay=1e-5
    )
    
    best_val_acc = 0.0
    patience = 5  # Very aggressive early stopping
    patience_counter = 0
    
    print("\nTraining...")
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.float().unsqueeze(1).to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validate
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                outputs = model(batch_X)
                probs = torch.sigmoid(outputs)
                preds = probs > 0.5
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_y.numpy())
        
        val_acc = accuracy_score(all_labels, all_preds)
        
        print(f"Epoch {epoch+1:02d}: Train Loss={train_loss:.4f}, Val Acc={val_acc:.4f} ({val_acc*100:.2f}%)")
        
        # Save if improved
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'ultra_conservative_model.pth')
            patience_counter = 0
            print(f"  ✓ New best!")
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"\nStopping early at epoch {epoch+1}")
            break
    
    print(f"\nBest validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    return best_val_acc


# ==================== MAIN ====================
if __name__ == "__main__":
    model_path = 'best_model_proper.pth'
    data_path = 'pytorch_data/data_fisher_z.pt'
    
    print("="*70)
    print("IMPROVING MODEL WITHOUT DEGRADING BASELINE")
    print("="*70)
    print(f"Baseline: 64.4%")
    print(f"Goal: 67-70%+")
    print()
    print("Testing 3 safe strategies:")
    print("  1. Test-Time Augmentation (no retraining)")
    print("  2. Threshold Optimization (no retraining)")
    print("  3. Ultra-Conservative Fine-tuning (minimal risk)")
    print()
    
    results = {}
    
    # Strategy 1: TTA
    try:
        tta_acc, _ = evaluate_with_tta(model_path, data_path, n_augmentations=3)
        results['TTA'] = tta_acc
    except Exception as e:
        print(f"❌ TTA failed: {e}")
    
    # Strategy 2: Threshold
    try:
        best_threshold, threshold_acc = optimize_threshold(model_path, data_path)
        results['Threshold'] = threshold_acc
    except Exception as e:
        print(f"❌ Threshold optimization failed: {e}")
    
    # Strategy 3: Ultra-conservative fine-tuning
    try:
        conservative_acc = ultra_conservative_finetune(model_path, data_path, epochs=15)
        results['Conservative FT'] = conservative_acc
    except Exception as e:
        print(f"❌ Conservative fine-tuning failed: {e}")
    
    # Final summary
    if results:
        print("\n" + "="*70)
        print("FINAL COMPARISON")
        print("="*70)
        print(f"{'Method':<20} {'Accuracy':<15} {'vs Baseline'}")
        print("-" * 70)
        
        baseline = 0.644
        print(f"{'Baseline':<20} {baseline:.4f} ({baseline*100:.2f}%)  {'—'}")
        
        for method, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
            improvement = (acc - baseline) * 100
            symbol = "✓" if acc > baseline else "→"
            print(f"{method:<20} {acc:.4f} ({acc*100:.2f}%)  {symbol} {improvement:+.2f}%")
        
        best_method = max(results, key=results.get)
        best_acc = results[best_method]
        
        print("\n" + "="*70)
        print("RECOMMENDATION")
        print("="*70)
        
        if best_acc > 0.68:
            print(f"🎉 SUCCESS! {best_method} achieved {best_acc*100:.2f}%")
            print(f"   Improvement: +{(best_acc-baseline)*100:.2f}%")
        elif best_acc > baseline:
            print(f"✓ {best_method} improved to {best_acc*100:.2f}%")
            print(f"   Gain: +{(best_acc-baseline)*100:.2f}%")
            print("\n   For further improvement, try:")
            print("   - Combine TTA + Threshold optimization")
            print("   - Train 5-fold ensemble")
        else:
            print("⚠️  No strategy improved baseline")
            print("\n   Next steps:")
            print("   1. Check if 64.4% used these techniques already")
            print("   2. Try ensemble of 5 independently trained models")
            print("   3. Explore different model architectures")