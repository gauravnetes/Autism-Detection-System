import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix

# --- SIMPLE BUT EFFECTIVE MODEL ---
class ConnectivityCNN(nn.Module):
    """Optimized for fMRI connectivity matrices"""
    def __init__(self, dropout=0.3):
        super(ConnectivityCNN, self).__init__()
        
        self.features = nn.Sequential(
            # 200x200 -> 100x100
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # 100x100 -> 50x50
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # 50x50 -> 25x25
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # 25x25 -> 13x13
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),  # Fixed size output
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

def train_model(data_path='pytorch_data/data_fisher_z.pt', epochs=50):
    """
    Train with properly prepared data
    """
    
    print("="*60)
    print("TRAINING WITH PROPERLY PREPARED DATA")
    print("="*60)
    
    # 1. Load data
    print("\n1. Loading prepared data...")
    data = torch.load(data_path, weights_only=False)  # Safe for our own data files
    
    X = data['X']
    y = data['y']
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    
    # Convert indices to tensors if they're lists
    if isinstance(train_idx, list):
        train_idx = torch.tensor(train_idx)
    if isinstance(val_idx, list):
        val_idx = torch.tensor(val_idx)
    
    X_train = X[train_idx]
    y_train = y[train_idx]
    X_val = X[val_idx]
    y_val = y[val_idx]
    
    print(f"   Train: {len(X_train)} samples")
    print(f"   Val: {len(X_val)} samples")
    print(f"   Data range: [{X.min():.4f}, {X.max():.4f}]")
    print(f"   Train class balance: Control={sum(y_train==0)}, Autism={sum(y_train==1)}")
    
    # 2. Create datasets and loaders
    print("\n2. Creating data loaders...")
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # 3. Initialize model
    print("\n3. Initializing model...")
    device = torch.device('cpu')
    model = ConnectivityCNN(dropout=0.3).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Model parameters: {total_params:,}")
    
    # 4. Training setup
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=7
    )
    
    # 5. Training loop
    print("\n4. Training...")
    best_val_acc = 0.0
    patience_counter = 0
    patience = 15
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.float().unsqueeze(1).to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            preds = torch.sigmoid(outputs) > 0.5
            train_correct += (preds == batch_y).sum().item()
            train_total += batch_y.size(0)
        
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y_tensor = batch_y.float().unsqueeze(1).to(device)
                
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y_tensor)
                val_loss += loss.item()
                
                probs = torch.sigmoid(outputs)
                preds = probs > 0.5
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_y.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Learning rate scheduling
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        
        # Print progress
        if epoch % 5 == 0 or val_acc > best_val_acc:
            print(f"Epoch {epoch+1:03d}: "
                  f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f} | "
                  f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
            
            if old_lr != new_lr:
                print(f"  → LR reduced: {old_lr:.6f} -> {new_lr:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model_proper.pth')
            patience_counter = 0
            print(f"  ✓ New best: {val_acc:.4f}")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
        
        # Stop if overfitting detected
        if train_acc > 0.95 and val_acc < 0.60:
            print(f"\n⚠️  Overfitting detected at epoch {epoch+1}")
            print(f"   Train: {train_acc:.4f}, Val: {val_acc:.4f}")
            break
    
    # 6. Load best model and final evaluation
    print("\n5. Final evaluation...")
    model.load_state_dict(torch.load('best_model_proper.pth'))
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
    
    # Calculate metrics
    final_acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds)
    
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Best Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.1f}%)")
    print(f"Final Validation Accuracy: {final_acc:.4f} ({final_acc*100:.1f}%)")
    print(f"ROC-AUC: {auc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, 
                                target_names=['Control', 'Autism'],
                                digits=4))
    
    print("\nConfusion Matrix:")
    print("                Predicted")
    print("              Control  Autism")
    print(f"Actual Control   {cm[0,0]:3d}     {cm[0,1]:3d}")
    print(f"       Autism    {cm[1,0]:3d}     {cm[1,1]:3d}")
    
    # Save confusion matrix + ROC (for reports / thesis)
    try:
        import os
        os.makedirs("artifacts", exist_ok=True)
        from evaluation_plots import save_confusion_and_roc

        save_confusion_and_roc(
            np.asarray(all_labels),
            np.asarray(all_probs),
            np.asarray(all_preds).astype(np.int64),
            "artifacts",
            prefix="cnn_val",
        )
        print("\nSaved evaluation figures:")
        print("   artifacts/cnn_val_confusion_matrix.png")
        print("   artifacts/cnn_val_roc_curve.png")
    except Exception as e:
        print(f"\nNote: could not save evaluation plots: {e}")
    
    # Interpretation
    print("\n" + "="*60)
    print("INTERPRETATION")
    print("="*60)
    
    if best_val_acc >= 0.70:
        print("✅ EXCELLENT! Target achieved (70%+)")
        print("   The proper data preprocessing made the difference!")
    elif best_val_acc >= 0.65:
        print("✓ GOOD! Close to target (65-70%)")
        print("   Consider:")
        print("   - K-fold cross-validation for more robust estimate")
        print("   - Ensemble methods for final 3-5% boost")
    elif best_val_acc >= 0.60:
        print("⚠️  MODERATE (60-65%)")
        print("   This is above baseline but room for improvement")
        print("   Try: Different preprocessing or larger model")
    else:
        print("❌ Still struggling (<60%)")
        print("   May need to revisit data preprocessing pipeline")
    
    return model, history, best_val_acc

if __name__ == "__main__":
    # Try all three preprocessing methods
    methods = [
        ('fisher_z', 'pytorch_data/data_fisher_z.pt'),
        ('standardized', 'pytorch_data/data_standardized.pt'),
        ('original', 'pytorch_data/data_original.pt'),
    ]
    
    results = {}
    
    for method_name, data_path in methods:
        print(f"\n{'='*60}")
        print(f"TESTING: {method_name.upper()}")
        print(f"{'='*60}")
        
        try:
            model, history, best_acc = train_model(data_path, epochs=50)
            results[method_name] = best_acc
        except FileNotFoundError:
            print(f"⚠️  {data_path} not found. Run data preparation first!")
            continue
        except Exception as e:
            print(f"❌ Error with {method_name}: {e}")
            continue
    
    # Summary
    if results:
        print("\n" + "="*60)
        print("SUMMARY: BEST PREPROCESSING METHOD")
        print("="*60)
        for method, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
            print(f"{method:15s}: {acc:.4f} ({acc*100:.1f}%)")
        
        best_method = max(results, key=results.get)
        print(f"\n🏆 Use '{best_method}' preprocessing for best results!")