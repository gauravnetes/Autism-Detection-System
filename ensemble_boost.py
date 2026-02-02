import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
import copy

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


def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def train_single_model(X_train, y_train, X_val, y_val, seed, dropout=0.3, 
                       lr=0.001, epochs=40, model_name='model'):
    """Train a single model with specific hyperparameters"""
    
    set_seed(seed)
    
    print(f"\n{'='*70}")
    print(f"Training Model: {model_name} (seed={seed})")
    print(f"{'='*70}")
    
    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Initialize model
    device = torch.device('cpu')
    model = ConnectivityCNN(dropout=dropout).to(device)
    
    # Training setup
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=7
    )
    
    best_val_acc = 0.0
    patience_counter = 0
    patience = 15
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.float().unsqueeze(1).to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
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
        
        scheduler.step(train_loss)
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch+1:02d}: Train Loss={train_loss:.4f}, Val Acc={val_acc:.4f}")
        
        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Load best weights
    model.load_state_dict(best_model_state)
    
    print(f"✓ Best validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    
    # Save model
    torch.save(model.state_dict(), f'ensemble_{model_name}.pth')
    
    return model, best_val_acc


def get_predictions(model, X, device):
    """Get probability predictions from a model"""
    model.eval()
    probs = []
    
    with torch.no_grad():
        for x in X:
            x_batch = x.unsqueeze(0).to(device)
            output = model(x_batch)
            prob = torch.sigmoid(output).item()
            probs.append(prob)
    
    return np.array(probs)


def ensemble_predict(models, X, device, method='average'):
    """
    Ensemble prediction from multiple models
    
    Args:
        models: List of trained models
        X: Input data
        device: torch device
        method: 'average' or 'vote'
    """
    all_probs = []
    
    for model in models:
        probs = get_predictions(model, X, device)
        all_probs.append(probs)
    
    all_probs = np.array(all_probs)  # Shape: (n_models, n_samples)
    
    if method == 'average':
        # Average probabilities
        ensemble_probs = all_probs.mean(axis=0)
    elif method == 'vote':
        # Majority voting
        votes = (all_probs > 0.5).astype(int)
        ensemble_probs = votes.mean(axis=0)
    
    return ensemble_probs


def train_ensemble(data_path='pytorch_data/data_fisher_z.pt', n_models=5):
    """
    Train an ensemble of models with different configurations
    """
    
    print("="*70)
    print("ENSEMBLE MODEL TRAINING")
    print("="*70)
    print(f"Training {n_models} diverse models...")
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
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    
    # Different configurations for diversity
    configs = [
        {'seed': 42, 'dropout': 0.3, 'lr': 0.001, 'name': 'model_1_baseline'},
        {'seed': 123, 'dropout': 0.2, 'lr': 0.001, 'name': 'model_2_low_dropout'},
        {'seed': 456, 'dropout': 0.4, 'lr': 0.0005, 'name': 'model_3_high_dropout'},
        {'seed': 789, 'dropout': 0.3, 'lr': 0.0015, 'name': 'model_4_high_lr'},
        {'seed': 999, 'dropout': 0.25, 'lr': 0.0008, 'name': 'model_5_balanced'},
    ]
    
    models = []
    individual_accs = []
    
    # Train each model
    for i, config in enumerate(configs[:n_models], 1):
        print(f"\n{'='*70}")
        print(f"TRAINING MODEL {i}/{n_models}")
        print(f"{'='*70}")
        
        model, acc = train_single_model(
            X_train, y_train, X_val, y_val,
            seed=config['seed'],
            dropout=config['dropout'],
            lr=config['lr'],
            epochs=40,
            model_name=config['name']
        )
        
        models.append(model)
        individual_accs.append(acc)
    
    # Evaluate ensemble
    print("\n" + "="*70)
    print("ENSEMBLE EVALUATION")
    print("="*70)
    
    device = torch.device('cpu')
    
    # Individual model results
    print("\nIndividual Model Performance:")
    for i, (config, acc) in enumerate(zip(configs[:n_models], individual_accs), 1):
        print(f"  Model {i} ({config['name']}): {acc:.4f} ({acc*100:.2f}%)")
    
    avg_individual = np.mean(individual_accs)
    print(f"\nAverage individual accuracy: {avg_individual:.4f} ({avg_individual*100:.2f}%)")
    
    # Ensemble predictions (averaging)
    print("\nEnsemble Predictions (Probability Averaging):")
    ensemble_probs = ensemble_predict(models, X_val, device, method='average')
    ensemble_preds = (ensemble_probs > 0.5).astype(int)
    ensemble_acc = accuracy_score(y_val, ensemble_preds)
    ensemble_auc = roc_auc_score(y_val, ensemble_probs)
    
    print(f"  Accuracy: {ensemble_acc:.4f} ({ensemble_acc*100:.2f}%)")
    print(f"  ROC-AUC: {ensemble_auc:.4f}")
    print(f"  Improvement over avg: {(ensemble_acc - avg_individual)*100:+.2f}%")
    
    # Try majority voting
    print("\nEnsemble Predictions (Majority Voting):")
    vote_probs = ensemble_predict(models, X_val, device, method='vote')
    vote_preds = (vote_probs > 0.5).astype(int)
    vote_acc = accuracy_score(y_val, vote_preds)
    
    print(f"  Accuracy: {vote_acc:.4f} ({vote_acc*100:.2f}%)")
    
    # Use best method
    best_method = 'average' if ensemble_acc >= vote_acc else 'vote'
    best_acc = max(ensemble_acc, vote_acc)
    best_preds = ensemble_preds if best_method == 'average' else vote_preds
    
    # Detailed results
    cm = confusion_matrix(y_val, best_preds)
    
    print("\n" + "="*70)
    print("FINAL ENSEMBLE RESULTS")
    print("="*70)
    print(f"Best method: {best_method.upper()}")
    print(f"Ensemble accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"Improvement over best individual: {(best_acc - max(individual_accs))*100:+.2f}%")
    
    print("\nClassification Report:")
    print(classification_report(y_val, best_preds, 
                                target_names=['Control', 'Autism'],
                                digits=4))
    
    print("\nConfusion Matrix:")
    print("                Predicted")
    print("              Control  Autism")
    print(f"Actual Control   {cm[0,0]:3d}     {cm[0,1]:3d}")
    print(f"       Autism    {cm[1,0]:3d}     {cm[1,1]:3d}")
    
    # Interpretation
    print("\n" + "="*70)
    print("INTERPRETATION")
    print("="*70)
    
    baseline = 0.6142  # Current best single model
    
    if best_acc >= 0.70:
        print(f"🎉 EXCELLENT! Achieved target 70%+!")
        print(f"   Improvement from baseline: +{(best_acc - baseline)*100:.2f}%")
    elif best_acc >= 0.67:
        print(f"✅ GREAT! Achieved {best_acc*100:.2f}%")
        print(f"   Improvement from baseline: +{(best_acc - baseline)*100:.2f}%")
        print("   Very close to 70% target!")
    elif best_acc > baseline:
        print(f"✓ IMPROVED! From {baseline*100:.2f}% to {best_acc*100:.2f}%")
        print(f"   Gain: +{(best_acc - baseline)*100:.2f}%")
        print("\n   For further improvement:")
        print("   - Train more models (7-10 in ensemble)")
        print("   - Add test-time augmentation to ensemble")
        print("   - Optimize decision threshold")
    else:
        print(f"⚠️  Ensemble didn't improve over baseline ({baseline*100:.2f}%)")
        print("   The single best model might already be optimal for this data")
    
    return models, best_acc, best_method


def load_and_evaluate_ensemble(data_path='pytorch_data/data_fisher_z.pt', n_models=5):
    """Load pre-trained ensemble models and evaluate"""
    
    print("="*70)
    print("LOADING ENSEMBLE MODELS")
    print("="*70)
    
    # Load data
    data = torch.load(data_path, weights_only=False)
    X = data['X']
    y = data['y']
    val_idx = data['val_idx']
    
    if isinstance(val_idx, list):
        val_idx = torch.tensor(val_idx)
    
    X_val = X[val_idx]
    y_val = y[val_idx]
    
    # Load models
    device = torch.device('cpu')
    models = []
    
    model_names = [
        'model_1_baseline',
        'model_2_low_dropout',
        'model_3_high_dropout',
        'model_4_high_lr',
        'model_5_balanced'
    ]
    
    for name in model_names[:n_models]:
        try:
            model = ConnectivityCNN(dropout=0.3).to(device)
            model.load_state_dict(torch.load(f'ensemble_{name}.pth'))
            models.append(model)
            print(f"✓ Loaded {name}")
        except FileNotFoundError:
            print(f"⚠️  Could not find ensemble_{name}.pth")
    
    if not models:
        print("\n❌ No ensemble models found. Run training first!")
        return
    
    print(f"\nLoaded {len(models)} models")
    
    # Ensemble prediction
    ensemble_probs = ensemble_predict(models, X_val, device, method='average')
    ensemble_preds = (ensemble_probs > 0.5).astype(int)
    ensemble_acc = accuracy_score(y_val, ensemble_preds)
    
    print(f"\nEnsemble Accuracy: {ensemble_acc:.4f} ({ensemble_acc*100:.2f}%)")
    
    return ensemble_acc


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='train', 
                        choices=['train', 'eval'],
                        help='Train new ensemble or evaluate existing')
    parser.add_argument('--n_models', type=int, default=5,
                        help='Number of models in ensemble')
    args = parser.parse_args()
    
    data_path = 'pytorch_data/data_fisher_z.pt'
    
    if args.mode == 'train':
        models, best_acc, method = train_ensemble(data_path, n_models=args.n_models)
        
        print("\n" + "="*70)
        print("ENSEMBLE TRAINING COMPLETE")
        print("="*70)
        print(f"Saved {args.n_models} models with prefix 'ensemble_'")
        print(f"Best ensemble accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
        print(f"\nTo use this ensemble in your code:")
        print("  python ensemble_boost.py --mode eval")
        
    elif args.mode == 'eval':
        acc = load_and_evaluate_ensemble(data_path, n_models=args.n_models)