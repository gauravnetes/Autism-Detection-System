"""
XAI (Explainable AI) Utilities
Shared functions for all explainability methods
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
import seaborn as sns
from typing import Tuple, Optional, Dict, Any
import cv2
from PIL import Image
import warnings

warnings.filterwarnings('ignore')


class ConnectivityCNN(nn.Module):
    """Model architecture matching the production model"""
    def __init__(self, dropout=0.2):
        super(ConnectivityCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=False), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=False), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=False), nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def get_activation_maps(self, x: torch.Tensor, layer_idx: int = -2) -> torch.Tensor:
        """Get activation maps from a specific layer"""
        activations = []
        
        def hook_fn(module, input, output):
            activations.append(output.detach())
        
        # Get the specified layer
        if layer_idx < 0:
            layer = list(self.features.children())[layer_idx]
        else:
            layer = list(self.features.children())[layer_idx]
        
        hook = layer.register_forward_hook(hook_fn)
        with torch.no_grad():
            _ = self.features(x)
        hook.remove()
        
        return activations[0] if activations else None


def load_model(model_path: str, device: str = 'cpu') -> ConnectivityCNN:
    """
    Load the trained model
    
    Args:
        model_path: Path to model weights
        device: Device to load model on ('cpu' or 'cuda')
    
    Returns:
        Loaded model in evaluation mode
    """
    model = ConnectivityCNN(dropout=0.2)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        print(f"Warning: Could not load model weights: {e}")
    
    model.to(device)
    model.eval()
    return model


def preprocess_input(matrix: np.ndarray, target_size: Tuple[int, int] = (64, 64)) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Preprocess input matrix to model input format
    
    Args:
        matrix: Input connectivity matrix (HxW)
        target_size: Target size for the model
    
    Returns:
        Tuple of (preprocessed tensor, resized original for reference)
    """
    # Ensure matrix is 2D
    if len(matrix.shape) == 3:
        matrix = matrix.squeeze()
    
    # Resize to target size
    original_size = matrix.shape
    resized = cv2.resize(matrix.astype(np.float32), target_size, interpolation=cv2.INTER_LINEAR)
    
    # Normalize
    resized = (resized - resized.min()) / (resized.max() - resized.min() + 1e-8)
    
    # Convert to tensor
    tensor = torch.tensor(resized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    
    return tensor, resized


def get_prediction(model: nn.Module, input_tensor: torch.Tensor, device: str = 'cpu') -> Dict[str, float]:
    """
    Get model prediction
    
    Args:
        model: Neural network model
        input_tensor: Input tensor (1, 1, H, W)
        device: Device to run on
    
    Returns:
        Dictionary with prediction details
    """
    input_tensor = input_tensor.to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output).item()
    
    return {
        'probability': prob,
        'prediction': 'Control' if prob > 0.5 else 'Autism',
        'confidence': max(prob, 1 - prob),
        'logit': output.item()
    }


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Normalize heatmap to 0-1 range"""
    h_min = heatmap.min()
    h_max = heatmap.max()
    
    if h_max - h_min < 1e-8:
        return np.zeros_like(heatmap)
    
    return (heatmap - h_min) / (h_max - h_min)


def colormap_heatmap(heatmap: np.ndarray, cmap: str = 'jet', alpha: float = 0.6) -> np.ndarray:
    """
    Convert heatmap to RGB using colormap
    
    Args:
        heatmap: Normalized heatmap (0-1)
        cmap: Colormap name
        alpha: Alpha transparency
    
    Returns:
        RGB image
    """
    norm = Normalize(vmin=0, vmax=1)
    cmap_obj = cm.get_cmap(cmap)
    
    rgba = cmap_obj(norm(heatmap))
    rgb = rgba[..., :3]
    
    return rgb


def overlay_heatmap_on_matrix(matrix: np.ndarray, heatmap: np.ndarray, 
                             cmap: str = 'hot', alpha: float = 0.5) -> np.ndarray:
    """
    Overlay heatmap on connectivity matrix
    
    Args:
        matrix: Original connectivity matrix (normalized 0-1)
        heatmap: Heatmap to overlay (normalized 0-1)
        cmap: Colormap
        alpha: Blend factor
    
    Returns:
        Overlay image as numpy array
    """
    # Convert matrix to grayscale RGB
    matrix_rgb = np.stack([matrix] * 3, axis=-1)
    
    # Convert heatmap to RGB
    heatmap_rgb = colormap_heatmap(heatmap, cmap=cmap)
    
    # Blend
    overlay = (1 - alpha) * matrix_rgb + alpha * heatmap_rgb
    overlay = np.clip(overlay, 0, 1)
    
    return overlay


def visualize_heatmap(heatmap: np.ndarray, title: str = "Heatmap", 
                     cmap: str = 'hot', figsize: Tuple[int, int] = (6, 5)) -> plt.Figure:
    """
    Create a nice visualization of heatmap
    
    Args:
        heatmap: Heatmap to visualize (can be any range)
        title: Title for the plot
        cmap: Colormap to use
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Normalize
    hm_norm = normalize_heatmap(heatmap)
    
    # Plot
    im = ax.imshow(hm_norm, cmap=cmap, origin='upper')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Brain Region X')
    ax.set_ylabel('Brain Region Y')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Importance Score', rotation=270, labelpad=15)
    
    plt.tight_layout()
    return fig


def visualize_comparison(original: np.ndarray, heatmap: np.ndarray, 
                        title1: str = "Original", title2: str = "Attribution",
                        cmap: str = 'hot') -> plt.Figure:
    """
    Create side-by-side comparison visualization
    
    Args:
        original: Original matrix
        heatmap: Heatmap to compare
        title1: Title for original
        title2: Title for heatmap
        cmap: Colormap
    
    Returns:
        Matplotlib figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original
    sns.heatmap(original, cmap='coolwarm', cbar=True, ax=ax1, xticklabels=False, yticklabels=False)
    ax1.set_title(title1, fontweight='bold')
    
    # Heatmap
    hm_norm = normalize_heatmap(heatmap)
    sns.heatmap(hm_norm, cmap=cmap, cbar=True, ax=ax2, xticklabels=False, yticklabels=False)
    ax2.set_title(title2, fontweight='bold')
    
    plt.tight_layout()
    return fig


def upscale_heatmap(heatmap: np.ndarray, original_shape: Tuple[int, int], 
                   interpolation: str = 'bilinear') -> np.ndarray:
    """
    Upscale heatmap to original matrix size
    
    Args:
        heatmap: Small heatmap from model
        original_shape: Original matrix shape
        interpolation: Interpolation method
    
    Returns:
        Upscaled heatmap
    """
    if heatmap.shape == original_shape:
        return heatmap
    
    if interpolation == 'bilinear':
        upscaled = cv2.resize(heatmap, (original_shape[1], original_shape[0]), 
                             interpolation=cv2.INTER_LINEAR)
    else:
        upscaled = cv2.resize(heatmap, (original_shape[1], original_shape[0]), 
                             interpolation=cv2.INTER_NEAREST)
    
    return upscaled


def get_roi_importance(heatmap: np.ndarray, num_regions: int = 10) -> Dict[int, float]:
    """
    Get importance scores for top ROI regions
    
    Args:
        heatmap: Heatmap matrix
        num_regions: Number of top regions to extract
    
    Returns:
        Dictionary mapping region index to importance score
    """
    # Flatten and get top indices
    flat_hm = heatmap.flatten()
    top_indices = np.argsort(flat_hm)[-num_regions:][::-1]
    
    roi_importance = {}
    for rank, idx in enumerate(top_indices):
        roi_importance[int(idx)] = {
            'score': float(flat_hm[idx]),
            'rank': rank + 1,
            'percentage': float(flat_hm[idx] / flat_hm[top_indices].sum() * 100)
        }
    
    return roi_importance


def create_ablation_matrix(original: np.ndarray, ablation_region: Tuple[int, int, int, int],
                          method: str = 'zero') -> np.ndarray:
    """
    Create ablated version of matrix
    
    Args:
        original: Original matrix
        ablation_region: (x1, y1, x2, y2) region to ablate
        method: 'zero', 'mean', or 'random'
    
    Returns:
        Ablated matrix
    """
    ablated = original.copy()
    x1, y1, x2, y2 = ablation_region
    
    if method == 'zero':
        ablated[y1:y2, x1:x2] = 0
    elif method == 'mean':
        ablated[y1:y2, x1:x2] = original.mean()
    elif method == 'random':
        ablated[y1:y2, x1:x2] = np.random.normal(original.mean(), original.std(), 
                                                  (y2-y1, x2-x1))
    
    return ablated


def calculate_sensitivity(model: nn.Module, input_tensor: torch.Tensor, 
                         original_pred: float, ablation_region: Tuple[int, int, int, int],
                         device: str = 'cpu') -> float:
    """
    Calculate sensitivity to ablation
    
    Args:
        model: Neural network model
        input_tensor: Input tensor
        original_pred: Original prediction value
        ablation_region: Region to ablate
        device: Device
    
    Returns:
        Sensitivity score (change in prediction)
    """
    # Get ablated prediction
    ablated_input = input_tensor.clone()
    
    # Ablate region (zero out)
    x1, y1, x2, y2 = ablation_region
    ablated_input[0, 0, y1:y2, x1:x2] = 0
    
    ablated_input = ablated_input.to(device)
    
    with torch.no_grad():
        ablated_output = model(ablated_input)
        ablated_pred = torch.sigmoid(ablated_output).item()
    
    sensitivity = abs(original_pred - ablated_pred)
    return sensitivity


def print_xai_info():
    """Print information about XAI methods"""
    info = """
    ╔════════════════════════════════════════════════════════════════════╗
    ║               XAI (Explainable AI) Methods Available              ║
    ╠════════════════════════════════════════════════════════════════════╣
    ║ 1. Grad-CAM: Attention maps showing important brain regions       ║
    ║ 2. Saliency Maps: Pixel-level gradient-based importance           ║
    ║ 3. Integrated Gradients: Attribution from baseline to input       ║
    ║ 4. SHAP: Game-theoretic feature importance                        ║
    ║ 5. Feature Ablation: Impact of removing regions                   ║
    ╚════════════════════════════════════════════════════════════════════╝
    """
    print(info)
