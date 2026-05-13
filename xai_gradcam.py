"""
Grad-CAM: Gradient-weighted Class Activation Maps
Visualizes which brain regions are important for predictions
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
from xai_utils import normalize_heatmap, visualize_heatmap, upscale_heatmap


class GradCAMExplainer:
    """
    Grad-CAM explainer for CNN models
    
    Produces attention maps showing which parts of the input most influence the prediction
    """
    
    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None, 
                 device: str = 'cpu'):
        """
        Initialize Grad-CAM explainer
        
        Args:
            model: Neural network model
            target_layer: Layer to compute activation maps from (uses last conv layer if None)
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.model.eval()
        
        # Use last Conv2d layer if not specified
        if target_layer is None:
            # Find last Conv2d layer
            conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
            target_layer = conv_layers[-1] if conv_layers else None
        
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        # Hooks are registered only for the duration of generate_cam() so they do not
        # remain on the shared model (persistent backward hooks + inplace ops break autograd).
    
    def _forward_hook(self, module, input, output):
        """Forward hook to capture activations"""
        self.activations = output.detach()
    
    def _backward_hook(self, module, grad_input, grad_output):
        """Backward hook to capture gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor: torch.Tensor, target_class: Optional[int] = None,
                    eigen_smooth: bool = True) -> np.ndarray:
        """
        Generate Class Activation Map
        
        Args:
            input_tensor: Input image tensor (1, 1, H, W)
            target_class: Target class (0=Control, 1=Autism). If None, uses predicted class
            eigen_smooth: Apply smoothing to CAM
        
        Returns:
            CAM as numpy array
        """
        input_tensor = input_tensor.to(self.device)
        
        handles = []
        if self.target_layer is not None:
            handles.append(self.target_layer.register_forward_hook(self._forward_hook))
            handles.append(self.target_layer.register_full_backward_hook(self._backward_hook))
        
        try:
            # Forward pass
            self.model.eval()
            with torch.enable_grad():
                input_tensor.requires_grad_(True)
                output = self.model(input_tensor)
                
                # Determine target class
                if target_class is None:
                    target_class = (torch.sigmoid(output) > 0.5).long().item()
                
                # Get target score (probability)
                if target_class == 1:
                    target_score = torch.sigmoid(output)
                else:
                    target_score = 1 - torch.sigmoid(output)
                
                # Backward pass
                self.model.zero_grad()
                target_score.backward()
        finally:
            for h in handles:
                h.remove()
        
        # Generate CAM
        if self.activations is None or self.gradients is None:
            return np.zeros((input_tensor.shape[2], input_tensor.shape[3]))
        
        # Get weights (average pooling of gradients)
        gradients = self.gradients[0, :, :, :]  # (C, H, W)
        weights = gradients.mean(dim=[1, 2])  # (C,)
        
        # Weighted sum of activations
        activations = self.activations[0, :, :, :]  # (C, H, W)
        cam = (weights.view(-1, 1, 1) * activations).sum(dim=0)  # (H, W)
        
        # ReLU to get only positive contributions
        cam = torch.nn.functional.relu(cam)
        
        # Normalize
        cam = cam.cpu().numpy()
        cam = normalize_heatmap(cam)
        
        # Smoothing (optional)
        if eigen_smooth:
            cam = self._eigen_smooth(cam)
        
        return cam
    
    def _eigen_smooth(self, cam: np.ndarray, n_samples: int = 50) -> np.ndarray:
        """
        Smooth CAM using eigenvalue sampling
        
        Args:
            cam: Original CAM
            n_samples: Number of samples for smoothing
        
        Returns:
            Smoothed CAM
        """
        # Simple averaging smoothing
        smoothed_cam = np.zeros_like(cam)
        
        for _ in range(n_samples):
            noise = np.random.normal(0, 0.15, cam.shape)
            smoothed_cam += normalize_heatmap(cam + noise)
        
        smoothed_cam /= n_samples
        return smoothed_cam
    
    def visualize_cam(self, original_matrix: np.ndarray, cam: np.ndarray,
                     title: str = "Grad-CAM Heatmap") -> plt.Figure:
        """
        Visualize Grad-CAM overlay
        
        Args:
            original_matrix: Original connectivity matrix
            cam: Grad-CAM heatmap
            title: Plot title
        
        Returns:
            Matplotlib figure
        """
        # Upscale CAM to original size if needed
        if cam.shape != original_matrix.shape:
            cam = upscale_heatmap(cam, original_matrix.shape)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Original matrix
        im1 = axes[0].imshow(original_matrix, cmap='coolwarm')
        axes[0].set_title('Original Matrix', fontweight='bold')
        axes[0].set_xlabel('Brain Region X')
        axes[0].set_ylabel('Brain Region Y')
        plt.colorbar(im1, ax=axes[0], label='Connectivity')
        
        # Grad-CAM
        im2 = axes[1].imshow(cam, cmap='hot')
        axes[1].set_title('Grad-CAM Heatmap', fontweight='bold')
        axes[1].set_xlabel('Brain Region X')
        axes[1].set_ylabel('Brain Region Y')
        plt.colorbar(im2, ax=axes[1], label='Importance')
        
        # Overlay
        overlay = (0.6 * original_matrix + 0.4 * cam)
        im3 = axes[2].imshow(overlay, cmap='magma')
        axes[2].set_title('Overlay (60% Original + 40% Grad-CAM)', fontweight='bold')
        axes[2].set_xlabel('Brain Region X')
        axes[2].set_ylabel('Brain Region Y')
        plt.colorbar(im3, ax=axes[2], label='Combined')
        
        plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        return fig
    
    def get_top_regions(self, cam: np.ndarray, num_regions: int = 10,
                       region_size: int = 5) -> list:
        """
        Get top important regions from CAM
        
        Args:
            cam: Grad-CAM heatmap
            num_regions: Number of regions to extract
            region_size: Size of each region
        
        Returns:
            List of (x, y, importance) tuples
        """
        # Find peak regions
        h, w = cam.shape
        regions = []
        
        for i in range(h - region_size):
            for j in range(w - region_size):
                region_importance = cam[i:i+region_size, j:j+region_size].sum()
                regions.append((j, i, region_importance))
        
        # Sort by importance
        regions.sort(key=lambda x: x[2], reverse=True)
        
        return regions[:num_regions]
    
    def explain(self, input_tensor: torch.Tensor, original_matrix: np.ndarray,
               target_class: Optional[int] = None) -> dict:
        """
        Complete explanation pipeline
        
        Args:
            input_tensor: Input tensor
            original_matrix: Original connectivity matrix
            target_class: Target class
        
        Returns:
            Dictionary with explanation data
        """
        # Generate CAM
        cam = self.generate_cam(input_tensor, target_class=target_class)
        
        # Get top regions
        top_regions = self.get_top_regions(cam, num_regions=10)
        
        # Get prediction
        with torch.no_grad():
            output = self.model(input_tensor.to(self.device))
            prob = torch.sigmoid(output).item()
        
        return {
            'cam': cam,
            'top_regions': top_regions,
            'prediction': prob,
            'original_matrix': original_matrix,
            'method': 'Grad-CAM'
        }


def demo_gradcam(model_path: str = 'ensemble_model_2_low_dropout.pth',
                input_matrix: Optional[np.ndarray] = None):
    """
    Demo function to test Grad-CAM
    
    Args:
        model_path: Path to model weights
        input_matrix: Input matrix (if None, creates random)
    """
    import torch
    from xai_utils import load_model, preprocess_input
    
    print("Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(model_path, device=device.type)
    
    if input_matrix is None:
        print("Creating random input matrix...")
        input_matrix = np.random.randn(64, 64)
    
    print("Preprocessing input...")
    input_tensor, resized = preprocess_input(input_matrix)
    
    print("Initializing Grad-CAM...")
    gradcam = GradCAMExplainer(model, device=device.type)
    
    print("Generating CAM...")
    explanation = gradcam.explain(input_tensor, resized)
    
    print(f"Prediction: {explanation['prediction']:.4f}")
    print(f"Top regions: {explanation['top_regions'][:5]}")
    
    # Visualize
    fig = gradcam.visualize_cam(resized, explanation['cam'])
    plt.show()
    
    return explanation
