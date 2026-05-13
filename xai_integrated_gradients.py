"""
Integrated Gradients: Attribution from Baseline to Input
Shows cumulative importance across input space
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
from xai_utils import normalize_heatmap, upscale_heatmap, visualize_comparison

try:
    from captum.attr import IntegratedGradients, LayerIntegratedGradients
    from captum.attr import visualization as viz
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False


class IntegratedGradientsExplainer:
    """
    Integrated Gradients explainer using cumulative gradient information
    
    Shows how each feature contributes to the prediction when changing from baseline
    """
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Initialize Integrated Gradients explainer
        
        Args:
            model: Neural network model
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.model.eval()
        
        if CAPTUM_AVAILABLE:
            # Wrapper to get probability instead of logit
            self.ig = IntegratedGradients(self._model_wrapper)
        else:
            self.ig = None
    
    def _model_wrapper(self, x: torch.Tensor) -> torch.Tensor:
        """Wrapper to convert logit to probability"""
        output = self.model(x)
        return torch.sigmoid(output)
    
    def compute_integrated_gradients(self, input_tensor: torch.Tensor,
                                     baseline: Optional[torch.Tensor] = None,
                                     n_steps: int = 50,
                                     target_class: Optional[int] = None) -> np.ndarray:
        """
        Compute integrated gradients
        
        Args:
            input_tensor: Input tensor (1, 1, H, W)
            baseline: Baseline tensor (if None, uses zeros)
            n_steps: Number of integration steps
            target_class: Target class (0 or 1)
        
        Returns:
            Attribution map as numpy array
        """
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)
        
        input_tensor = input_tensor.detach().to(self.device)
        baseline = baseline.detach().to(self.device)
        
        if CAPTUM_AVAILABLE and self.ig is not None:
            # Use captum's implementation
            attr = self.ig.attribute(input_tensor, baselines=baseline, n_steps=n_steps,
                                    target=0)  # target=0 for binary classification
            attribution = torch.abs(attr[0, 0, :, :]).detach().cpu().numpy()
        else:
            # Manual implementation
            attribution = self._manual_integrated_gradients(
                input_tensor, baseline, n_steps, target_class
            )
        
        attribution = normalize_heatmap(attribution)
        return attribution
    
    def _manual_integrated_gradients(self, input_tensor: torch.Tensor,
                                     baseline: torch.Tensor,
                                     n_steps: int,
                                     target_class: Optional[int] = None) -> np.ndarray:
        """
        Manual implementation of integrated gradients
        
        Args:
            input_tensor: Input tensor
            baseline: Baseline tensor
            n_steps: Number of steps
            target_class: Target class
        
        Returns:
            Attribution map
        """
        integrated_grads = np.zeros(input_tensor.shape[2:])
        
        for step in range(n_steps):
            # Interpolate between baseline and input
            alpha = step / n_steps
            interpolated = baseline + alpha * (input_tensor - baseline)
            interpolated.requires_grad_(True)
            
            # Forward pass
            output = self.model(interpolated)
            
            # Determine target
            if target_class is None:
                target_class = (torch.sigmoid(output) > 0.5).long().item()
            
            # Get target score
            if target_class == 1:
                target_score = torch.sigmoid(output)
            else:
                target_score = 1 - torch.sigmoid(output)
            
            # Backward pass
            self.model.zero_grad()
            target_score.backward()
            
            # Accumulate gradients
            grads = interpolated.grad[0, 0, :, :].detach().cpu().numpy()
            integrated_grads += grads
        
        # Scale by input difference
        input_diff = (input_tensor - baseline)[0, 0, :, :].detach().cpu().numpy()
        integrated_grads = integrated_grads / n_steps * input_diff
        
        return np.abs(integrated_grads)
    
    def compute_layer_integrated_gradients(self, input_tensor: torch.Tensor,
                                          target_layer: Optional[nn.Module] = None,
                                          baseline: Optional[torch.Tensor] = None,
                                          n_steps: int = 50) -> np.ndarray:
        """
        Compute integrated gradients for a specific layer
        
        Args:
            input_tensor: Input tensor
            target_layer: Layer to compute gradients for
            baseline: Baseline tensor
            n_steps: Number of integration steps
        
        Returns:
            Layer-wise attribution map
        """
        if target_layer is None:
            # Use last conv layer
            conv_layers = [m for m in self.model.modules() if isinstance(m, nn.Conv2d)]
            target_layer = conv_layers[-1] if conv_layers else None
        
        if target_layer is None:
            return np.zeros(input_tensor.shape[2:])
        
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)
        
        input_tensor = input_tensor.to(self.device)
        baseline = baseline.to(self.device)
        
        if CAPTUM_AVAILABLE:
            lig = LayerIntegratedGradients(self._model_wrapper, target_layer)
            attr = lig.attribute(input_tensor, baselines=baseline, n_steps=n_steps,
                                target=0)
            attribution = torch.abs(attr).mean(dim=1)[0, 0, :, :].detach().cpu().numpy()
        else:
            attribution = np.zeros((input_tensor.shape[2], input_tensor.shape[3]))
        
        attribution = normalize_heatmap(attribution)
        return attribution
    
    def compute_neuron_importance(self, input_tensor: torch.Tensor,
                                  baseline: Optional[torch.Tensor] = None,
                                  n_steps: int = 30) -> dict:
        """
        Compute per-neuron importance scores
        
        Args:
            input_tensor: Input tensor
            baseline: Baseline tensor
            n_steps: Number of steps
        
        Returns:
            Dictionary with neuron importance scores
        """
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)
        
        input_tensor = input_tensor.to(self.device).requires_grad_(True)
        baseline = baseline.to(self.device)
        
        neuron_scores = {}
        
        for step in range(n_steps):
            alpha = step / n_steps
            interpolated = baseline + alpha * (input_tensor - baseline)
            interpolated.requires_grad_(True)
            
            # Forward pass through features
            features_out = self.model.features(interpolated)
            
            # Get gradients for each neuron
            total_loss = features_out.sum()
            total_loss.backward()
            
            grads = interpolated.grad.detach().cpu().numpy()
            
            for i in range(grads.shape[0]):
                if f'sample_{i}' not in neuron_scores:
                    neuron_scores[f'sample_{i}'] = 0
                neuron_scores[f'sample_{i}'] += np.abs(grads[i]).mean()
        
        # Normalize
        for key in neuron_scores:
            neuron_scores[key] /= n_steps
        
        return neuron_scores
    
    def visualize_attribution(self, original_matrix: np.ndarray, attribution: np.ndarray,
                             title: str = "Integrated Gradients") -> plt.Figure:
        """
        Visualize integrated gradients attribution
        
        Args:
            original_matrix: Original connectivity matrix
            attribution: Attribution map
            title: Plot title
        
        Returns:
            Matplotlib figure
        """
        if attribution.shape != original_matrix.shape:
            attribution = upscale_heatmap(attribution, original_matrix.shape)
        
        return visualize_comparison(original_matrix, attribution,
                                   title1="Original Matrix",
                                   title2=title,
                                   cmap='viridis')
    
    def get_attribution_regions(self, attribution: np.ndarray,
                               num_regions: int = 15) -> list:
        """
        Extract regions from attribution map
        
        Args:
            attribution: Attribution map
            num_regions: Number of regions to extract
        
        Returns:
            List of (x, y, importance) tuples
        """
        h, w = attribution.shape
        regions = []
        
        # Get top attribution values
        for i in range(h):
            for j in range(w):
                regions.append((j, i, attribution[i, j]))
        
        regions.sort(key=lambda x: x[2], reverse=True)
        return regions[:num_regions]
    
    def explain(self, input_tensor: torch.Tensor, original_matrix: np.ndarray,
               baseline: Optional[torch.Tensor] = None,
               include_layer_ig: bool = True) -> dict:
        """
        Complete explanation pipeline
        
        Args:
            input_tensor: Input tensor
            original_matrix: Original connectivity matrix
            baseline: Baseline tensor
            include_layer_ig: Include layer-wise integrated gradients
        
        Returns:
            Dictionary with explanation data
        """
        # Compute integrated gradients
        attr = self.compute_integrated_gradients(input_tensor, baseline=baseline)
        
        # Optionally compute layer-wise
        layer_attr = None
        if include_layer_ig:
            layer_attr = self.compute_layer_integrated_gradients(
                input_tensor, baseline=baseline
            )
        
        # Get top regions
        top_regions = self.get_attribution_regions(attr, num_regions=10)
        
        # Get prediction
        with torch.no_grad():
            output = self.model(input_tensor.to(self.device))
            prob = torch.sigmoid(output).item()
        
        return {
            'attribution': attr,
            'layer_attribution': layer_attr,
            'top_regions': top_regions,
            'prediction': prob,
            'original_matrix': original_matrix,
            'method': 'Integrated Gradients'
        }


def demo_integrated_gradients(model_path: str = 'ensemble_model_2_low_dropout.pth',
                             input_matrix: Optional[np.ndarray] = None):
    """
    Demo function to test Integrated Gradients
    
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
    
    print("Initializing Integrated Gradients...")
    explainer = IntegratedGradientsExplainer(model, device=device.type)
    
    print("Computing integrated gradients...")
    explanation = explainer.explain(input_tensor, resized)
    
    print(f"Prediction: {explanation['prediction']:.4f}")
    print(f"Top attribution regions: {explanation['top_regions'][:5]}")
    
    return explanation
