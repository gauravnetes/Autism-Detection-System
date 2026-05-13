"""
Saliency Maps: Pixel-level gradient-based importance
Shows which input pixels contribute most to the prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
from xai_utils import normalize_heatmap, visualize_comparison, upscale_heatmap


class SaliencyMapExplainer:
    """
    Saliency map explainer using input gradients
    
    Computes the gradient of output with respect to input to identify important pixels
    """
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Initialize Saliency explainer
        
        Args:
            model: Neural network model
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.model.eval()
    
    def compute_saliency(self, input_tensor: torch.Tensor, 
                        target_class: Optional[int] = None,
                        method: str = 'gradient') -> np.ndarray:
        """
        Compute saliency map
        
        Args:
            input_tensor: Input image tensor (1, 1, H, W)
            target_class: Target class (if None, uses predicted class)
            method: 'gradient', 'abs_gradient', or 'squared_gradient'
        
        Returns:
            Saliency map as numpy array
        """
        input_tensor = input_tensor.to(self.device).requires_grad_(True)
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Determine target class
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
        
        # Get gradients
        gradients = input_tensor.grad[0, 0, :, :]  # (H, W)
        
        if method == 'gradient':
            saliency = gradients.detach().cpu().numpy()
        elif method == 'abs_gradient':
            saliency = torch.abs(gradients).detach().cpu().numpy()
        elif method == 'squared_gradient':
            saliency = (gradients ** 2).detach().cpu().numpy()
        else:
            saliency = torch.abs(gradients).detach().cpu().numpy()
        
        # Normalize
        saliency = normalize_heatmap(saliency)
        
        return saliency
    
    def compute_guided_saliency(self, input_tensor: torch.Tensor,
                               target_class: Optional[int] = None) -> np.ndarray:
        """
        Compute guided backpropagation saliency
        
        Args:
            input_tensor: Input tensor
            target_class: Target class
        
        Returns:
            Guided saliency map
        """
        input_tensor = input_tensor.to(self.device).requires_grad_(True)
        
        # Register hooks to suppress negative gradients (clone avoids view+inplace autograd errors)
        def guided_relu_backward(module, grad_in, grad_out):
            g = grad_in[0]
            if g is None:
                return grad_in
            return (torch.clamp(g, min=0).clone(),)
        
        # Store original ReLU backward
        handles = []
        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                handle = module.register_full_backward_hook(guided_relu_backward)
                handles.append(handle)
        
        try:
            # Forward pass
            output = self.model(input_tensor)
            
            # Determine target class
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
            
            # Get gradients
            gradients = torch.abs(input_tensor.grad[0, 0, :, :])
            saliency = gradients.detach().cpu().numpy()
        finally:
            for handle in handles:
                handle.remove()
        
        # Normalize
        saliency = normalize_heatmap(saliency)
        
        return saliency
    
    def compute_integrated_saliency(self, input_tensor: torch.Tensor,
                                   target_class: Optional[int] = None,
                                   n_steps: int = 20) -> np.ndarray:
        """
        Compute integrated saliency (combination of integrated gradients and saliency)
        
        Args:
            input_tensor: Input tensor
            target_class: Target class
            n_steps: Number of integration steps
        
        Returns:
            Integrated saliency map
        """
        # Detach so interpolated paths are leaves (otherwise grads accumulate on input_tensor)
        input_tensor = input_tensor.detach().to(self.device)
        baseline = torch.zeros_like(input_tensor)
        
        integrated_saliency = np.zeros(input_tensor.shape[2:])
        
        for i in range(n_steps):
            # Interpolate
            alpha = i / n_steps
            interpolated = baseline + alpha * (input_tensor - baseline)
            interpolated = interpolated.requires_grad_(True)
            
            # Forward pass
            output = self.model(interpolated)
            
            # Determine target class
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
            gradients = torch.abs(interpolated.grad[0, 0, :, :])
            integrated_saliency += gradients.detach().cpu().numpy()
        
        integrated_saliency /= n_steps
        integrated_saliency = normalize_heatmap(integrated_saliency)
        
        return integrated_saliency
    
    def visualize_saliency(self, original_matrix: np.ndarray, saliency: np.ndarray,
                          title: str = "Saliency Map") -> plt.Figure:
        """
        Visualize saliency map
        
        Args:
            original_matrix: Original connectivity matrix
            saliency: Saliency map
            title: Plot title
        
        Returns:
            Matplotlib figure
        """
        # Upscale if needed
        if saliency.shape != original_matrix.shape:
            saliency = upscale_heatmap(saliency, original_matrix.shape)
        
        return visualize_comparison(original_matrix, saliency, 
                                   title1="Original Matrix",
                                   title2=title,
                                   cmap='hot')
    
    def get_important_regions(self, saliency: np.ndarray, threshold: float = 0.7,
                             min_size: int = 3) -> list:
        """
        Extract important regions from saliency map
        
        Args:
            saliency: Saliency map
            threshold: Importance threshold (0-1)
            min_size: Minimum region size
        
        Returns:
            List of important regions
        """
        # Get regions above threshold
        important = saliency > threshold
        
        regions = []
        visited = np.zeros_like(important, dtype=bool)
        
        for i in range(saliency.shape[0]):
            for j in range(saliency.shape[1]):
                if important[i, j] and not visited[i, j]:
                    # BFS to find connected region
                    region = self._flood_fill(important, visited, i, j)
                    
                    if len(region) >= min_size:
                        region_saliency = np.array([saliency[r[0], r[1]] for r in region])
                        regions.append({
                            'pixels': region,
                            'mean_saliency': region_saliency.mean(),
                            'size': len(region)
                        })
        
        # Sort by mean saliency
        regions.sort(key=lambda x: x['mean_saliency'], reverse=True)
        
        return regions
    
    def _flood_fill(self, important: np.ndarray, visited: np.ndarray, 
                   i: int, j: int) -> list:
        """Flood fill to find connected regions"""
        h, w = important.shape
        region = []
        queue = [(i, j)]
        
        while queue:
            r, c = queue.pop(0)
            
            if r < 0 or r >= h or c < 0 or c >= w:
                continue
            if visited[r, c] or not important[r, c]:
                continue
            
            visited[r, c] = True
            region.append((r, c))
            
            # Add neighbors
            queue.extend([(r+1, c), (r-1, c), (r, c+1), (r, c-1)])
        
        return region
    
    def explain(self, input_tensor: torch.Tensor, original_matrix: np.ndarray,
               methods: list = ['abs_gradient', 'guided', 'integrated'],
               target_class: Optional[int] = None) -> dict:
        """
        Complete explanation pipeline
        
        Args:
            input_tensor: Input tensor
            original_matrix: Original connectivity matrix
            methods: List of saliency methods to use
            target_class: Target class
        
        Returns:
            Dictionary with explanation data
        """
        explanations = {}
        
        if 'abs_gradient' in methods:
            explanations['abs_gradient'] = self.compute_saliency(
                input_tensor, target_class=target_class, method='abs_gradient'
            )
        
        if 'guided' in methods:
            explanations['guided'] = self.compute_guided_saliency(
                input_tensor, target_class=target_class
            )
        
        if 'integrated' in methods:
            explanations['integrated'] = self.compute_integrated_saliency(
                input_tensor, target_class=target_class
            )
        
        # Get prediction
        with torch.no_grad():
            output = self.model(input_tensor.to(self.device))
            prob = torch.sigmoid(output).item()
        
        return {
            'saliency_maps': explanations,
            'prediction': prob,
            'original_matrix': original_matrix,
            'method': 'Saliency Maps'
        }


def demo_saliency(model_path: str = 'ensemble_model_2_low_dropout.pth',
                 input_matrix: Optional[np.ndarray] = None):
    """
    Demo function to test Saliency Maps
    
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
    
    print("Initializing Saliency Explainer...")
    explainer = SaliencyMapExplainer(model, device=device.type)
    
    print("Generating saliency maps...")
    explanation = explainer.explain(input_tensor, resized)
    
    print(f"Prediction: {explanation['prediction']:.4f}")
    print(f"Methods used: {list(explanation['saliency_maps'].keys())}")
    
    return explanation
