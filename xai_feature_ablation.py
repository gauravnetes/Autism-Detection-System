"""
Feature Ablation: Sensitivity Analysis
Measures how removing brain regions affects predictions
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, List, Dict
import cv2
from xai_utils import normalize_heatmap, upscale_heatmap


class FeatureAblationExplainer:
    """
    Feature ablation explainer for systematic sensitivity analysis
    
    Removes or modifies features and measures impact on predictions
    """
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Initialize Feature Ablation explainer
        
        Args:
            model: Neural network model
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.model.eval()
    
    def get_baseline_prediction(self, input_tensor: torch.Tensor) -> float:
        """
        Get baseline model prediction
        
        Args:
            input_tensor: Input tensor
        
        Returns:
            Prediction probability
        """
        input_tensor = input_tensor.to(self.device)
        with torch.no_grad():
            output = self.model(input_tensor)
            prob = torch.sigmoid(output).item()
        return prob
    
    def ablate_region(self, input_matrix: np.ndarray, region: Tuple[int, int, int, int],
                     method: str = 'zero') -> np.ndarray:
        """
        Ablate a region in the matrix
        
        Args:
            input_matrix: Input matrix
            region: (x1, y1, x2, y2) ablation region
            method: 'zero', 'mean', 'random', or 'blur'
        
        Returns:
            Ablated matrix
        """
        ablated = input_matrix.copy()
        x1, y1, x2, y2 = region
        
        # Ensure valid region
        x1, x2 = max(0, x1), min(input_matrix.shape[1], x2)
        y1, y2 = max(0, y1), min(input_matrix.shape[0], y2)
        
        if method == 'zero':
            ablated[y1:y2, x1:x2] = 0
        elif method == 'mean':
            ablated[y1:y2, x1:x2] = input_matrix.mean()
        elif method == 'random':
            ablated[y1:y2, x1:x2] = np.random.normal(
                input_matrix.mean(), input_matrix.std(), (y2-y1, x2-x1)
            )
        elif method == 'blur':
            region_data = input_matrix[y1:y2, x1:x2]
            blurred = cv2.GaussianBlur(region_data, (5, 5), 0)
            ablated[y1:y2, x1:x2] = blurred
        
        return ablated
    
    def compute_region_sensitivity(self, input_tensor: torch.Tensor,
                                  input_matrix: np.ndarray,
                                  patch_size: int = 8,
                                  ablation_method: str = 'zero') -> np.ndarray:
        """
        Compute sensitivity map by ablating patches
        
        Args:
            input_tensor: Input tensor (1, 1, H, W)
            input_matrix: Input matrix (H, W)
            patch_size: Size of patches for ablation
            ablation_method: Ablation method
        
        Returns:
            Sensitivity map (H, W)
        """
        h, w = input_matrix.shape
        n_patches_h = (h + patch_size - 1) // patch_size
        n_patches_w = (w + patch_size - 1) // patch_size
        
        sensitivity_map = np.zeros((n_patches_h, n_patches_w))
        baseline_pred = self.get_baseline_prediction(input_tensor)
        
        for i in range(n_patches_h):
            for j in range(n_patches_w):
                # Define patch region
                x1 = j * patch_size
                x2 = min((j + 1) * patch_size, w)
                y1 = i * patch_size
                y2 = min((i + 1) * patch_size, h)
                
                # Ablate patch
                ablated_matrix = self.ablate_region(
                    input_matrix, (x1, y1, x2, y2), method=ablation_method
                )
                
                # Get ablated prediction
                ablated_tensor = torch.tensor(ablated_matrix, dtype=torch.float32)
                ablated_tensor = ablated_tensor.unsqueeze(0).unsqueeze(0)
                ablated_pred = self.get_baseline_prediction(ablated_tensor)
                
                # Compute sensitivity
                sensitivity_map[i, j] = abs(baseline_pred - ablated_pred)
        
        # Upscale to original size
        sensitivity_upscaled = np.repeat(
            np.repeat(sensitivity_map, patch_size, axis=0), patch_size, axis=1
        )
        sensitivity_upscaled = sensitivity_upscaled[:h, :w]
        
        return normalize_heatmap(sensitivity_upscaled)
    
    def compute_progressive_ablation(self, input_tensor: torch.Tensor,
                                     input_matrix: np.ndarray,
                                     num_steps: int = 10) -> Dict:
        """
        Progressively ablate most important regions
        
        Args:
            input_tensor: Input tensor
            input_matrix: Input matrix
            num_steps: Number of ablation steps
        
        Returns:
            Dictionary with progressive results
        """
        results = {
            'steps': [],
            'predictions': [],
            'ablated_regions': []
        }
        
        current_matrix = input_matrix.copy()
        baseline_pred = self.get_baseline_prediction(input_tensor)
        
        # Get sensitivity map
        sensitivity = self.compute_region_sensitivity(input_tensor, current_matrix)
        
        for step in range(num_steps):
            # Get most sensitive region
            max_idx = np.unravel_index(np.argmax(sensitivity), sensitivity.shape)
            ablated_region = (
                max_idx[1] * 8, max_idx[0] * 8,
                (max_idx[1] + 1) * 8, (max_idx[0] + 1) * 8
            )
            
            # Ablate region
            current_matrix = self.ablate_region(current_matrix, ablated_region, method='zero')
            
            # Get new prediction
            current_tensor = torch.tensor(current_matrix, dtype=torch.float32)
            current_tensor = current_tensor.unsqueeze(0).unsqueeze(0)
            current_pred = self.get_baseline_prediction(current_tensor)
            
            results['steps'].append(step + 1)
            results['predictions'].append(current_pred)
            results['ablated_regions'].append(ablated_region)
            
            # Update sensitivity map
            sensitivity = self.compute_region_sensitivity(
                current_tensor, current_matrix
            )
        
        results['baseline'] = baseline_pred
        
        return results
    
    def compute_connectivity_importance(self, input_tensor: torch.Tensor,
                                       input_matrix: np.ndarray,
                                       region_size: int = 10) -> np.ndarray:
        """
        Compute importance by connectivity strength
        
        Args:
            input_tensor: Input tensor
            input_matrix: Input matrix
            region_size: Size of regions to analyze
        
        Returns:
            Importance map
        """
        h, w = input_matrix.shape
        importance_map = np.zeros((h // region_size, w // region_size))
        baseline_pred = self.get_baseline_prediction(input_tensor)
        
        for i in range(h // region_size):
            for j in range(w // region_size):
                # Calculate average connectivity in region
                y1, y2 = i * region_size, (i + 1) * region_size
                x1, x2 = j * region_size, (j + 1) * region_size
                
                region_connectivity = input_matrix[y1:y2, x1:x2].mean()
                
                # Correlate with prediction
                # Higher connectivity -> higher importance if predicting Control
                importance_map[i, j] = region_connectivity
        
        # Normalize
        if importance_map.max() > 0:
            importance_map = importance_map / importance_map.max()
        
        # Upscale
        importance_upscaled = np.repeat(
            np.repeat(importance_map, region_size, axis=0), region_size, axis=1
        )
        
        return importance_upscaled[:h, :w]
    
    def visualize_ablation_sensitivity(self, original_matrix: np.ndarray,
                                      sensitivity_map: np.ndarray,
                                      title: str = "Ablation Sensitivity") -> plt.Figure:
        """
        Visualize ablation sensitivity
        
        Args:
            original_matrix: Original matrix
            sensitivity_map: Sensitivity map
            title: Plot title
        
        Returns:
            Matplotlib figure
        """
        if sensitivity_map.shape != original_matrix.shape:
            sensitivity_map = upscale_heatmap(sensitivity_map, original_matrix.shape)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Original
        im1 = axes[0].imshow(original_matrix, cmap='coolwarm')
        axes[0].set_title('Original Connectivity', fontweight='bold')
        axes[0].set_xlabel('Brain Region X')
        axes[0].set_ylabel('Brain Region Y')
        plt.colorbar(im1, ax=axes[0])
        
        # Sensitivity
        im2 = axes[1].imshow(sensitivity_map, cmap='hot')
        axes[1].set_title('Ablation Sensitivity', fontweight='bold')
        axes[1].set_xlabel('Brain Region X')
        axes[1].set_ylabel('Brain Region Y')
        plt.colorbar(im2, ax=axes[1])
        
        # Overlay
        overlay = 0.6 * normalize_heatmap(original_matrix) + 0.4 * sensitivity_map
        im3 = axes[2].imshow(overlay, cmap='magma')
        axes[2].set_title('Overlayed View', fontweight='bold')
        axes[2].set_xlabel('Brain Region X')
        axes[2].set_ylabel('Brain Region Y')
        plt.colorbar(im3, ax=axes[2])
        
        plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        return fig
    
    def visualize_progressive_ablation(self, results: Dict) -> plt.Figure:
        """
        Visualize progressive ablation results
        
        Args:
            results: Results from progressive ablation
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        steps = [0] + results['steps']
        predictions = [results['baseline']] + results['predictions']
        
        ax.plot(steps, predictions, marker='o', linewidth=2, markersize=8, color='#e74c3c')
        ax.fill_between(steps, predictions, alpha=0.3, color='#e74c3c')
        
        ax.set_xlabel('Number of Ablated Regions', fontsize=12, fontweight='bold')
        ax.set_ylabel('Model Prediction (Probability)', fontsize=12, fontweight='bold')
        ax.set_title('Progressive Ablation Effect on Prediction', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1])
        
        # Add annotations
        for i, (step, pred) in enumerate(zip(steps, predictions)):
            if i % 2 == 0:
                ax.annotate(f'{pred:.3f}', (step, pred), textcoords="offset points",
                           xytext=(0, 10), ha='center', fontsize=9)
        
        plt.tight_layout()
        return fig
    
    def explain(self, input_tensor: torch.Tensor, input_matrix: np.ndarray,
               methods: list = ['sensitivity', 'progressive']) -> dict:
        """
        Complete explanation pipeline
        
        Args:
            input_tensor: Input tensor
            input_matrix: Input matrix
            methods: List of ablation methods to use
        
        Returns:
            Dictionary with explanation data
        """
        explanations = {}
        
        if 'sensitivity' in methods:
            explanations['sensitivity'] = self.compute_region_sensitivity(
                input_tensor, input_matrix
            )
        
        if 'progressive' in methods:
            explanations['progressive'] = self.compute_progressive_ablation(
                input_tensor, input_matrix, num_steps=5
            )
        
        if 'connectivity' in methods:
            explanations['connectivity'] = self.compute_connectivity_importance(
                input_tensor, input_matrix
            )
        
        # Get prediction
        baseline_pred = self.get_baseline_prediction(input_tensor)
        
        return {
            'sensitivity_map': explanations.get('sensitivity'),
            'progressive_results': explanations.get('progressive'),
            'connectivity_importance': explanations.get('connectivity'),
            'prediction': baseline_pred,
            'original_matrix': input_matrix,
            'method': 'Feature Ablation'
        }


def demo_ablation(model_path: str = 'ensemble_model_2_low_dropout.pth',
                 input_matrix: Optional[np.ndarray] = None):
    """
    Demo function to test Feature Ablation
    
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
    
    print("Initializing Ablation Explainer...")
    explainer = FeatureAblationExplainer(model, device=device.type)
    
    print("Computing ablation sensitivity (this may take a moment)...")
    explanation = explainer.explain(input_tensor, resized)
    
    print(f"Baseline prediction: {explanation['prediction']:.4f}")
    print(f"Methods completed: {[k for k in explanation.keys() if k.endswith('map') or k.endswith('results')]}")
    
    return explanation
