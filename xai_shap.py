"""
SHAP (SHapley Additive exPlanations): Game-theoretic feature importance
Provides theoretically sound explanations based on cooperative game theory
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Callable
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class SHAPExplainer:
    """
    SHAP explainer for neural networks
    
    Provides theoretically grounded explanations using Shapley values
    """
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Initialize SHAP explainer
        
        Args:
            model: Neural network model
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.model.eval()
        self.explainer = None
    
    def _predict_function(self, x: np.ndarray) -> np.ndarray:
        """
        Wrapper function for model predictions
        
        Args:
            x: Input array (batch_size, H, W)
        
        Returns:
            Predictions array
        """
        with torch.no_grad():
            # Convert to tensor
            if len(x.shape) == 3:
                x = torch.tensor(x, dtype=torch.float32).unsqueeze(1)  # Add channel dim
            else:
                x = torch.tensor(x, dtype=torch.float32)
            
            x = x.to(self.device)
            output = self.model(x)
            probs = torch.sigmoid(output).cpu().numpy()
        
        return probs.flatten()
    
    def compute_kernel_shap(self, input_matrix: np.ndarray,
                           background_data: Optional[np.ndarray] = None,
                           num_samples: int = 2048) -> np.ndarray:
        """
        Compute SHAP values using Kernel SHAP
        
        Args:
            input_matrix: Input connectivity matrix (H, W)
            background_data: Background data for baseline
            num_samples: Number of samples for approximation
        
        Returns:
            SHAP values as numpy array
        """
        if not SHAP_AVAILABLE:
            print("SHAP not available. Install with: pip install shap")
            return np.zeros_like(input_matrix)
        
        # Create background data
        if background_data is None:
            # Use zero baseline
            background_data = np.zeros((100, input_matrix.shape[0], input_matrix.shape[1]))
        
        # Reshape for SHAP
        if len(background_data.shape) == 3:
            background_flat = background_data.reshape(background_data.shape[0], -1)
        else:
            background_flat = background_data.reshape(1, -1)
        
        input_flat = input_matrix.reshape(1, -1)
        
        # Create explainer
        explainer = shap.KernelExplainer(
            self._predict_function,
            background_flat[:min(50, len(background_flat))]  # Use subset for speed
        )
        
        # Get SHAP values
        shap_values = explainer.shap_values(input_flat)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        
        # Reshape back
        shap_array = np.abs(shap_values[0]).reshape(input_matrix.shape)
        shap_array = (shap_array - shap_array.min()) / (shap_array.max() - shap_array.min() + 1e-8)
        
        return shap_array
    
    def compute_gradient_shap(self, input_tensor: torch.Tensor,
                             baseline: Optional[torch.Tensor] = None,
                             n_steps: int = 50) -> np.ndarray:
        """
        Compute SHAP values using gradient approximation
        
        Args:
            input_tensor: Input tensor (1, 1, H, W)
            baseline: Baseline tensor
            n_steps: Number of steps
        
        Returns:
            Approximate SHAP values
        """
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)
        
        input_tensor = input_tensor.detach().to(self.device)
        baseline = baseline.detach().to(self.device)
        
        shap_values = np.zeros(input_tensor.shape[2:])
        
        for step in range(n_steps):
            # Random interpolation
            alpha = np.random.rand()
            interpolated = baseline + alpha * (input_tensor - baseline)
            interpolated.requires_grad_(True)
            
            # Forward pass
            output = self.model(interpolated)
            target = torch.sigmoid(output)
            
            # Backward pass
            self.model.zero_grad()
            target.backward()
            
            # Accumulate
            grads = (interpolated.grad * (input_tensor - baseline))[0, 0, :, :]
            shap_values += grads.detach().cpu().numpy()
        
        shap_values = np.abs(shap_values) / n_steps
        shap_values = (shap_values - shap_values.min()) / (shap_values.max() - shap_values.min() + 1e-8)
        
        return shap_values
    
    def compute_permutation_shap(self, input_tensor: torch.Tensor,
                                num_samples: int = 100,
                                patch_size: int = 4) -> np.ndarray:
        """
        Compute SHAP values using permutation-based approach
        
        Args:
            input_tensor: Input tensor (1, 1, H, W)
            num_samples: Number of random permutations
            patch_size: Size of patches for permutation
        
        Returns:
            SHAP values
        """
        input_tensor = input_tensor.to(self.device)
        h, w = input_tensor.shape[2], input_tensor.shape[3]
        
        # Get baseline prediction
        with torch.no_grad():
            baseline_output = self.model(input_tensor)
            baseline_pred = torch.sigmoid(baseline_output).item()
        
        shap_values = np.zeros((h // patch_size, w // patch_size))
        
        for _ in range(num_samples):
            # Create random mask
            mask = np.random.rand(h // patch_size, w // patch_size) > 0.5
            
            # Create masked input
            masked_input = input_tensor.clone()
            for i in range(h // patch_size):
                for j in range(w // patch_size):
                    if mask[i, j]:
                        masked_input[0, 0, 
                                    i*patch_size:(i+1)*patch_size,
                                    j*patch_size:(j+1)*patch_size] = 0
            
            # Get masked prediction
            with torch.no_grad():
                masked_output = self.model(masked_input)
                masked_pred = torch.sigmoid(masked_output).item()
            
            # Update SHAP values
            shap_values += mask * (baseline_pred - masked_pred)
        
        shap_values /= num_samples
        
        # Upscale to original size
        shap_upscaled = np.repeat(np.repeat(np.abs(shap_values), patch_size, axis=0),
                                 patch_size, axis=1)
        shap_upscaled = (shap_upscaled - shap_upscaled.min()) / (shap_upscaled.max() - shap_upscaled.min() + 1e-8)
        
        return shap_upscaled
    
    def visualize_shap(self, original_matrix: np.ndarray, shap_values: np.ndarray,
                      title: str = "SHAP Values") -> plt.Figure:
        """
        Visualize SHAP values
        
        Args:
            original_matrix: Original connectivity matrix
            shap_values: SHAP values
            title: Plot title
        
        Returns:
            Matplotlib figure
        """
        from xai_utils import upscale_heatmap, normalize_heatmap
        
        if shap_values.shape != original_matrix.shape:
            shap_values = upscale_heatmap(shap_values, original_matrix.shape)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Original
        im1 = axes[0].imshow(original_matrix, cmap='coolwarm')
        axes[0].set_title('Original Matrix', fontweight='bold')
        plt.colorbar(im1, ax=axes[0])
        
        # SHAP values
        im2 = axes[1].imshow(shap_values, cmap='viridis')
        axes[1].set_title('SHAP Values', fontweight='bold')
        plt.colorbar(im2, ax=axes[1])
        
        # Overlay
        overlay = (0.5 * normalize_heatmap(original_matrix) + 0.5 * shap_values)
        im3 = axes[2].imshow(overlay, cmap='magma')
        axes[2].set_title('Combined View', fontweight='bold')
        plt.colorbar(im3, ax=axes[2])
        
        plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        return fig
    
    def get_top_shap_features(self, shap_values: np.ndarray, num_features: int = 10) -> list:
        """
        Get top features by SHAP value
        
        Args:
            shap_values: SHAP values matrix
            num_features: Number of top features to return
        
        Returns:
            List of (x, y, shap_value) tuples
        """
        features = []
        for i in range(shap_values.shape[0]):
            for j in range(shap_values.shape[1]):
                features.append((j, i, shap_values[i, j]))
        
        features.sort(key=lambda x: x[2], reverse=True)
        return features[:num_features]
    
    def explain(self, input_tensor: torch.Tensor, input_matrix: np.ndarray,
               method: str = 'gradient', **kwargs) -> dict:
        """
        Complete explanation pipeline
        
        Args:
            input_tensor: Input tensor
            input_matrix: Original matrix
            method: 'gradient', 'kernel', or 'permutation'
            **kwargs: Additional arguments for method
        
        Returns:
            Dictionary with explanation data
        """
        if method == 'gradient':
            shap_values = self.compute_gradient_shap(input_tensor, **kwargs)
        elif method == 'kernel':
            shap_values = self.compute_kernel_shap(input_matrix, **kwargs)
        elif method == 'permutation':
            shap_values = self.compute_permutation_shap(input_tensor, **kwargs)
        else:
            shap_values = self.compute_gradient_shap(input_tensor, **kwargs)
        
        # Get prediction
        with torch.no_grad():
            output = self.model(input_tensor.to(self.device))
            prob = torch.sigmoid(output).item()
        
        top_features = self.get_top_shap_features(shap_values, num_features=15)
        
        return {
            'shap_values': shap_values,
            'top_features': top_features,
            'prediction': prob,
            'original_matrix': input_matrix,
            'method': f'SHAP ({method.capitalize()})',
            'interpretation': self._interpret_shap(shap_values, prob)
        }
    
    def _interpret_shap(self, shap_values: np.ndarray, prediction: float) -> str:
        """
        Generate interpretation text
        
        Args:
            shap_values: SHAP values
            prediction: Model prediction
        
        Returns:
            Interpretation string
        """
        diagnosis = "Control" if prediction > 0.5 else "Autism"
        confidence = max(prediction, 1 - prediction)
        
        top_contrib = shap_values.max()
        avg_contrib = shap_values.mean()
        
        interpretation = f"""
        Diagnosis: {diagnosis}
        Confidence: {confidence*100:.1f}%
        
        SHAP Analysis:
        - Maximum regional contribution: {top_contrib*100:.1f}%
        - Average contribution: {avg_contrib*100:.1f}%
        - Total regions analyzed: {np.sum(shap_values > 0.01)}
        
        The brain connectivity patterns show {'higher' if prediction > 0.5 else 'lower'}
        neurotypical indicators compared to autism spectrum patterns.
        """
        
        return interpretation.strip()


def demo_shap(model_path: str = 'ensemble_model_2_low_dropout.pth',
             input_matrix: Optional[np.ndarray] = None):
    """
    Demo function to test SHAP
    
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
    
    print("Initializing SHAP Explainer...")
    explainer = SHAPExplainer(model, device=device.type)
    
    print("Computing SHAP values (this may take a moment)...")
    explanation = explainer.explain(input_tensor, resized, method='gradient')
    
    print(f"Prediction: {explanation['prediction']:.4f}")
    print(f"Interpretation:\n{explanation['interpretation']}")
    
    return explanation
