# 🧠 XAI (Explainable AI) Implementation - Autism Detection System

## Overview

This document describes the comprehensive Explainable AI (XAI) implementation for the Autism Detection System. The system uses multiple interpretability techniques to explain model predictions at the pixel/connectivity level.

---

## 📋 What's Included

### 1. **Core XAI Modules**

| Module | File | Purpose |
|--------|------|---------|
| **Utilities** | `xai_utils.py` | Shared functions, preprocessing, model loading |
| **Grad-CAM** | `xai_gradcam.py` | Attention maps showing important brain regions |
| **Saliency** | `xai_saliency.py` | Pixel-level gradient-based importance |
| **Integrated Gradients** | `xai_integrated_gradients.py` | Cumulative attribution from baseline |
| **SHAP** | `xai_shap.py` | Game-theoretic Shapley value explanations |
| **Ablation** | `xai_feature_ablation.py` | Sensitivity analysis by removing regions |
| **Streamlit UI** | `xai_streamlit_ui.py` | Interactive visualization components |

### 2. **Modified Files**

- **`requirements.txt`** - Added XAI dependencies (captum, shap, grad-cam, lime)
- **`app.py`** - Integrated XAI page with two-tab interface

### 3. **Testing & Documentation**

- **`test_xai_methods.py`** - Comprehensive test suite
- **`XAI_IMPLEMENTATION.md`** - This file

---

## 🚀 Installation & Setup

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

Key XAI packages:
- **captum**: Facebook's interpretability library
- **shap**: SHAP value calculations
- **grad-cam**: Gradient-based class activation maps
- **lime**: Local interpretable model-agnostic explanations

### Step 2: Verify Installation

```bash
python test_xai_methods.py
```

This runs comprehensive tests on all XAI methods.

---

## 🎯 XAI Methods Overview

### 1. **Grad-CAM (Gradient-weighted Class Activation Maps)**

**What it does:** Shows which brain connectivity regions most influence the prediction.

**Output:** 
- Attention heatmap overlaid on connectivity matrix
- Top important regions with coordinates
- Visual representation of decision-making

**Use case:** "Which brain regions drive this diagnosis?"

```python
from xai_gradcam import GradCAMExplainer
explainer = GradCAMExplainer(model, device='cuda')
explanation = explainer.explain(input_tensor, original_matrix)
```

**Key Features:**
- Layer-specific activation visualization
- Optional smoothing for robustness
- Region ranking with importance scores

---

### 2. **Saliency Maps**

**What it does:** Computes pixel-level importance using input gradients.

**Methods Available:**
- **Absolute Gradients**: Direct gradient magnitude
- **Guided Backpropagation**: ReLU-masked gradients
- **Integrated Saliency**: Multi-step gradient integration

**Output:**
- Gradient heatmaps showing important pixels
- Region extraction above threshold
- Connected component analysis

**Use case:** "Which specific connectivity values matter most?"

```python
from xai_saliency import SaliencyMapExplainer
explainer = SaliencyMapExplainer(model, device='cuda')
explanation = explainer.explain(input_tensor, original_matrix,
                               methods=['abs_gradient', 'guided'])
```

---

### 3. **Integrated Gradients**

**What it does:** Computes cumulative attribution by integrating gradients from baseline to input.

**Key Concept:**
- Follows straight-line path from zero baseline to actual input
- Accumulates gradients along the path
- Theoretically sound attribution method

**Output:**
- Attribution heatmap
- Layer-wise attribution (optional)
- Top contributing regions

**Use case:** "How does each connectivity value contribute to the final decision?"

```python
from xai_integrated_gradients import IntegratedGradientsExplainer
explainer = IntegratedGradientsExplainer(model, device='cuda')
explanation = explainer.explain(input_tensor, original_matrix,
                               include_layer_ig=True)
```

---

### 4. **SHAP (SHapley Additive exPlanations)**

**What it does:** Provides game-theoretic feature importance based on Shapley values.

**Methods Available:**
- **Gradient SHAP**: Fast gradient-based approximation
- **Kernel SHAP**: Model-agnostic, slower but robust
- **Permutation SHAP**: Removes and measures impact

**Output:**
- SHAP value heatmap
- Top contributing features ranked
- Interpretation text

**Use case:** "What's the fair contribution of each region?"

```python
from xai_shap import SHAPExplainer
explainer = SHAPExplainer(model, device='cuda')
explanation = explainer.explain(input_tensor, input_matrix,
                               method='gradient')  # or 'kernel', 'permutation'
```

**Medical Relevance:**
- Theoretically grounded in cooperative game theory
- Ensures fair feature attribution
- Computationally efficient with gradient method

---

### 5. **Feature Ablation (Sensitivity Analysis)**

**What it does:** Measures prediction change when regions are removed/modified.

**Methods Available:**
- **Patch Sensitivity**: Ablate fixed-size patches
- **Progressive Ablation**: Iteratively remove most important regions
- **Connectivity Importance**: Map based on regional connectivity strength

**Output:**
- Sensitivity heatmap (impact of ablation)
- Progressive ablation curve
- Connectivity importance map

**Use case:** "What's the actual impact if this brain region's connectivity is missing?"

```python
from xai_feature_ablation import FeatureAblationExplainer
explainer = FeatureAblationExplainer(model, device='cuda')
explanation = explainer.explain(input_tensor, original_matrix,
                               methods=['sensitivity', 'progressive'])
```

**Ablation Strategies:**
- `'zero'`: Set to zero
- `'mean'`: Replace with global mean
- `'random'`: Random normal noise
- `'blur'`: Gaussian blur

---

## 📊 Streamlit UI Integration

### Navigation

The app now has two main pages:

#### **Page 1: Diagnosis**
- Original functionality
- Input upload or random sample
- Brain connectivity visualization
- Prediction with confidence score

#### **Page 2: Explainability** (NEW)
- Same input interface
- Multi-method analysis
- Interactive tabs for each XAI method
- Detailed visualizations and interpretations

### Using the XAI Interface

```python
streamlit run app.py
```

1. **Select "Explainability" tab** from sidebar
2. **Upload or load a brain scan**
3. **Choose XAI methods:**
   - Grad-CAM: Quick & visual ✅ (recommended for first time)
   - Saliency: Fast & interpretable ✅
   - Integrated Gradients: Theoretically sound ✅
   - SHAP: Advanced (slower) ⏱️
   - Ablation: Medical validation ✅

4. **Click "Generate Explanations"**
5. **Explore results in tabs**

---

## 💻 API Usage

### Basic Example

```python
import torch
import numpy as np
from xai_utils import load_model, preprocess_input
from xai_gradcam import GradCAMExplainer

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = load_model('ensemble_model_2_low_dropout.pth', device=device.type)

# Prepare input
connectivity_matrix = np.random.randn(200, 200)
input_tensor, resized = preprocess_input(connectivity_matrix)

# Run Grad-CAM
explainer = GradCAMExplainer(model, device=device.type)
explanation = explainer.explain(input_tensor, resized)

# Access results
print(f"Prediction: {explanation['prediction']:.4f}")
print(f"Top regions: {explanation['top_regions'][:5]}")
```

### Advanced: Combine Multiple Methods

```python
from xai_saliency import SaliencyMapExplainer
from xai_shap import SHAPExplainer

# Saliency
saliency_exp = SaliencyMapExplainer(model, device=device.type)
saliency_results = saliency_exp.explain(input_tensor, resized)

# SHAP
shap_exp = SHAPExplainer(model, device=device.type)
shap_results = shap_exp.explain(input_tensor, resized, method='gradient')

# Compare
print("Saliency interpretation:")
print(saliency_results['saliency_maps'].keys())
print("\nSHAP interpretation:")
print(shap_results['interpretation'])
```

---

## 📈 Performance Characteristics

| Method | Speed | Complexity | Visual Quality | Medical Use |
|--------|-------|-----------|-----------------|------------|
| Grad-CAM | ⚡ Fast | Low | ⭐⭐⭐⭐ | ✅ Good |
| Saliency | ⚡ Fast | Low | ⭐⭐⭐ | ✅ Good |
| Int. Gradients | ⚡ Medium | Medium | ⭐⭐⭐⭐ | ✅ Excellent |
| SHAP | 🐢 Slow | High | ⭐⭐⭐⭐⭐ | ✅ Excellent |
| Ablation | 🐢 Slow | High | ⭐⭐⭐ | ✅✅ Validation |

**Recommended for Clinical Use:**
1. **Quick diagnosis**: Grad-CAM (< 1 second)
2. **Detailed analysis**: Integrated Gradients (2-5 seconds)
3. **Clinical validation**: Feature Ablation + SHAP (10-60 seconds)

---

## 🔬 Medical Interpretation Guide

### Understanding the Outputs

**Grad-CAM Heatmap:**
- **Red/Hot regions**: High influence on diagnosis
- **Cooler regions**: Low influence
- **Interpretation**: "These brain connectivity patterns drive the diagnosis"

**Saliency Map:**
- **Bright pixels**: Small connectivity changes have large impact
- **Dim pixels**: Robust to changes
- **Interpretation**: "These connectivity values are sensitive to the model"

**Integrated Gradients:**
- **Linear attribution**: How much each pixel contributes
- **Baseline comparison**: Path from "neutral" (zero) to actual input
- **Interpretation**: "These brain regions cumulatively contribute to diagnosis"

**SHAP Values:**
- **Positive SHAP**: Increases autism probability
- **Negative SHAP**: Decreases autism probability
- **Magnitude**: Feature importance
- **Interpretation**: "Fair game-theoretic attribution of each brain region"

**Progressive Ablation:**
- **Steep decline**: Critical regions removed first
- **Gentle decline**: Redundant regions
- **Interpretation**: "Regional importance ranked by sensitivity"

---

## 🧪 Testing & Validation

### Run Tests

```bash
python test_xai_methods.py
```

**Test Suite Covers:**
1. ✅ Import verification
2. ✅ Model loading
3. ✅ Input preprocessing
4. ✅ Grad-CAM generation
5. ✅ Saliency map computation
6. ✅ Integrated Gradients
7. ✅ SHAP analysis
8. ✅ Feature Ablation

---

## ⚠️ Known Limitations & Considerations

### Computational
- SHAP and Ablation can be slow (30-60 seconds)
- GPU recommended for real-time use
- Batch processing available

### Methodological
- Explanations are approximate (especially gradient-based)
- Baseline selection matters for attribution methods
- No single "correct" explanation

### Medical
- XAI aids interpretation but shouldn't replace clinical judgment
- Validate with domain experts
- Use multiple methods for triangulation

---

## 🔧 Troubleshooting

### Issue: "SHAP not available"
```bash
pip install shap
```

### Issue: "CUDA out of memory"
```python
# Use CPU or reduce input size
device = torch.device('cpu')
explainer = SHAPExplainer(model, device='cpu')
```

### Issue: "XAI modules not found"
```bash
# Ensure you're in the correct directory
cd /path/to/project
python -c "import xai_utils; print('OK')"
```

### Issue: Slow computations
```python
# Use faster method
use_gradcam = True  # Fast
use_saliency = True  # Fast
use_shap = False    # Slow
use_ablation = False  # Slow
```

---

## 📚 References & Further Reading

### Papers
- **Grad-CAM**: Selvaraju et al. (2016) - "Grad-CAM: Visual Explanations from Deep Networks"
- **Integrated Gradients**: Sundararajan et al. (2017) - "Axiomatic Attribution for Deep Networks"
- **SHAP**: Lundberg & Lee (2017) - "A Unified Approach to Interpreting Model Predictions"
- **Feature Ablation**: Zeiler & Fergus (2013) - "Visualizing and Understanding Convolutional Networks"

### Libraries
- [Captum Documentation](https://captum.ai/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [Grad-CAM Repository](https://github.com/jacobgil/pytorch-grad-cam)

---

## 🎯 Future Enhancements

- [ ] Brain atlas integration (label brain regions)
- [ ] Multi-class explanations (compare autism vs control)
- [ ] Counterfactual explanations (what-if scenarios)
- [ ] Attention mechanism visualization
- [ ] Ensemble explanation (combine multiple models)
- [ ] Clinical report generation (PDF export)
- [ ] Interactive 3D brain visualization

---

## 📞 Support & Contributing

For issues, questions, or contributions:
1. Check the troubleshooting section
2. Review test_xai_methods.py for examples
3. Refer to method-specific docstrings

---

## ✅ Implementation Checklist

- [x] Grad-CAM implementation
- [x] Saliency Maps implementation
- [x] Integrated Gradients implementation
- [x] SHAP implementation
- [x] Feature Ablation implementation
- [x] Streamlit UI components
- [x] Main app.py integration
- [x] Test suite
- [x] Documentation
- [x] Error handling

---

**Status**: ✅ **COMPLETE AND READY FOR USE**

Generated: 2026-05-13
Version: 1.0.0
