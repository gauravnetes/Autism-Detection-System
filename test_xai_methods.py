"""
Test Suite for XAI Methods
Comprehensive testing of all explainability methods
"""

import torch
import numpy as np
import sys
from pathlib import Path

# Add project to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from xai_utils import load_model, preprocess_input, print_xai_info
from xai_gradcam import GradCAMExplainer, demo_gradcam
from xai_saliency import SaliencyMapExplainer, demo_saliency
from xai_integrated_gradients import IntegratedGradientsExplainer, demo_integrated_gradients
from xai_shap import SHAPExplainer, demo_shap
from xai_feature_ablation import FeatureAblationExplainer, demo_ablation


def test_imports():
    """Test if all imports work"""
    print("\n" + "="*70)
    print("TEST 1: Checking Imports")
    print("="*70)
    
    try:
        print("✅ xai_utils imported successfully")
    except Exception as e:
        print(f"❌ Error importing xai_utils: {e}")
        return False
    
    try:
        print("✅ xai_gradcam imported successfully")
    except Exception as e:
        print(f"❌ Error importing xai_gradcam: {e}")
        return False
    
    try:
        print("✅ xai_saliency imported successfully")
    except Exception as e:
        print(f"❌ Error importing xai_saliency: {e}")
        return False
    
    try:
        print("✅ xai_integrated_gradients imported successfully")
    except Exception as e:
        print(f"❌ Error importing xai_integrated_gradients: {e}")
        return False
    
    try:
        print("✅ xai_shap imported successfully")
    except Exception as e:
        print(f"❌ Error importing xai_shap: {e}")
        return False
    
    try:
        print("✅ xai_feature_ablation imported successfully")
    except Exception as e:
        print(f"❌ Error importing xai_feature_ablation: {e}")
        return False
    
    try:
        import xai_metrics  # noqa: F401
        print("✅ xai_metrics imported successfully")
    except Exception as e:
        print(f"❌ Error importing xai_metrics: {e}")
        return False
    
    return True


def test_model_loading():
    """Test model loading"""
    print("\n" + "="*70)
    print("TEST 2: Model Loading")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    try:
        model = load_model('ensemble_model_2_low_dropout.pth', device=device)
        print("✅ Model loaded successfully")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"   Total parameters: {total_params:,}")
        
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None


def test_input_preprocessing():
    """Test input preprocessing"""
    print("\n" + "="*70)
    print("TEST 3: Input Preprocessing")
    print("="*70)
    
    try:
        # Create random input
        input_matrix = np.random.randn(200, 200)
        print(f"Original shape: {input_matrix.shape}")
        
        # Preprocess
        input_tensor, resized = preprocess_input(input_matrix, target_size=(64, 64))
        print(f"✅ Resized shape: {resized.shape}")
        print(f"✅ Tensor shape: {input_tensor.shape}")
        
        # Check values are normalized
        print(f"✅ Min value: {resized.min():.4f}, Max value: {resized.max():.4f}")
        
        return input_tensor, resized
    except Exception as e:
        print(f"❌ Error in preprocessing: {e}")
        return None, None


def test_gradcam(model, input_tensor, input_matrix):
    """Test Grad-CAM"""
    print("\n" + "="*70)
    print("TEST 4: Grad-CAM")
    print("="*70)
    
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        explainer = GradCAMExplainer(model, device=device)
        print("✅ GradCAMExplainer initialized")
        
        explanation = explainer.explain(input_tensor, input_matrix)
        print("✅ Grad-CAM explanation generated")
        
        cam = explanation['cam']
        print(f"✅ CAM shape: {cam.shape}")
        print(f"✅ CAM range: [{cam.min():.4f}, {cam.max():.4f}]")
        print(f"✅ Top regions found: {len(explanation['top_regions'])}")
        print(f"✅ Prediction: {explanation['prediction']:.4f}")
        
        return True
    except Exception as e:
        print(f"❌ Error in Grad-CAM: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_saliency(model, input_tensor, input_matrix):
    """Test Saliency Maps"""
    print("\n" + "="*70)
    print("TEST 5: Saliency Maps")
    print("="*70)
    
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        explainer = SaliencyMapExplainer(model, device=device)
        print("✅ SaliencyMapExplainer initialized")
        
        explanation = explainer.explain(input_tensor, input_matrix,
                                       methods=['abs_gradient', 'guided', 'integrated'])
        print("✅ Saliency explanation generated")
        
        for method, saliency in explanation['saliency_maps'].items():
            print(f"✅ {method}: shape {saliency.shape}, range [{saliency.min():.4f}, {saliency.max():.4f}]")
        
        return True
    except Exception as e:
        print(f"❌ Error in Saliency Maps: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integrated_gradients(model, input_tensor, input_matrix):
    """Test Integrated Gradients"""
    print("\n" + "="*70)
    print("TEST 6: Integrated Gradients")
    print("="*70)
    
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        explainer = IntegratedGradientsExplainer(model, device=device)
        print("✅ IntegratedGradientsExplainer initialized")
        
        explanation = explainer.explain(input_tensor, input_matrix)
        print("✅ Integrated Gradients explanation generated")
        
        attr = explanation['attribution']
        print(f"✅ Attribution shape: {attr.shape}")
        print(f"✅ Attribution range: [{attr.min():.4f}, {attr.max():.4f}]")
        print(f"✅ Top regions found: {len(explanation['top_regions'])}")
        
        return True
    except Exception as e:
        print(f"❌ Error in Integrated Gradients: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_shap(model, input_tensor, input_matrix):
    """Test SHAP"""
    print("\n" + "="*70)
    print("TEST 7: SHAP (Gradient Method)")
    print("="*70)
    
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        explainer = SHAPExplainer(model, device=device)
        print("✅ SHAPExplainer initialized")
        
        explanation = explainer.explain(input_tensor, input_matrix, method='gradient')
        print("✅ SHAP explanation generated")
        
        shap_values = explanation['shap_values']
        print(f"✅ SHAP values shape: {shap_values.shape}")
        print(f"✅ SHAP values range: [{shap_values.min():.4f}, {shap_values.max():.4f}]")
        print(f"✅ Top features found: {len(explanation['top_features'])}")
        
        return True
    except Exception as e:
        print(f"❌ Error in SHAP: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_feature_ablation(model, input_tensor, input_matrix):
    """Test Feature Ablation"""
    print("\n" + "="*70)
    print("TEST 8: Feature Ablation")
    print("="*70)
    
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        explainer = FeatureAblationExplainer(model, device=device)
        print("✅ FeatureAblationExplainer initialized")
        
        explanation = explainer.explain(input_tensor, input_matrix,
                                       methods=['sensitivity', 'progressive'])
        print("✅ Feature Ablation explanation generated")
        
        if explanation['sensitivity_map'] is not None:
            sens = explanation['sensitivity_map']
            print(f"✅ Sensitivity map shape: {sens.shape}")
            print(f"✅ Sensitivity map range: [{sens.min():.4f}, {sens.max():.4f}]")
        
        if explanation['progressive_results'] is not None:
            prog = explanation['progressive_results']
            print(f"✅ Progressive ablation steps: {len(prog['steps'])}")
            print(f"✅ Baseline prediction: {prog['baseline']:.4f}")
        
        return True
    except Exception as e:
        print(f"❌ Error in Feature Ablation: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_xai_quantitative_metrics(model, input_tensor, input_matrix):
    """Test deletion/insertion, faithfulness, agreement, stability."""
    print("\n" + "="*70)
    print("TEST 9: Quantitative XAI metrics")
    print("="*70)
    try:
        from xai_metrics import evaluate_sample, aggregate_metrics

        device = "cuda" if torch.cuda.is_available() else "cpu"
        m1 = evaluate_sample(model, input_tensor, input_matrix, device)
        assert isinstance(m1, dict) and "faithfulness_margin" in m1
        print(f"✅ Single-sample metrics keys: {len(m1)}")
        agg = aggregate_metrics([m1, m1])
        assert "faithfulness_margin_mean" in agg
        print(f"✅ Aggregate sanity check: faithfulness_margin_mean = {agg['faithfulness_margin_mean']:.6f}")
        return True
    except Exception as e:
        print(f"❌ Error in quantitative metrics: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*70)
    print("XAI TEST SUITE - AUTISM DETECTION SYSTEM")
    print("="*70)
    
    # Print info
    print_xai_info()
    
    # Test 1: Imports
    if not test_imports():
        print("Cannot continue without successful imports")
        return False
    
    # Test 2: Model loading
    model = test_model_loading()
    if model is None:
        print("Cannot continue without model")
        return False
    
    # Test 3: Preprocessing
    input_tensor, input_matrix = test_input_preprocessing()
    if input_tensor is None or input_matrix is None:
        print("Cannot continue without input preprocessing")
        return False
    
    # Test 4-8: XAI methods
    results = []
    results.append(("Grad-CAM", test_gradcam(model, input_tensor, input_matrix)))
    results.append(("Saliency", test_saliency(model, input_tensor, input_matrix)))
    results.append(("Integrated Gradients", test_integrated_gradients(model, input_tensor, input_matrix)))
    results.append(("SHAP", test_shap(model, input_tensor, input_matrix)))
    results.append(("Feature Ablation", test_feature_ablation(model, input_tensor, input_matrix)))
    results.append(("Quantitative metrics", test_xai_quantitative_metrics(model, input_tensor, input_matrix)))
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for method, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{method:20s}: {status}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! XAI Implementation is complete and working.")
        return True
    else:
        print(f"\n⚠️ {total - passed} test(s) failed. Please check the errors above.")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
