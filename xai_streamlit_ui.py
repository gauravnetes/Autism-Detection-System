"""
XAI Streamlit UI Components
Reusable Streamlit components for displaying XAI explanations
"""

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
import seaborn as sns
from typing import Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')


# ==========================================
# 1. CACHING & UTILITIES
# ==========================================

@st.cache_resource
def get_xai_models(_xai_relu_safe: int = 2):
    """Load all XAI explainers"""
    from xai_gradcam import GradCAMExplainer
    from xai_saliency import SaliencyMapExplainer
    from xai_integrated_gradients import IntegratedGradientsExplainer
    from xai_shap import SHAPExplainer
    from xai_feature_ablation import FeatureAblationExplainer
    from xai_utils import load_model
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model('ensemble_model_2_low_dropout.pth', device=device)
    
    return {
        'model': model,
        'gradcam': GradCAMExplainer(model, device=device),
        'saliency': SaliencyMapExplainer(model, device=device),
        'integrated_gradients': IntegratedGradientsExplainer(model, device=device),
        'shap': SHAPExplainer(model, device=device),
        'ablation': FeatureAblationExplainer(model, device=device),
        'device': device
    }


# ==========================================
# 2. VISUALIZATION COMPONENTS
# ==========================================

def display_prediction_card(prediction: float, threshold: float = 0.5):
    """Display diagnosis prediction card. `prediction` is P(Control) after sigmoid."""
    certainty = max(prediction, 1 - prediction)

    col1, col2, col3 = st.columns(3)

    with col1:
        if prediction > threshold:
            st.success("Prediction: Control")
        else:
            st.error("Prediction: ASD")

    with col2:
        st.metric(
            "Certainty vs chance",
            f"{certainty * 100:.1f}%",
            help="max(P(Control), P(ASD)); 100% = far from 50–50 guess",
        )

    with col3:
        st.metric("P(Control)", f"{prediction:.4f}", help=f"Sigmoid output; decision threshold = {threshold}")
        st.caption(f"P(ASD) = {1 - prediction:.4f}")

    st.caption("🔵 Autism ← P(Control) scale → Control 🟢")
    st.progress(prediction)


def display_gradcam(explanation: Dict, title: str = "Grad-CAM Heatmap"):
    """Display Grad-CAM visualization"""
    st.subheader(title)
    
    st.info("**Grad-CAM** shows which brain connectivity regions most influence the prediction.")
    
    fig = explanation.get('figure')
    if fig is None:
        from xai_gradcam import GradCAMExplainer
        explainer = GradCAMExplainer(explanation['model'])
        cam = explanation['cam']
        original = explanation['original_matrix']
        fig = explainer.visualize_cam(original, cam, title)
    
    st.pyplot(fig)
    
    # Top regions
    st.markdown("**Most Important Regions:**")
    top_regions = explanation.get('top_regions', [])
    
    region_text = ""
    for i, (x, y, importance) in enumerate(top_regions[:5]):
        region_text += f"- Region ({x}, {y}): {importance:.4f}\n"
    
    if region_text:
        st.code(region_text)
    else:
        st.write("No significant regions identified")


def display_saliency(explanation: Dict, title: str = "Saliency Maps"):
    """Display Saliency Maps visualization"""
    st.subheader(title)
    
    st.info("**Saliency Maps** show pixel-level importance using input gradients.")
    
    saliency_maps = explanation.get('saliency_maps', {})
    
    if not saliency_maps:
        st.warning("No saliency maps available")
        return
    
    # Tabs for different saliency methods
    tabs = st.tabs(list(saliency_maps.keys()))
    
    for tab, (method, saliency) in zip(tabs, saliency_maps.items()):
        with tab:
            original = explanation['original_matrix']
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Original
            sns.heatmap(original, cmap='coolwarm', cbar=True, ax=axes[0], 
                       xticklabels=False, yticklabels=False)
            axes[0].set_title(f'Original Matrix', fontweight='bold')
            
            # Saliency
            sns.heatmap(saliency, cmap='hot', cbar=True, ax=axes[1],
                       xticklabels=False, yticklabels=False)
            axes[1].set_title(f'{method.replace("_", " ").title()} Saliency', fontweight='bold')
            
            plt.tight_layout()
            st.pyplot(fig)


def display_integrated_gradients(explanation: Dict, title: str = "Integrated Gradients"):
    """Display Integrated Gradients visualization"""
    st.subheader(title)
    
    st.info("**Integrated Gradients** compute cumulative attribution from baseline to input.")
    
    attribution = explanation.get('attribution')
    if attribution is None:
        st.warning("No attribution data available")
        return
    
    original = explanation['original_matrix']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Original
    im1 = axes[0].imshow(original, cmap='coolwarm')
    axes[0].set_title('Original Matrix', fontweight='bold')
    plt.colorbar(im1, ax=axes[0])
    
    # Attribution
    im2 = axes[1].imshow(attribution, cmap='viridis')
    axes[1].set_title('Integrated Gradients', fontweight='bold')
    plt.colorbar(im2, ax=axes[1])
    
    # Overlay
    overlay = 0.5 * (original / (original.max() + 1e-8)) + 0.5 * attribution
    im3 = axes[2].imshow(overlay, cmap='magma')
    axes[2].set_title('Combined View', fontweight='bold')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Top regions
    top_regions = explanation.get('top_regions', [])
    st.markdown("**Top Attributed Regions:**")
    
    if top_regions:
        region_df_data = []
        for i, (x, y, importance) in enumerate(top_regions[:10]):
            region_df_data.append({
                'Rank': i + 1,
                'X': int(x),
                'Y': int(y),
                'Attribution Score': f"{importance:.4f}"
            })
        
        import pandas as pd
        st.dataframe(pd.DataFrame(region_df_data), use_container_width=True)


def display_shap(explanation: Dict, title: str = "SHAP Analysis"):
    """Display SHAP visualization"""
    st.subheader(title)
    
    st.info("**SHAP** provides game-theoretic explanations based on Shapley values.")
    
    shap_values = explanation.get('shap_values')
    if shap_values is None:
        st.warning("No SHAP values available")
        return
    
    original = explanation['original_matrix']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Original
    im1 = axes[0].imshow(original, cmap='coolwarm')
    axes[0].set_title('Original Matrix', fontweight='bold')
    plt.colorbar(im1, ax=axes[0])
    
    # SHAP values
    im2 = axes[1].imshow(shap_values, cmap='viridis')
    axes[1].set_title('SHAP Values', fontweight='bold')
    plt.colorbar(im2, ax=axes[1])
    
    # Overlay
    overlay = 0.5 * (original / (original.max() + 1e-8)) + 0.5 * shap_values
    im3 = axes[2].imshow(overlay, cmap='plasma')
    axes[2].set_title('Combined View', fontweight='bold')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Interpretation
    interpretation = explanation.get('interpretation', '')
    if interpretation:
        st.markdown("**Interpretation:**")
        st.text(interpretation)
    
    # Top features
    top_features = explanation.get('top_features', [])
    if top_features:
        st.markdown("**Top Contributing Features:**")
        
        feature_data = []
        for i, (x, y, score) in enumerate(top_features[:10]):
            feature_data.append({
                'Rank': i + 1,
                'X': int(x),
                'Y': int(y),
                'SHAP Value': f"{score:.4f}"
            })
        
        import pandas as pd
        st.dataframe(pd.DataFrame(feature_data), use_container_width=True)


def display_ablation(explanation: Dict, title: str = "Feature Ablation"):
    """Display Feature Ablation results"""
    st.subheader(title)
    
    st.info("**Feature Ablation** measures how removing brain regions affects predictions.")
    
    col1, col2 = st.columns(2)
    
    # Sensitivity map
    sensitivity_map = explanation.get('sensitivity_map')
    if sensitivity_map is not None:
        with col1:
            st.markdown("**Ablation Sensitivity Map**")
            original = explanation['original_matrix']
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            im1 = axes[0].imshow(original, cmap='coolwarm')
            axes[0].set_title('Original', fontweight='bold')
            plt.colorbar(im1, ax=axes[0])
            
            im2 = axes[1].imshow(sensitivity_map, cmap='hot')
            axes[1].set_title('Sensitivity', fontweight='bold')
            plt.colorbar(im2, ax=axes[1])
            
            plt.tight_layout()
            st.pyplot(fig)
    
    # Progressive ablation
    progressive = explanation.get('progressive_results')
    if progressive is not None:
        with col2:
            st.markdown("**Progressive Ablation Effect**")
            
            steps = [0] + progressive['steps']
            predictions = [progressive['baseline']] + progressive['predictions']
            
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(steps, predictions, marker='o', linewidth=2, markersize=8, color='#e74c3c')
            ax.fill_between(steps, predictions, alpha=0.3, color='#e74c3c')
            ax.set_xlabel('Ablated Regions', fontweight='bold')
            ax.set_ylabel('Prediction Probability', fontweight='bold')
            ax.set_title('Impact of Ablation', fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 1])
            
            plt.tight_layout()
            st.pyplot(fig)


def display_xai_quantitative_metrics_section(
    model, input_tensor: torch.Tensor, input_matrix: np.ndarray, device: str
):
    """Faithfulness, curves, cross-method agreement, stability (one button)."""
    st.subheader("Quantitative XAI metrics")
    st.caption(
        "Deletion/insertion vs fraction masked, masking faithfulness (top vs bottom vs random), "
        "Spearman agreement between Grad-CAM / IG / saliency, IG stability under small input noise."
    )
    if st.button("Compute quantitative metrics", key="compute_xai_metrics"):
        with st.spinner("Running evaluation (reuses explainers; may take ~1–2 min on CPU)..."):
            import pandas as pd
            from xai_metrics import (
                compute_maps_bundle,
                evaluate_from_maps,
                deletion_insertion_figure,
            )

            maps = compute_maps_bundle(model, input_tensor, input_matrix, device)
            metrics = evaluate_from_maps(model, input_matrix, device, maps)
            fig = deletion_insertion_figure(
                input_matrix, maps["integrated_gradients"], model, device
            )

            st.pyplot(fig)
            df = pd.DataFrame([metrics]).T
            df.columns = ["value"]
            st.dataframe(df, use_container_width=True)


def display_xai_summary(explanations: Dict):
    """Display summary of all XAI methods"""
    st.subheader("📊 XAI Summary Report")

    pred = explanations.get("prediction")
    if pred is None:
        for key in ("gradcam", "saliency", "ig", "shap", "ablation"):
            block = explanations.get(key)
            if isinstance(block, dict) and block.get("prediction") is not None:
                pred = block["prediction"]
                break
    if pred is None:
        pred = 0.0

    summary_text = f"""
    **Analysis Complete!**
    
    🧠 **Prediction**: {pred:.4f}
    📈 **Confidence**: {max(pred, 1 - pred)*100:.1f}%
    
    **Methods Applied:**
    - ✅ Grad-CAM: Attention maps
    - ✅ Saliency Maps: Pixel-level importance
    - ✅ Integrated Gradients: Cumulative attribution
    - ✅ SHAP: Game-theoretic explanations
    - ✅ Feature Ablation: Sensitivity analysis
    
    **Key Findings:**
    """
    
    st.markdown(summary_text)
    
    # Medical interpretation
    interpretation = f"""
    Based on the fMRI connectivity analysis, the model identifies 
    {'neurotypical patterns' if pred > 0.5 else 'autism-spectrum patterns'} 
    in the brain connectivity matrix with {max(pred, 1 - pred)*100:.1f}% confidence.
    
    The highlighted regions show areas of high importance for the diagnosis.
    """
    
    st.info(interpretation)


# ==========================================
# 3. XAI PAGE
# ==========================================

def xai_page(model, input_matrix: np.ndarray, input_tensor: torch.Tensor):
    """Main XAI explanation page"""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    st.header("🔍 Explainability Analysis")
    st.markdown("---")
    display_xai_quantitative_metrics_section(model, input_tensor, input_matrix, device)
    st.markdown("---")

    # Method selection
    st.subheader("Select Explanation Methods")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        use_gradcam = st.checkbox("Grad-CAM", value=True)
        use_saliency = st.checkbox("Saliency Maps", value=True)
    
    with col2:
        use_ig = st.checkbox("Integrated Gradients", value=True)
        use_shap = st.checkbox("SHAP", value=False)  # Slower method
    
    with col3:
        use_ablation = st.checkbox("Feature Ablation", value=True)
    
    # Run explanations
    if st.button("🚀 Generate Explanations", type="primary"):
        with st.spinner("Analyzing..."):
            explanations = {}
            
            # Grad-CAM
            if use_gradcam:
                with st.status("Computing Grad-CAM...", expanded=False):
                    from xai_gradcam import GradCAMExplainer
                    gradcam = GradCAMExplainer(model, device=device)
                    explanations['gradcam'] = gradcam.explain(input_tensor, input_matrix)
            
            # Saliency
            if use_saliency:
                with st.status("Computing Saliency Maps...", expanded=False):
                    from xai_saliency import SaliencyMapExplainer
                    saliency = SaliencyMapExplainer(model, device=device)
                    explanations['saliency'] = saliency.explain(input_tensor, input_matrix)
            
            # Integrated Gradients
            if use_ig:
                with st.status("Computing Integrated Gradients...", expanded=False):
                    from xai_integrated_gradients import IntegratedGradientsExplainer
                    ig = IntegratedGradientsExplainer(model, device=device)
                    explanations['ig'] = ig.explain(input_tensor, input_matrix)
            
            # SHAP
            if use_shap:
                with st.status("Computing SHAP (this may take a while)...", expanded=False):
                    from xai_shap import SHAPExplainer
                    shap_exp = SHAPExplainer(model, device=device)
                    explanations['shap'] = shap_exp.explain(input_tensor, input_matrix, method='gradient')
            
            # Ablation
            if use_ablation:
                with st.status("Computing Feature Ablation...", expanded=False):
                    from xai_feature_ablation import FeatureAblationExplainer
                    ablation = FeatureAblationExplainer(model, device=device)
                    explanations['ablation'] = ablation.explain(input_tensor, input_matrix)
            
            st.session_state.explanations = explanations
            st.success("Analysis complete!")
    
    # Display results
    if 'explanations' in st.session_state:
        explanations = st.session_state.explanations
        
        st.markdown("---")
        display_xai_summary(explanations)
        st.markdown("---")
        
        # Tabs for each method
        tabs_list = []
        tabs_explanations = []
        
        if 'gradcam' in explanations:
            tabs_list.append("Grad-CAM")
            tabs_explanations.append(('gradcam', display_gradcam))
        
        if 'saliency' in explanations:
            tabs_list.append("Saliency")
            tabs_explanations.append(('saliency', display_saliency))
        
        if 'ig' in explanations:
            tabs_list.append("Integrated Gradients")
            tabs_explanations.append(('ig', display_integrated_gradients))
        
        if 'shap' in explanations:
            tabs_list.append("SHAP")
            tabs_explanations.append(('shap', display_shap))
        
        if 'ablation' in explanations:
            tabs_list.append("Ablation")
            tabs_explanations.append(('ablation', display_ablation))
        
        if tabs_list:
            tabs = st.tabs(tabs_list)
            
            for tab, (method_key, display_func) in zip(tabs, tabs_explanations):
                with tab:
                    display_func(explanations[method_key])


def mini_xai_summary(model, input_matrix: np.ndarray, input_tensor: torch.Tensor):
    """Mini XAI summary for main page"""
    
    if st.button("💡 Generate Quick Explanation"):
        with st.spinner("Computing Grad-CAM..."):
            from xai_gradcam import GradCAMExplainer
            
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            gradcam = GradCAMExplainer(model, device=device)
            
            cam = gradcam.generate_cam(input_tensor)
            top_regions = gradcam.get_top_regions(cam, num_regions=5)
            
            # Display
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Important Brain Regions:**")
                for i, (x, y, importance) in enumerate(top_regions):
                    st.write(f"{i+1}. Region ({x}, {y}): {importance:.4f}")
            
            with col2:
                fig = gradcam.visualize_cam(input_matrix, cam, "Key Brain Regions")
                st.pyplot(fig)
