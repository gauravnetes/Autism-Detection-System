import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Autism Detector AI | Ensemble Model",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="iq_brain_icon.png" # Optional: Add a .png icon if you have one
)

# Custom CSS for Professional UI
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    h1 {
        
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        font-weight: 700;
    }
    
    .badge {
        background-color: #e1f5fe;
        color: #0277bd;
        padding: 4px 8px;
        border-radius: 4px;
        font-size: 0.8em;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# UPGRADE: Pointing to the best performing model from the ensemble
MODEL_PATH = "ensemble_model_2_low_dropout.pth" 

# ==========================================
# 2. MODEL ARCHITECTURE
# ==========================================
class ConnectivityCNN(nn.Module):
    # UPGRADE: Default dropout set to 0.2 to match 'low_dropout' variant
    def __init__(self, dropout=0.2):
        super(ConnectivityCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((4, 4)),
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

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
@st.cache_resource
def load_model():
    try:
        # Initialize with the same architecture
        model = ConnectivityCNN(dropout=0.2)
        # Load the weights (map_location ensures it works on CPU if CUDA is missing)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
        model.eval()
        return model
    except FileNotFoundError:
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def process_uploaded_file(uploaded_file):
    try:
        matrix = np.load(uploaded_file)
        # NEW: Check for valid shape (must be at least 10x10)
        if matrix.shape[0] < 10 or matrix.shape[1] < 10:
            st.error(f"Error: The uploaded matrix is too small {matrix.shape}. It looks like an empty file.")
            return None
        return matrix
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None

# ==========================================
# 4. MAIN APP UI
# ==========================================
# Sidebar
st.sidebar.title("⚙️ Control Panel")
st.sidebar.markdown("---")
st.sidebar.subheader("Model Configuration")
st.sidebar.info("Using **Ensemble Member #2** (Low Dropout Variant) selected for highest validation accuracy (67.7%).")

# Model Viz in Sidebar
with st.sidebar.expander("View Model Architecture"):
    st.code("""
ConnectivityCNN(
  (features): Sequential(
    (0): Conv2d(1, 16, k=3)
    ...
  )
  (classifier): Sequential(
    (0): Flatten()
    (1): Dropout(p=0.2)
    (2): Linear(in=2048, out=128)
    ...
  )
    """, language="python")

st.sidebar.markdown("---")
st.sidebar.subheader("Calibration")
threshold = st.sidebar.slider("Decision Threshold", 0.0, 1.0, 0.60, 0.01, help="Adjust sensitivity.")

# Main Content
col_header, col_badge = st.columns([3, 1])
with col_header:
    st.title("AI-Powered Autism Detection")
    st.markdown("##### Deep Learning Diagnosis from Functional MRI Connectivity Matrices")
with col_badge:
    st.markdown("###")
    st.markdown('<span class="badge">Ensemble Member #2 Active</span>', unsafe_allow_html=True)

st.markdown("---")

col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.subheader("1. Input Data")
    
    # Instructions styled as a clean card
    with st.container():
        st.info("""
        **System Ready.**
        Upload a pre-processed `.npy` connectivity matrix derived from fMRI time-series data.
        """)
    
    uploaded_file = st.file_uploader("Upload Patient Scan", type=['npy'])

    st.markdown("OR")
    
    if st.button("🎲 Load Random Sample from Database"):
        try:
            # UPGRADE: Ensure this path is correct relative to your new folder structure
            full_data = np.load("processed_data/X_matrices.npy")
            random_idx = np.random.randint(0, len(full_data))
            st.session_state['demo_matrix'] = full_data[random_idx]
            st.success(f"Loaded Sample ID: {random_idx}")
        except:
            st.error("Database file (processed_data/X_matrices.npy) not found.")

with col2:
    # Determine which matrix to show
    input_matrix = None
    if uploaded_file is not None:
        input_matrix = process_uploaded_file(uploaded_file)
    elif 'demo_matrix' in st.session_state:
        input_matrix = st.session_state['demo_matrix']

    if input_matrix is not None:
        # 1. VISUALIZE
        st.subheader("2. Brain Connectivity Fingerprint")
        
        # Cleaner Plotting with better aesthetics
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.heatmap(input_matrix, cmap="magma", cbar=True, ax=ax, xticklabels=False, yticklabels=False)
        ax.set_title("Functional Connectivity Matrix (Correlation)", color='#34495e', fontsize=10)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")

        st.markdown("---")

        # 2. PREDICT
        st.subheader("3. Diagnostic Result")
        
        model = load_model()
        if model:
            # Ensure input shape is (1, 1, 64, 64) - Add batch and channel dims
            input_tensor = torch.tensor(input_matrix, dtype=torch.float32)
            if len(input_tensor.shape) == 2:
                input_tensor = input_tensor.unsqueeze(0).unsqueeze(0)
            
            with torch.no_grad():
                output = model(input_tensor)
                prob = torch.sigmoid(output).item()
            
            # Layout for metrics
            m_col1, m_col2, m_col3 = st.columns(3)

            # --- DYNAMIC THRESHOLD LOGIC ---
            if prob < threshold:
                # AUTISM DIAGNOSIS
                diagnosis = "ASD (Autism Spectrum Disorder)"
                color = "normal" # Streamlit uses 'normal' for red-ish in error state, or use specific logic
                if prob < 0.5:
                      conf_val = (1 - prob)
                else:
                      conf_val = 1 - (prob / threshold) * 0.5 
                
                with m_col1:
                    st.error("Prediction: ASD")
            else:
                # CONTROL DIAGNOSIS
                diagnosis = "Neurotypical (Control)"
                color = "inverse"
                conf_val = prob
                
                with m_col1:
                    st.success("Prediction: Control")

            with m_col2:
                st.metric("Model Confidence", f"{conf_val*100:.1f}%", delta_color=color)
            
            with m_col3:
                st.metric("Raw Probability", f"{prob:.4f}", help=f"Threshold set to {threshold}")

            # Probability Bar
            st.caption("Probability Scale (0.0 = ASD, 1.0 = Control)")
            st.progress(prob)
            
        else:
            st.error(f"Error: Model file '{MODEL_PATH}' not found. Please ensure the file is in the root directory.")

    else:
        # Empty State
        st.info("Waiting for input data...")