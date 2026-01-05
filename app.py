import streamlit as st
import numpy as np
import plotly.graph_objects as go
import logic
import os

st.set_page_config(page_title="Spherical Separation 3D", layout="wide")

st.title("Spherical Separation with Gaussian Kernel")
st.markdown("""
This application implements a **Spherical Separation** algorithm using a Gaussian Kernel to classify 3D data.
It replicates the functionality of the original Octave project with an enhanced interactive 3D interface.
""")

# --- Sidebar Controls ---
st.sidebar.header("Configuration")

# File Selection
curr_dir = os.getcwd()
default_file = os.path.join(curr_dir, 'dataset63.mat')
uploaded_file = st.sidebar.file_uploader("Upload .mat dataset", type=['mat'])

if uploaded_file is not None:
    # Save temp file to load
    with open("temp_dataset.mat", "wb") as f:
        f.write(uploaded_file.getbuffer())
    data_path = "temp_dataset.mat"
elif os.path.exists(default_file):
    data_path = default_file
    st.sidebar.info(f"Using default file: {os.path.basename(default_file)}")
else:
    st.sidebar.warning("Please upload a .mat file.")
    data_path = None

# Parameters
sigma = st.sidebar.number_input("Sigma (Kernel Width)", min_value=0.1, value=5.0, step=0.5)
folds_outer = st.sidebar.slider("Outer Folds (CV)", 2, 20, 10)
folds_inner = st.sidebar.slider("Inner Folds (Model Selection)", 2, 10, 5)

run_btn = st.sidebar.button("Run Analysis", type="primary")

# --- Main Logic ---
if run_btn and data_path:
    with st.spinner("Running Bilevel Cross-Validation... This may take a moment."):
        try:
            # Load Data
            X, y = logic.load_data(data_path)
            
            # Run Analysis
            metrics, last_model, best_C = logic.run_analysis(X, y, sigma, folds_outer, folds_inner)
            
            # --- Results Section ---
            
            # 1. Metrics Grid
            st.header("Performance Metrics (Average)")
            
            c1, c2, c3, c4 = st.columns(4)
            
            # Training Metrics
            c1.markdown("### Training")
            c1.metric("Correctness", f"{np.mean(metrics['train_acc'])*100:.2f}%")
            c2.metric("Sensitivity", f"{np.mean(metrics['train_sens'])*100:.2f}%")
            c3.metric("Specificity", f"{np.mean(metrics['train_spec'])*100:.2f}%")
            c4.metric("F-score", f"{np.mean(metrics['train_fscore']):.4f}")
            
            st.divider()
            
            c1_t, c2_t, c3_t, c4_t = st.columns(4)
            # Testing Metrics
            c1_t.markdown("### Testing")
            c1_t.metric("Correctness", f"{np.mean(metrics['test_acc'])*100:.2f}%")
            c2_t.metric("Sensitivity", f"{np.mean(metrics['test_sens'])*100:.2f}%")
            c3_t.metric("Specificity", f"{np.mean(metrics['test_spec'])*100:.2f}%")
            c4_t.metric("F-score", f"{np.mean(metrics['test_fscore']):.4f}")
            
            st.divider()
            
            # 2. 3D Visualization
            if last_model:
                st.header("3D Visualization (Last Fold Model)")
                z_final, x0_final, X_norm, y_norm = last_model
                
                # Separate classes
                A = X_norm[y_norm == 1]
                B = X_norm[y_norm == -1]
                
                fig = go.Figure()
                
                # Plot Class A (+1)
                fig.add_trace(go.Scatter3d(
                    x=A[:,0], y=A[:,1], z=A[:,2],
                    mode='markers',
                    marker=dict(size=5, color='red', symbol='circle'),
                    name='Class A (+1)'
                ))
                
                # Plot Class B (-1)
                fig.add_trace(go.Scatter3d(
                    x=B[:,0], y=B[:,1], z=B[:,2],
                    mode='markers',
                    marker=dict(size=5, color='blue', symbol='x'),
                    name='Class B (-1)'
                ))
                
                # Plot Center
                fig.add_trace(go.Scatter3d(
                    x=x0_final[:,0], y=x0_final[:,1], z=x0_final[:,2],
                    mode='markers',
                    marker=dict(size=8, color='black', symbol='diamond'),
                    name='Sphere Center'
                ))
                
                # Visualizing the Sphere
                # In kernel space, the boundary is d^2(x, x0) = z
                # 2 - 2*k(x,x0) = z  =>  k(x,x0) = 1 - z/2
                # exp(-||x-x0||^2 / 2sigma^2) = 1 - z/2
                # ||x-x0||^2 = -2*sigma^2 * ln(1 - z/2)
                # R = sqrt( ... )
                
                term = 1 - z_final/2
                if term > 0:
                    R_sq = -2 * (sigma**2) * np.log(term)
                    
                    if R_sq > 0:
                        R = np.sqrt(R_sq)
                        
                        # Create a wireframe sphere
                        u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:15j]
                        x_sph = R * np.cos(u) * np.sin(v) + x0_final[0,0]
                        y_sph = R * np.sin(u) * np.sin(v) + x0_final[0,1]
                        z_sph = R * np.cos(v) + x0_final[0,2]
                        
                        fig.add_trace(go.Surface(
                            x=x_sph, y=y_sph, z=z_sph,
                            opacity=0.3,
                            colorscale='Greys',
                            showscale=False,
                            name='Separating Sphere'
                        ))
                    else:
                        st.warning(f"Calculated radius squared is non-positive ({R_sq:.2f}). Sphere effectively collapsed.")
                else:
                     st.warning("Term (1 - z/2) <= 0. Cannot compute real radius.")

                fig.update_layout(
                    scene=dict(
                        xaxis_title='X1',
                        yaxis_title='X2',
                        zaxis_title='X3'
                    ),
                    margin=dict(l=0, r=0, b=0, t=0),
                    height=700
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                st.caption(f"Visualization based on the model from the last CV fold. Best C: {best_C:.2f}")

        except Exception as e:
            st.error(f"An error occurred during execution: {e}")
            st.exception(e)

elif not data_path:
    st.info("Awaiting dataset...")

