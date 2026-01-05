import numpy as np
import scipy.io
import scipy.optimize
from scipy.spatial.distance import cdist
import h5py

def load_octave_text(filepath):
    """
    Parses an Octave text format file to extract X and y matrices.
    """
    data = {}
    current_name = None
    current_rows = 0
    current_cols = 0
    current_data = []
    reading_data = False
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
            
        if line.startswith("# name:"):
            current_name = line.split(":")[1].strip()
            reading_data = False
        elif line.startswith("# type: matrix"):
            pass # Expect rows/cols next
        elif line.startswith("# rows:"):
            current_rows = int(line.split(":")[1].strip())
        elif line.startswith("# columns:"):
            current_cols = int(line.split(":")[1].strip())
            # Data starts after this
            current_data = []
            reading_data = True
        elif reading_data:
            # Read data lines
            # For a matrix, it might be one row per line
            # Collect lines until we have enough rows
            vals = []
            target_lines = current_rows
            
            # Start reading matrix block
            # Be careful: sometimes Octave puts multiple numbers on one line or one row per line
            # In the provided file, it looks like one row per line
            
            # Let's collect lines until we hit a # or EOF
            while i < len(lines) and not lines[i].strip().startswith("#"):
                row_vals = [float(x) for x in lines[i].strip().split()]
                if row_vals:
                    current_data.append(row_vals)
                i += 1
            
            if current_name:
                data[current_name] = np.array(current_data)
            
            # Backtrack one line because outer loop increments i
            i -= 1
            reading_data = False
            
        i += 1
        
    if 'X' not in data or 'y' not in data:
        raise ValueError("File parsed but X or y variables missing.")
        
    return data['X'], data['y'].ravel()

def load_data(filepath):
    """
    Loads dataset from .mat file. Handles v7, v7.3 (HDF5), and Octave Text format.
    """
    # 1. Try Scipy (v7 binary)
    try:
        mat = scipy.io.loadmat(filepath)
        X = mat['X']
        y = mat['y'].ravel()
        return X, y
    except Exception:
        pass # Fallback
        
    # 2. Try H5PY (v7.3 binary)
    try:
        with h5py.File(filepath, 'r') as f:
            X = np.array(f['X']).T
            y = np.array(f['y']).T.ravel()
        return X, y
    except Exception:
        pass # Fallback

    # 3. Try Octave Text Format
    try:
        return load_octave_text(filepath)
    except Exception as e:
        raise ValueError(f"Could not load data (tried Scipy, H5PY, Text): {e}")

def gaussian_kernel_matrix(X, Y, sigma):
    """
    Computes Gaussian Kernel matrix between X and Y.
    K(x, y) = exp(-||x-y||^2 / (2*sigma^2))
    """
    dists_sq = cdist(X, Y, metric='sqeuclidean')
    return np.exp(-dists_sq / (2 * sigma**2))

def train_sphere_separation(A, B, C, sigma):
    """
    Trains the Spherical Separation model using Linear Programming.
    A: Positive class points (+1)
    B: Negative class points (-1)
    C: Regularization parameter
    sigma: Kernel width
    
    Returns:
    z: Squared radius parameter
    x0: Center of the sphere (in feature space, but here x0 is pre-calculated as mean of A)
    """
    m = A.shape[0]
    k = B.shape[0]
    
    # x0 is the centroid of A (class +1) - heuristic from the paper/code
    x0 = np.mean(A, axis=0).reshape(1, -1)
    
    # Calculate squared kernelized distances to center x0
    # d^2(x, x0) = 2 - 2*K(x, x0)
    
    # K(A, x0)
    K_A_x0 = gaussian_kernel_matrix(A, x0, sigma).flatten()
    dist_sq_A = 2 - 2 * K_A_x0
    
    # K(B, x0)
    K_B_x0 = gaussian_kernel_matrix(B, x0, sigma).flatten()
    dist_sq_B = 2 - 2 * K_B_x0
    
    # --- Formulate LP ---
    # Variables: u = [z, xi_1...xi_m, psi_1...psi_k]
    # Total variables: 1 + m + k
    
    # Objective: min z + C*sum(xi) + C*sum(psi)
    c_obj = np.concatenate(([1], C * np.ones(m), C * np.ones(k)))
    
    # Constraints:
    # 1. -z - xi_i <= -d^2(a_i, x0)
    # 2.  z - psi_i <=  d^2(b_i, x0)
    
    # A_ub matrix
    # Coeffs for z: -1 for first set, +1 for second set
    col_z = np.concatenate((-np.ones(m), np.ones(k))).reshape(-1, 1)
    
    # Coeffs for xi: -eye(m) top, zeros bottom
    block_xi = np.vstack((-np.eye(m), np.zeros((k, m))))
    
    # Coeffs for psi: zeros top, -eye(k) bottom
    block_psi = np.vstack((np.zeros((m, k)), -np.eye(k)))
    
    A_ineq = np.hstack((col_z, block_xi, block_psi))
    
    b_ineq = np.concatenate((-dist_sq_A, dist_sq_B))
    
    # Bounds: z is free (or >=0 typically, code says lb=0 for all), xi>=0, psi>=0
    # We can rely on default bounds (0, None) for all vars since z represents r^2 approx
    bounds = [(0, None)] * (1 + m + k)
    
    res = scipy.optimize.linprog(c=c_obj, A_ub=A_ineq, b_ub=b_ineq, bounds=bounds, method='highs')
    
    if res.success:
        z = res.x[0]
    else:
        z = 0
        
    return z, x0

def predict_sphere(X_test, x0, z, sigma):
    """
    Predicts class labels based on the learned sphere.
    Returns +1 for inside/on sphere, -1 for outside.
    """
    K_val = gaussian_kernel_matrix(X_test, x0, sigma).flatten()
    dist_sq = 2 - 2 * K_val
    
    # Prediction: if dist_sq <= z -> +1, else -1
    preds = np.where(dist_sq <= z + 1e-6, 1, -1)
    return preds

def calculate_metrics(y_true, y_pred):
    """
    Calculates Accuracy, Sensitivity, Specificity, F-score.
    """
    TP = np.sum((y_pred == 1) & (y_true == 1))
    TN = np.sum((y_pred == -1) & (y_true == -1))
    FP = np.sum((y_pred == 1) & (y_true == -1))
    FN = np.sum((y_pred == -1) & (y_true == 1))
    
    acc = (TP + TN) / len(y_true)
    sens = TP / (TP + FN) if (TP + FN) > 0 else 0
    spec = TN / (TN + FP) if (TN + FP) > 0 else 0
    fscore = (2 * TP) / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0
    
    return acc, sens, spec, fscore

def run_analysis(X, y, sigma=5, k_fold_outer=10, k_fold_inner=5):
    """
    Runs the full Bilevel Cross Validation analysis.
    """
    from sklearn.model_selection import KFold
    
    # Normalize Data (Z-score)
    X = (X - np.mean(X, axis=0)) / np.std(X, axis=0)
    
    N_samples = X.shape[0]
    
    # Results dictionary
    metrics = {
        'train_acc': [], 'train_sens': [], 'train_spec': [], 'train_fscore': [],
        'test_acc': [], 'test_sens': [], 'test_spec': [], 'test_fscore': []
    }
    
    # Outer CV
    # Shuffle is important
    kf_outer = KFold(n_splits=k_fold_outer, shuffle=True, random_state=42)
    
    fold_idx = 0
    last_best_C = 0
    last_model = None # Store (z, x0) of the last fold for plotting
    
    for train_index, test_index in kf_outer.split(X):
        fold_idx += 1
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        # Local split for C_min calculation
        A_loc = X_train[y_train == 1]
        B_loc = X_train[y_train == -1]
        r_loc = min(len(A_loc), len(B_loc))
        
        C_min = 1.0 / (2.0 * r_loc) if r_loc > 0 else 0.1
        C_grid = C_min * np.array([1, 10, 50, 100, 500, 1000])
        
        # Inner CV for Model Selection
        best_acc_inner = -1
        best_C = C_grid[0]
        
        kf_inner = KFold(n_splits=k_fold_inner, shuffle=True, random_state=fold_idx) # Vary seed
        
        for c_val in C_grid:
            acc_accum = 0
            for tr_in_idx, val_in_idx in kf_inner.split(X_train):
                X_tr_in, X_val_in = X_train[tr_in_idx], X_train[val_in_idx]
                y_tr_in, y_val_in = y_train[tr_in_idx], y_train[val_in_idx]
                
                A_in = X_tr_in[y_tr_in == 1]
                B_in = X_tr_in[y_tr_in == -1]
                
                z_opt, x0_in = train_sphere_separation(A_in, B_in, c_val, sigma)
                preds = predict_sphere(X_val_in, x0_in, z_opt, sigma)
                acc_accum += np.mean(preds == y_val_in)
            
            avg_acc = acc_accum / k_fold_inner
            if avg_acc > best_acc_inner:
                best_acc_inner = avg_acc
                best_C = c_val
                
        last_best_C = best_C
        
        # Final Training on Outer Fold
        z_final, x0_final = train_sphere_separation(A_loc, B_loc, best_C, sigma)
        
        # Metrics - Training
        tr_preds = predict_sphere(X_train, x0_final, z_final, sigma)
        tr_acc, tr_sens, tr_spec, tr_f = calculate_metrics(y_train, tr_preds)
        metrics['train_acc'].append(tr_acc)
        metrics['train_sens'].append(tr_sens)
        metrics['train_spec'].append(tr_spec)
        metrics['train_fscore'].append(tr_f)
        
        # Metrics - Testing
        te_preds = predict_sphere(X_test, x0_final, z_final, sigma)
        te_acc, te_sens, te_spec, te_f = calculate_metrics(y_test, te_preds)
        metrics['test_acc'].append(te_acc)
        metrics['test_sens'].append(te_sens)
        metrics['test_spec'].append(te_spec)
        metrics['test_fscore'].append(te_f)
        
        # Print progress similar to Octave
        print(f"Outer Fold {fold_idx}: Best C={best_C:.6f}, Test Acc={te_acc*100:.2f}%")
        
        # Save last model for visualization
        if fold_idx == k_fold_outer:
            last_model = (z_final, x0_final, X, y) # Save full normalized dataset for plot

    return metrics, last_model, last_best_C
