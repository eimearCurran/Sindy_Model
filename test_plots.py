import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import h5py
from scipy.interpolate import interp1d
from Autoencoder import Cond_Autoencoder
from functions import load_hdf5_data, prepare_train_test_data
from sindy_functions_masking import build_hybrid_library

def simulate_discrete_dynamics(Xi, Z_initial, alpha_data, alpha_dot_data, time_points, 
                              threshold=0.00, integration_method='rk4'):
    """
    Discrete-time integration of SINDY dynamics.
    
    Parameters:
    -----------
    Xi : numpy array
        SINDy coefficients
    Z_initial : array-like
        Initial latent state [z1, z2]
    alpha_data : numpy array
        Alpha values at each time point (radians)
    alpha_dot_data : numpy array
        Alpha_dot values at each time point (radians/sec)
    time_points : numpy array
        Time points for integration
    threshold : float
        Threshold for coefficient sparsification
    integration_method : str
        Integration method: 'euler', 'rk2', or 'rk4'
        
    Returns:
    --------
    Z_pred : numpy array
        Predicted latent states at each time point
    """
    # Ensure inputs are numpy arrays
    Z_initial = np.array(Z_initial).flatten()
    time_points = np.array(time_points).flatten()
    alpha_data = np.array(alpha_data).flatten()
    alpha_dot_data = np.array(alpha_dot_data).flatten()
    
    n_steps = len(time_points)
    n_latent = len(Z_initial)
    
    # Initialize output array
    Z_pred = np.zeros((n_steps, n_latent))
    Z_pred[0] = Z_initial
    
    # Apply threshold to coefficients
    Xi_thresholded = Xi.copy()
    Xi_thresholded[np.abs(Xi_thresholded) < threshold] = 0
    
    print(f"  Non-zero coefficients: {np.sum(np.abs(Xi_thresholded) > 0)}/{Xi_thresholded.size}")
    print(f"  Using {integration_method} integration with {n_steps} steps")
    
    # Time step sizes (can be non-uniform)
    dt = np.diff(time_points)
    
    # Helper function to compute derivative
    def compute_derivative(z_state, alpha_val, alpha_dot_val):
        z_tensor = torch.from_numpy(z_state).float().reshape(1, -1)
        alpha_tensor = torch.tensor([[alpha_val]], dtype=torch.float32)
        alpha_dot_tensor = torch.tensor([[alpha_dot_val]], dtype=torch.float32)
        
        result = build_hybrid_library(z_tensor, alpha_tensor, alpha_dot_tensor)
        
        # Get theta from the result
        if len(result) >= 3:
            theta = result[2]  # Third return value should be numpy array
        else:
            theta = result[0]  # Fallback to first return value
        
        # If theta is torch tensor, convert to numpy
        if isinstance(theta, torch.Tensor):
            theta = theta.detach().numpy()
        
        # Ensure theta is 2D for matrix multiplication
        theta = np.atleast_2d(theta)
        
        # Verify shape matches Xi
        if theta.shape[1] != Xi_thresholded.shape[0]:
            # Fix shape mismatch
            if theta.shape[1] > Xi_thresholded.shape[0]:
                theta = theta[:, :Xi_thresholded.shape[0]]
            else:
                # Pad with zeros
                pad_width = ((0, 0), (0, Xi_thresholded.shape[0] - theta.shape[1]))
                theta = np.pad(theta, pad_width, mode='constant')
        
        # Compute derivative: dz/dt = Θ(z, α, α_dot) · Ξ
        return (theta @ Xi_thresholded).flatten()
    
    if integration_method == 'euler':
        # Simple forward Euler integration
        for i in range(n_steps-1):
            # Compute derivative at current state
            dzdt = compute_derivative(Z_pred[i], alpha_data[i], alpha_dot_data[i])
            
            # Euler step
            Z_pred[i+1] = Z_pred[i] + dzdt * dt[i]
    
    elif integration_method == 'rk2':
        # Second-order Runge-Kutta (midpoint method)
        for i in range(n_steps-1):
            current_dt = dt[i]
            
            # Stage 1: Compute derivative at current state
            k1 = compute_derivative(Z_pred[i], alpha_data[i], alpha_dot_data[i])
            
            # Stage 2: Compute derivative at midpoint
            z_mid = Z_pred[i] + 0.5 * k1 * current_dt
            alpha_mid = 0.5 * (alpha_data[i] + alpha_data[i+1])  # Average alpha
            alpha_dot_mid = 0.5 * (alpha_dot_data[i] + alpha_dot_data[i+1])  # Average alpha_dot
            
            k2 = compute_derivative(z_mid, alpha_mid, alpha_dot_mid)
            
            # RK2 update
            Z_pred[i+1] = Z_pred[i] + k2 * current_dt
    
    elif integration_method == 'rk4':
        # Fourth-order Runge-Kutta
        for i in range(n_steps-1):
            current_dt = dt[i]
            
            # Stage 1
            k1 = compute_derivative(Z_pred[i], alpha_data[i], alpha_dot_data[i])
            
            # Stage 2
            z2 = Z_pred[i] + 0.5 * k1 * current_dt
            alpha_mid1 = 0.5 * (alpha_data[i] + alpha_data[i+1])
            alpha_dot_mid1 = 0.5 * (alpha_dot_data[i] + alpha_dot_data[i+1])
            k2 = compute_derivative(z2, alpha_mid1, alpha_dot_mid1)
            
            # Stage 3
            z3 = Z_pred[i] + 0.5 * k2 * current_dt
            k3 = compute_derivative(z3, alpha_mid1, alpha_dot_mid1)
            
            # Stage 4
            z4 = Z_pred[i] + k3 * current_dt
            k4 = compute_derivative(z4, alpha_data[i+1], alpha_dot_data[i+1])
            
            # RK4 update
            Z_pred[i+1] = Z_pred[i] + (current_dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    
    else:
        raise ValueError(f"Unknown integration method: {integration_method}")
    
    return Z_pred

def load_models_and_data(checkpoint_path, data_file_path, sindy_checkpoint_path=None, device=None):
    """
    Load trained models and data for analysis.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    encoding_dim = checkpoint['encoding_dim']
    
    autoencoder = Cond_Autoencoder(input_dim=10, encoding_dim=encoding_dim)
    autoencoder.load_state_dict(checkpoint['model_state_dict'])
    autoencoder.to(device)
    autoencoder.eval()
    
    dataloaders, tensors, targets, global_scaler, _ = load_hdf5_data(data_file_path)
    
    # only using one case
    train_cases = ['step_aoa0.0_amp10.0_ramp10.00']
    val_cases =  ['step_aoa0.0_amp10.0_ramp10.00']
    test_cases =  ['step_aoa0.0_amp10.0_ramp10.00']

    train_loaders, val_loaders, test_loaders = prepare_train_test_data(
        (dataloaders, tensors, targets),
        train_cases=train_cases,
        val_cases=val_cases,
        test_cases=test_cases,
        batch_size=32
    )
    
    # Load SINDy coefficients if available
    Xi = None
    if sindy_checkpoint_path and os.path.exists(sindy_checkpoint_path):
        sindy_checkpoint = torch.load(sindy_checkpoint_path, map_location='cpu')
        if 'sindy_nonlinear' in sindy_checkpoint:
            Xi = sindy_checkpoint['sindy_nonlinear']['Xi'].detach().numpy()
            print(f"Loaded SINDy coefficients with shape: {Xi.shape}")
        else:
            print("Warning: 'sindy_nonlinear' not found in checkpoint")
            Xi = sindy_checkpoint.get('Xi', sindy_checkpoint.get('sindy_coeffs', None))
    elif 'sindy_nonlinear' in checkpoint:
        # Check if SINDy coefficients are in the main checkpoint
        Xi = checkpoint['sindy_nonlinear']['Xi'].detach().numpy()
        print(f"Loaded SINDy coefficients from main checkpoint with shape: {Xi.shape}")
    
    return {
        'autoencoder': autoencoder,
        'encoding_dim': encoding_dim,
        'tensors': tensors,
        'targets': targets,
        'test_loaders': test_loaders,
        'device': device,
        'global_scaler': global_scaler,
        'Xi': Xi
    }

def plot_3d_latent_space_comparison(test_case_name, models_data, save_path=None, 
                                   integration_method='rk4', threshold=0.01):
    """
    Plot 3D comparison of true vs predicted latent space trajectories.
    """
    autoencoder = models_data['autoencoder']
    tensors = models_data['tensors']
    targets = models_data['targets']
    device = models_data['device']
    Xi = models_data.get('Xi')
    
    if test_case_name not in tensors:
        print(f"Test case '{test_case_name}' not found in data.")
        print(f"Available test cases: {list(tensors.keys())}")
        return
    
    if Xi is None:
        print("Warning: No SINDy coefficients found. Cannot simulate dynamics.")
        return
    
    cp_data = tensors[test_case_name].float().to(device)
    y_data = targets[test_case_name].float().to(device)
    
    print(f"Processing test case: {test_case_name}")
    print(f"  Time steps: {cp_data.shape[0]}")
    print(f"  SINDy coefficients shape: {Xi.shape}")
    print(f"  Integration method: {integration_method}")
    
    with torch.no_grad():
        # Convert alpha from degrees to radians
        alpha_true = y_data[:, 3].unsqueeze(-1) * (np.pi / 180.0)
        alpha_true = alpha_true.to(device)

        cl_true = y_data[:, 0].unsqueeze(-1).to(device)
        cd_true = y_data[:, 1].unsqueeze(-1).to(device)
        cm_true = y_data[:, 2].unsqueeze(-1).to(device)

        # Get true latent states from autoencoder
        reconstructed, cl_pred, cd_pred, cm_pred, Z_true = autoencoder(cp_data, alpha_true)
        Z_true_np = Z_true.cpu().detach().numpy()
        
        # Get alpha_dot in radians/sec
        alpha_dot = y_data[:, 4].unsqueeze(-1) * (np.pi / 180.0)
        
        # Prepare time array
        n_time = cp_data.shape[0]
        time_points = np.linspace(0, n_time * 0.01, n_time)
        
        # Convert to numpy for simulation
        alpha_trajectory = alpha_true.cpu().detach().numpy().flatten()
        alpha_dot_trajectory = alpha_dot.cpu().detach().numpy().flatten()
        
        # Simulate dynamics using discrete integration
        print("  Simulating SINDY dynamics with discrete integration...")
        try:
            Z_pred_np = simulate_discrete_dynamics(
                Xi=Xi,
                Z_initial=Z_true_np[0],
                alpha_data=alpha_trajectory,
                alpha_dot_data=alpha_dot_trajectory,
                time_points=time_points,
                threshold=threshold,
                integration_method=integration_method
            )
            
            # Should match exactly, but handle edge cases
            if Z_pred_np.shape[0] != n_time:
                print(f"  WARNING: Simulation returned {Z_pred_np.shape[0]} time points, expected {n_time}")
                if Z_pred_np.shape[0] < n_time:
                    # Pad with last value
                    pad_rows = n_time - Z_pred_np.shape[0]
                    Z_pred_np = np.pad(Z_pred_np, ((0, pad_rows), (0, 0)), mode='edge')
                else:
                    # Truncate
                    Z_pred_np = Z_pred_np[:n_time]
            
        except Exception as e:
            print(f"  ERROR in SINDY simulation: {e}")
            import traceback
            traceback.print_exc()
            Z_pred_np = np.zeros_like(Z_true_np)
        
        # Convert back to torch for decoding
        Z_pred = torch.from_numpy(Z_pred_np).float().to(device)
        
        # Decode to get force coefficients
        cl_sim = autoencoder.head_cl(torch.cat([Z_pred, alpha_true], dim=-1))
        cd_sim = autoencoder.head_cd(torch.cat([Z_pred, alpha_true], dim=-1))
        cm_sim = autoencoder.head_cm(torch.cat([Z_pred, alpha_true], dim=-1))

    # Get alpha in degrees for plotting
    alpha_np = y_data[:, 3].cpu().detach().numpy()
    
    # Calculate RMSE for z1 and z2
    z1_rmse = np.sqrt(np.mean((Z_true_np[:, 0] - Z_pred_np[:, 0])**2))
    z2_rmse = np.sqrt(np.mean((Z_true_np[:, 1] - Z_pred_np[:, 1])**2))
    
    print(f"  z1 RMSE: {z1_rmse:.6f}")
    print(f"  z2 RMSE: {z2_rmse:.6f}")
    
    # Create figure with 3D axis
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot true trajectory with solid blue color
    ax.plot(Z_true_np[:, 0], Z_true_np[:, 1], alpha_np,
             color='blue', linewidth=2, label='True Path')
    ax.scatter(Z_true_np[:, 0], Z_true_np[:, 1], alpha_np,
               color='blue', s=20, alpha=0.7, label='True Points')
    
    # Plot predicted trajectory with solid red color
    ax.plot(Z_pred_np[:, 0], Z_pred_np[:, 1], alpha_np,
             color='red', linewidth=2, linestyle='--', label='Predicted Path')
    ax.scatter(Z_pred_np[:, 0], Z_pred_np[:, 1], alpha_np,
               color='red', s=20, alpha=0.7, marker='^', label='Predicted Points')
        
    ax.set_xlabel('$z_1$', fontsize=12, labelpad=10)
    ax.set_ylabel('$z_2$', fontsize=12, labelpad=10)
    ax.set_zlabel('$\\alpha$ (deg)', fontsize=12, labelpad=10)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)    
    plt.tight_layout()
    
    if save_path:
        base_path = os.path.splitext(save_path)[0]
        plt.savefig(f"{base_path}_3d.png", dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # Create comprehensive comparison plots
    fig2, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Convert to numpy arrays
    cl_true_np = cl_true.cpu().detach().numpy().flatten()
    cd_true_np = cd_true.cpu().detach().numpy().flatten()
    cm_true_np = cm_true.cpu().detach().numpy().flatten()
    cl_pred_np = cl_pred.cpu().detach().numpy().flatten()
    cd_pred_np = cd_pred.cpu().detach().numpy().flatten()
    cm_pred_np = cm_pred.cpu().detach().numpy().flatten()
    cl_sim_np = cl_sim.cpu().detach().numpy().flatten()
    cd_sim_np = cd_sim.cpu().detach().numpy().flatten()
    cm_sim_np = cm_sim.cpu().detach().numpy().flatten()

    
    # Row 1: z1, z2 vs time
    axes[0, 0].plot(time_points, Z_true_np[:, 0], 'b-', label='True z1', linewidth=2)
    axes[0, 0].plot(time_points, Z_pred_np[:, 0], 'r--', label='Predicted z1', linewidth=2)
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('z1')
    axes[0, 0].set_title(f'z1 vs Time (RMSE: {z1_rmse:.4f})')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(time_points, Z_true_np[:, 1], 'b-', label='True z2', linewidth=2)
    axes[0, 1].plot(time_points, Z_pred_np[:, 1], 'r--', label='Predicted z2', linewidth=2)
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('z2')
    axes[0, 1].set_title(f'z2 vs Time (RMSE: {z2_rmse:.4f})')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Phase portrait
    axes[0, 2].plot(Z_true_np[:, 0], Z_true_np[:, 1], 'b-', label='True', linewidth=2)
    axes[0, 2].plot(Z_pred_np[:, 0], Z_pred_np[:, 1], 'r--', label='Predicted', linewidth=2)
    axes[0, 2].scatter(Z_true_np[0, 0], Z_true_np[0, 1], color='green', s=100, marker='o', label='Start')
    axes[0, 2].scatter(Z_true_np[-1, 0], Z_true_np[-1, 1], color='purple', s=100, marker='s', label='End')
    axes[0, 2].scatter(Z_pred_np[0, 0], Z_pred_np[0, 1], color='orange', s=100, marker='*', label='Pred Start')
    axes[0, 2].scatter(Z_pred_np[-1, 0], Z_pred_np[-1, 1], color='brown', s=100, marker='D', label='Pred End')
    axes[0, 2].set_xlabel('z1')
    axes[0, 2].set_ylabel('z2')
    axes[0, 2].set_title('Phase Portrait (z1 vs z2)')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Row 2: CL, CD, CM vs time
    cl_rmse = np.sqrt(np.mean((cl_true_np - cl_pred_np)**2))
    cd_rmse = np.sqrt(np.mean((cd_true_np - cd_pred_np)**2))
    cm_rmse = np.sqrt(np.mean((cm_true_np - cm_pred_np)**2))
    cl_sim_rmse = np.sqrt(np.mean((cl_true_np - cl_sim_np)**2))
    cd_sim_rmse = np.sqrt(np.mean((cd_true_np - cd_sim_np)**2))
    cm_sim_rmse = np.sqrt(np.mean((cm_true_np - cm_sim_np)**2))
    
    axes[1, 0].plot(time_points, cl_true_np, 'b-', label=f'True CL', linewidth=2)
    axes[1, 0].plot(time_points, cl_pred_np, 'r--', label=f'Autoencoder CL (RMSE: {cl_rmse:.4f})', linewidth=2)
    axes[1, 0].plot(time_points, cl_sim_np, 'g:', label=f'SINDY CL (RMSE: {cl_sim_rmse:.4f})', linewidth=2)
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('CL')
    axes[1, 0].set_title('Lift Coefficient vs Time')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(time_points, cd_true_np, 'b-', label=f'True CD', linewidth=2)
    axes[1, 1].plot(time_points, cd_pred_np, 'r--', label=f'Autoencoder CD (RMSE: {cd_rmse:.4f})', linewidth=2)
    axes[1, 1].plot(time_points, cd_sim_np, 'g:', label=f'SINDY CD (RMSE: {cd_sim_rmse:.4f})', linewidth=2)
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('CD')
    axes[1, 1].set_title('Drag Coefficient vs Time')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    axes[1, 2].plot(time_points, cm_true_np, 'b-', label=f'True CM', linewidth=2)
    axes[1, 2].plot(time_points, cm_pred_np, 'r--', label=f'Autoencoder CM (RMSE: {cm_rmse:.4f})', linewidth=2)
    axes[1, 2].plot(time_points, cm_sim_np, 'g:', label=f'SINDY CM (RMSE: {cm_sim_rmse:.4f})', linewidth=2)
    axes[1, 2].set_xlabel('Time (s)')
    axes[1, 2].set_ylabel('CM')
    axes[1, 2].set_title('Moment Coefficient vs Time')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    
    plt.suptitle(f'SINDY Model Comparison: {test_case_name} ({integration_method.upper()})', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save comprehensive plots
    if save_path:
        base_path = os.path.splitext(save_path)[0]
        plt.savefig(f"{base_path}_comprehensive.png", dpi=300, bbox_inches='tight')
    
    plt.show()
    
    print(f"  CL RMSE (Autoencoder): {cl_rmse:.6f}")
    print(f"  CD RMSE (Autoencoder): {cd_rmse:.6f}")
    print(f"  CM RMSE (Autoencoder): {cm_rmse:.6f}")
    print(f"  CL RMSE (SINDY): {cl_sim_rmse:.6f}")
    print(f"  CD RMSE (SINDY): {cd_sim_rmse:.6f}")
    print(f"  CM RMSE (SINDY): {cm_sim_rmse:.6f}")
    
    # Prepare RMSEs for bar chart
    rmses = [z1_rmse, z2_rmse, cl_rmse, cd_rmse, cm_rmse]
    
    # Create error analysis plots
    fig3, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Error vs time
    axes[0, 0].plot(time_points, cl_true_np - cl_sim_np, 'b-', label='CL Error', linewidth=1.5)
    axes[0, 0].plot(time_points, cd_true_np - cd_sim_np, 'r-', label='CD Error', linewidth=1.5)
    axes[0, 0].plot(time_points, cm_true_np - cm_sim_np, 'g-', label='CM Error', linewidth=1.5)
    axes[0, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Error')
    axes[0, 0].set_title('SINDY Force Coefficient Errors vs Time')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Histogram of errors
    axes[0, 1].hist(cl_true_np - cl_sim_np, bins=30, alpha=0.7, label=f'CL (RMSE={cl_sim_rmse:.4f})', color='blue')
    axes[0, 1].hist(cd_true_np - cd_sim_np, bins=30, alpha=0.7, label=f'CD (RMSE={cd_sim_rmse:.4f})', color='red')
    axes[0, 1].hist(cm_true_np - cm_sim_np, bins=30, alpha=0.7, label=f'CM (RMSE={cm_sim_rmse:.4f})', color='green')
    axes[0, 1].axvline(x=0, color='k', linestyle='--', alpha=0.5)
    axes[0, 1].set_xlabel('Error')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('SINDY Error Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Scatter: true vs predicted
    axes[1, 0].scatter(cl_true_np, cl_sim_np, alpha=0.5, label='CL', s=10, color='blue')
    axes[1, 0].scatter(cd_true_np, cd_sim_np, alpha=0.5, label='CD', s=10, color='red')
    axes[1, 0].scatter(cm_true_np, cm_sim_np, alpha=0.5, label='CM', s=10, color='green')
    
    # Add perfect prediction line
    min_val = min(np.min(cl_true_np), np.min(cd_true_np), np.min(cm_true_np))
    max_val = max(np.max(cl_true_np), np.max(cd_true_np), np.max(cm_true_np))
    axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Perfect Prediction')
    
    axes[1, 0].set_xlabel('True Value')
    axes[1, 0].set_ylabel('SINDY Predicted Value')
    axes[1, 0].set_title('True vs SINDY Predicted Force Coefficients')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Bar chart of RMSEs
    coefficients = ['z1', 'z2', 'CL', 'CD', 'CM']
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    
    bars = axes[1, 1].bar(coefficients, rmses, color=colors, alpha=0.7)
    axes[1, 1].set_xlabel('Coefficient')
    axes[1, 1].set_ylabel('RMSE')
    axes[1, 1].set_title('RMSE Comparison')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, rmse in zip(bars, rmses):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{rmse:.4f}', ha='center', va='bottom')
    
    plt.suptitle(f'Error Analysis: {test_case_name} ({integration_method.upper()})', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save error plots
    if save_path:
        base_path = os.path.splitext(save_path)[0]
        plt.savefig(f"{base_path}_errors.png", dpi=300, bbox_inches='tight')
    
    plt.show()
    
    return {
        'test_case': test_case_name,
        'integration_method': integration_method,
        'z1_rmse': z1_rmse,
        'z2_rmse': z2_rmse,
        'cl_rmse': cl_rmse,
        'cd_rmse': cd_rmse,
        'cm_rmse': cm_rmse,
        'cl_sim_rmse': cl_sim_rmse,
        'cd_sim_rmse': cd_sim_rmse,
        'cm_sim_rmse': cm_sim_rmse,
        'Z_true': Z_true_np,
        'Z_pred': Z_pred_np,
        'cl_true': cl_true_np,
        'cd_true': cd_true_np,
        'cm_true': cm_true_np,
        'cl_pred': cl_pred_np,
        'cd_pred': cd_pred_np,
        'cm_pred': cm_pred_np,
        'cl_sim': cl_sim_np,
        'cd_sim': cd_sim_np,
        'cm_sim': cm_sim_np,
        'alpha': alpha_np,
        'time_points': time_points
    }

def compare_integration_methods(test_case_name, models_data, output_dir="sindy_discrete_results", 
                               methods=None, threshold=0.01):
    """
    Compare different integration methods for the same test case.
    """
    if methods is None:
        methods = ['euler', 'rk2', 'rk4']
    
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = []
    
    print(f"\n{'='*60}")
    print(f"COMPARING INTEGRATION METHODS: {test_case_name}")
    print('='*60)
    
    for method in methods:
        print(f"\n{'-'*40}")
        print(f"Method: {method.upper()}")
        print('-'*40)
        
        # Create subdirectory for this method
        method_dir = os.path.join(output_dir, method)
        os.makedirs(method_dir, exist_ok=True)
        
        save_path = os.path.join(method_dir, f"{test_case_name}_{method}.png")
        
        result = plot_3d_latent_space_comparison(
            test_case_name=test_case_name,
            models_data=models_data,
            save_path=save_path,
            integration_method=method,
            threshold=threshold
        )
        
        if result:
            all_results.append(result)
    
    # Create comparison summary plot
    if len(all_results) > 1:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Plot z1 RMSE comparison
        methods_list = [r['integration_method'].upper() for r in all_results]
        z1_rmses = [r['z1_rmse'] for r in all_results]
        z2_rmses = [r['z2_rmse'] for r in all_results]
        cl_sim_rmses = [r['cl_sim_rmse'] for r in all_results]
        
        colors = ['skyblue', 'lightcoral', 'lightgreen']
        
        axes[0].bar(methods_list, z1_rmses, color=colors[:len(methods_list)], alpha=0.7)
        axes[0].set_xlabel('Integration Method')
        axes[0].set_ylabel('RMSE')
        axes[0].set_title('z1 RMSE Comparison')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        for i, rmse in enumerate(z1_rmses):
            axes[0].text(i, rmse, f'{rmse:.4f}', ha='center', va='bottom')
        
        axes[1].bar(methods_list, z2_rmses, color=colors[:len(methods_list)], alpha=0.7)
        axes[1].set_xlabel('Integration Method')
        axes[1].set_ylabel('RMSE')
        axes[1].set_title('z2 RMSE Comparison')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        for i, rmse in enumerate(z2_rmses):
            axes[1].text(i, rmse, f'{rmse:.4f}', ha='center', va='bottom')
        
        axes[2].bar(methods_list, cl_sim_rmses, color=colors[:len(methods_list)], alpha=0.7)
        axes[2].set_xlabel('Integration Method')
        axes[2].set_ylabel('RMSE')
        axes[2].set_title('CL (SINDY) RMSE Comparison')
        axes[2].grid(True, alpha=0.3, axis='y')
        
        for i, rmse in enumerate(cl_sim_rmses):
            axes[2].text(i, rmse, f'{rmse:.4f}', ha='center', va='bottom')
        
        plt.suptitle(f'Integration Method Comparison: {test_case_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        comparison_path = os.path.join(output_dir, f"{test_case_name}_method_comparison.png")
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print summary table
        print(f"\n{'='*60}")
        print("METHOD COMPARISON SUMMARY")
        print('='*60)
        print(f"{'Method':<10} {'z1 RMSE':<12} {'z2 RMSE':<12} {'CL RMSE (SINDY)':<15}")
        print('-'*60)
        for result in all_results:
            print(f"{result['integration_method'].upper():<10} {result['z1_rmse']:<12.6f} {result['z2_rmse']:<12.6f} {result['cl_sim_rmse']:<15.6f}")
    
    return all_results

def plot_multiple_test_cases(test_cases, models_data, output_dir="sindy_discrete_results", 
                            integration_method='rk4', threshold=0.01):
    """
    Create plots for multiple test cases.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = []
    for case_name in test_cases:
        print(f"\n{'='*60}")
        print(f"Processing: {case_name}")
        print('='*60)
        
        # Create subdirectory for this test case
        case_dir = os.path.join(output_dir, case_name)
        os.makedirs(case_dir, exist_ok=True)
        
        save_path = os.path.join(case_dir, f"{case_name}_{integration_method}.png")
        
        result = plot_3d_latent_space_comparison(
            test_case_name=case_name,
            models_data=models_data,
            save_path=save_path,
            integration_method=integration_method,
            threshold=threshold
        )
        
        if result:
            all_results.append(result)
    
    # Print summary
    if all_results:
        print(f"\n{'='*60}")
        print("SUMMARY FOR ALL TEST CASES")
        print('='*60)
        
        print(f"{'Test Case':<30} {'z1 RMSE':<12} {'z2 RMSE':<12} {'CL RMSE (SINDY)':<15}")
        print('-'*60)
        for result in all_results:
            print(f"{result['test_case']:<30} {result['z1_rmse']:<12.6f} {result['z2_rmse']:<12.6f} {result['cl_sim_rmse']:<15.6f}")
        
        # Calculate averages
        avg_z1_rmse = np.mean([r['z1_rmse'] for r in all_results])
        avg_z2_rmse = np.mean([r['z2_rmse'] for r in all_results])
        avg_cl_sim_rmse = np.mean([r['cl_sim_rmse'] for r in all_results])
        avg_cd_sim_rmse = np.mean([r['cd_sim_rmse'] for r in all_results])
        avg_cm_sim_rmse = np.mean([r['cm_sim_rmse'] for r in all_results])
        
        print('-'*60)
        print(f"{'AVERAGE':<30} {avg_z1_rmse:<12.6f} {avg_z2_rmse:<12.6f} {avg_cl_sim_rmse:<15.6f}")
    
    return all_results

def main():
    """
    Main function to run SINDY dynamics simulation with discrete integration.
    """
    # Configuration
    CHECKPOINT_PATH = 'checkpoints/best_val_model_functorch_pod.pth'
    DATA_FILE_PATH = [
        r'X:\MechEng\ResearchProjects\Aero\VFMS Processing\2025_12_CURRAN\Final process data\phaseAveraged_rampTests.h5'
    ]
    
    OUTPUT_DIR = "sindy_discrete_simulation_results"
    
    # Define test cases
    TEST_CASES = [
        'step_aoa0.0_amp5.0_ramp25.00'
        # Add more test cases as needed
    ]
    
    # Integration methods to use
    INTEGRATION_METHODS = ['euler', 'rk2', 'rk4']
    
    print("="*60)
    print("SINDY DYNAMICS SIMULATION WITH DISCRETE INTEGRATION")
    print("="*60)
    
    print("\nLoading models and data...")
    models_data = load_models_and_data(
        CHECKPOINT_PATH, 
        DATA_FILE_PATH, 
        sindy_checkpoint_path=CHECKPOINT_PATH
    )
    
    if models_data.get('Xi') is None:
        print("ERROR: Could not load SINDy coefficients.")
        print("Available keys in checkpoint:")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu')
        print(list(checkpoint.keys()))
        return
    
    print(f"\nSINDy coefficients loaded successfully.")
    print(f"Shape: {models_data['Xi'].shape}")
    
    # Option 1: Compare integration methods for one test case
    print("\n" + "="*60)
    print("OPTION 1: Compare integration methods")
    print("="*60)
    
    if TEST_CASES:
        compare_integration_methods(
            test_case_name=TEST_CASES[0],
            models_data=models_data,
            output_dir=OUTPUT_DIR,
            methods=INTEGRATION_METHODS,
            threshold=0.01
        )
    
    # Option 2: Run all test cases with best method
    print("\n" + "="*60)
    print("OPTION 2: Run all test cases with RK4")
    print("="*60)
    
    all_results = plot_multiple_test_cases(
        test_cases=TEST_CASES,
        models_data=models_data,
        output_dir=os.path.join(OUTPUT_DIR, "rk4_only"),
        integration_method='rk4',
        threshold=0.01
    )
    
    # Save results to file
    if all_results:
        import json
        results_file = os.path.join(OUTPUT_DIR, "simulation_results.json")
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = []
        for result in all_results:
            serializable = {}
            for key, value in result.items():
                if isinstance(value, np.ndarray):
                    serializable[key] = value.tolist()
                elif isinstance(value, np.float64) or isinstance(value, np.float32):
                    serializable[key] = float(value)
                else:
                    serializable[key] = value
            serializable_results.append(serializable)
        
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")
    
    print(f"\nAll plots saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("="*60)
    print("Discrete integration simulation complete!")

if __name__ == "__main__":
    # Set matplotlib style and parameters
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'legend.fontsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'figure.titlesize': 14,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'lines.linewidth': 2,
        'lines.markersize': 4,
        'grid.alpha': 0.3,
        'axes.grid': True,
        'axes.axisbelow': True,
    })
    
    # Run main function
    main()