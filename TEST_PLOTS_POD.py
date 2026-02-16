import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from Autoencoder import Cond_Autoencoder
from functions import load_data_with_pod_option, prepare_train_test_data
from sindy_functions_masking import build_hybrid_library

def simulate_discrete_dynamics(Xi, mask, Z_initial, alpha_data, alpha_dot_data, time_points):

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
    
    # Apply mask to coefficients (element-wise multiplication)
    Xi_masked = Xi * mask
    
    # Time step sizes (can be non-uniform)
    dt = np.diff(time_points)
    
    # Helper function to compute derivative
    def compute_derivative(z_state, alpha_val, alpha_dot_val):
        z_tensor = torch.from_numpy(z_state).float().reshape(1, -1)
        alpha_tensor = torch.tensor([[alpha_val]], dtype=torch.float32)
        alpha_dot_tensor = torch.tensor([[alpha_dot_val]], dtype=torch.float32)
        
        result = build_hybrid_library(z_tensor, alpha_tensor, alpha_dot_tensor)
        theta = result[0]  # Fallback to first return value
        theta = theta.detach().numpy()
        
        return (theta @ Xi_masked).flatten()
    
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

    return Z_pred

def simulate_one_step_ahead(Xi, mask, Z_sequence, alpha_sequence, alpha_dot_sequence, time_points):
    """
    Modified to use mask * Xi for one-step-ahead simulation
    """
    n_steps = len(time_points)
    n_latent = Z_sequence.shape[1]
    
    # Initialize output array
    Z_one_step = np.zeros((n_steps, n_latent))
    Z_one_step[0] = Z_sequence[0]  # First point is the same
    
    # Apply mask to coefficients
    Xi_masked = Xi * mask
    
    # Time step sizes
    dt = np.diff(time_points)
    
    # Helper function to compute derivative
    def compute_derivative(z_state, alpha_val, alpha_dot_val):
        z_tensor = torch.from_numpy(z_state).float().reshape(1, -1)
        alpha_tensor = torch.tensor([[alpha_val]], dtype=torch.float32)
        alpha_dot_tensor = torch.tensor([[alpha_dot_val]], dtype=torch.float32)
        
        result = build_hybrid_library(z_tensor, alpha_tensor, alpha_dot_tensor)
        
        # Get theta from the result
        if len(result) >= 3:
            theta = result[2]
        else:
            theta = result[0]
        
        if isinstance(theta, torch.Tensor):
            theta = theta.detach().numpy()
        
        theta = np.atleast_2d(theta)
        
        if theta.shape[1] != Xi_masked.shape[0]:
            if theta.shape[1] > Xi_masked.shape[0]:
                theta = theta[:, :Xi_masked.shape[0]]
            else:
                pad_width = ((0, 0), (0, Xi_masked.shape[0] - theta.shape[1]))
                theta = np.pad(theta, pad_width, mode='constant')
        
        return (theta @ Xi_masked).flatten()
    
    # For each time step (except the last), compute one step ahead
    for i in range(n_steps - 1):
        current_dt = dt[i]
        
        # Use true z at time i to compute derivative
        derivative = compute_derivative(Z_sequence[i], alpha_sequence[i], alpha_dot_sequence[i])
        
        # Simple Euler integration for one step
        Z_one_step[i+1] = Z_sequence[i] + derivative * current_dt
    
    return Z_one_step

def load_models_and_data(checkpoint_path, data_file_path, device=None):
    """
    Load trained models and data for analysis.
    Modified to load both Xi and mask from checkpoint.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    encoding_dim = checkpoint['encoding_dim']
    
    autoencoder = Cond_Autoencoder(input_dim=10, encoding_dim=encoding_dim)
    autoencoder.load_state_dict(checkpoint['model_state_dict'])
    autoencoder.to(device)
    autoencoder.eval()
    
    pod_dataloaders, pod_tensors, pod_targets, pod_scaler, pod_modes, pod_case_info = load_data_with_pod_option(
        data_file_path,  # Pass string directly, not list
        use_pod=True,
        n_modes=10,
        use_only_linear=False
    )
    
    # Rename for compatibility with existing code
    dataloaders = pod_dataloaders
    tensors = pod_tensors
    targets = pod_targets
    global_scaler = pod_scaler
    case_info = pod_case_info
    input_dim = 10
    print(f"Using POD data with {10} modes, input dimension: {input_dim}")
    
    # only using one case
    train_cases = ['step_aoa0.0_amp10.0_ramp10.00']
    val_cases = ['step_aoa0.0_amp10.0_ramp10.00']
    test_cases = ['step_aoa0.0_amp10.0_ramp10.00']

    train_loaders, val_loaders, test_loaders = prepare_train_test_data(
        (dataloaders, tensors, targets),
        train_cases=train_cases,
        val_cases=val_cases,
        test_cases=test_cases,
        batch_size=32
    )
    
    # Load SINDy coefficients AND mask
    Xi = None
    mask = None
    
    if 'sindy_nonlinear' in checkpoint:
        sindy_state = checkpoint['sindy_nonlinear']
        # Load Xi coefficients
        Xi = sindy_state.get('Xi', None)
        if Xi is not None and isinstance(Xi, torch.Tensor):
            Xi = Xi.detach().numpy()
        
        # Load mask
        mask = checkpoint.get('sindy_mask', None)
        if mask is not None and isinstance(mask, torch.Tensor):
            mask = mask.detach().numpy()
    
    # If Xi is not in sindy_nonlinear, check other possible locations
    if Xi is None:
        Xi = checkpoint.get('Xi', checkpoint.get('sindy_coeffs', None))
        if Xi is not None and isinstance(Xi, torch.Tensor):
            Xi = Xi.detach().numpy()
    
    if Xi is not None and mask is not None:
        print(f"Loaded SINDy coefficients with shape: {Xi.shape}")
        print(f"Loaded SINDy mask with shape: {mask.shape}")
        print(f"Mask sparsity: {np.sum(mask != 0)}/{mask.size} non-zero elements")
        
        # Apply mask to Xi for immediate use
        Xi_masked = Xi * mask
        print(f"Non-zero coefficients after masking: {np.sum(np.abs(Xi_masked) > 1e-10)}/{Xi_masked.size}")
    elif Xi is not None:
        print(f"Loaded SINDy coefficients with shape: {Xi.shape}")
        print("Warning: No mask found in checkpoint, using raw coefficients")
    else:
        print("Warning: No SINDy coefficients found")
    
    return {
        'autoencoder': autoencoder,
        'encoding_dim': encoding_dim,
        'tensors': tensors,
        'targets': targets,
        'test_loaders': test_loaders,
        'device': device,
        'global_scaler': global_scaler,
        'Xi': Xi,
        'mask': mask,
        'Xi_masked': Xi * mask if (Xi is not None and mask is not None) else Xi
    }

def plot_direct_calculations(test_case_name, models_data, save_path=None):
    """
    Plot direct calculations of z1, z2, cl, cd, and cm taken at discrete time steps.
    Modified to use masked coefficients.
    """
    autoencoder = models_data['autoencoder']
    tensors = models_data['tensors']
    targets = models_data['targets']
    device = models_data['device']
    Xi = models_data.get('Xi')
    mask = models_data.get('mask')
    
    if test_case_name not in tensors:
        print(f"Test case '{test_case_name}' not found in data.")
        print(f"Available test cases: {list(tensors.keys())}")
        return
    
    cp_data = tensors[test_case_name].float().to(device)
    y_data = targets[test_case_name].float().to(device)
    
    print(f"Processing direct calculations for: {test_case_name}")
    print(f"  Time steps: {cp_data.shape[0]}")
    
    with torch.no_grad():
        # Convert alpha from degrees to radians
        alpha_true = y_data[:, 3].unsqueeze(-1) * (np.pi / 180.0)
        alpha_true = alpha_true.to(device)

        cl_true = y_data[:, 0].unsqueeze(-1).to(device)
        cd_true = y_data[:, 1].unsqueeze(-1).to(device)
        cm_true = y_data[:, 2].unsqueeze(-1).to(device)

        # Get true latent states and predictions from autoencoder
        reconstructed, cl_pred, cd_pred, cm_pred, Z_true = autoencoder(cp_data, alpha_true)
        Z_true_np = Z_true.cpu().detach().numpy()
        
        # Get alpha_dot in radians/sec
        alpha_dot = y_data[:, 4].unsqueeze(-1) * (np.pi / 180.0)
        
        # Prepare time array
        n_time = cp_data.shape[0]
        time_points = np.linspace(0, n_time * 0.001, n_time)
        
        # Convert to numpy for one-step simulation
        alpha_trajectory = alpha_true.cpu().detach().numpy().flatten()
        alpha_dot_trajectory = alpha_dot.cpu().detach().numpy().flatten()
        
        # Get one-step-ahead predictions if SINDy coefficients are available
        Z_one_step_np = None
        if Xi is not None and mask is not None:
            print("  Computing one-step-ahead SINDY predictions...")
            try:
                Z_one_step_np = simulate_one_step_ahead(
                    Xi=Xi,
                    mask=mask,
                    Z_sequence=Z_true_np,
                    alpha_sequence=alpha_trajectory,
                    alpha_dot_sequence=alpha_dot_trajectory,
                    time_points=time_points
                )
            except Exception as e:
                print(f"  ERROR in one-step simulation: {e}")
                import traceback
                traceback.print_exc()

    # Get alpha in degrees for plotting
    alpha_np = y_data[:, 3].cpu().detach().numpy()
    
    # Convert to numpy arrays
    cl_true_np = cl_true.cpu().detach().numpy().flatten()
    cd_true_np = cd_true.cpu().detach().numpy().flatten()
    cm_true_np = cm_true.cpu().detach().numpy().flatten()
    cl_pred_np = cl_pred.cpu().detach().numpy().flatten()
    cd_pred_np = cd_pred.cpu().detach().numpy().flatten()
    cm_pred_np = cm_pred.cpu().detach().numpy().flatten()
    
    # Calculate RMSE for autoencoder predictions
    cl_rmse = np.sqrt(np.mean((cl_true_np - cl_pred_np)**2))
    cd_rmse = np.sqrt(np.mean((cd_true_np - cd_pred_np)**2))
    cm_rmse = np.sqrt(np.mean((cm_true_np - cm_pred_np)**2))
    
    # Calculate RMSE for one-step-ahead z predictions if available
    z1_one_step_rmse = None
    z2_one_step_rmse = None
    if Z_one_step_np is not None:
        z1_one_step_rmse = np.sqrt(np.mean((Z_true_np[1:, 0] - Z_one_step_np[1:, 0])**2))
        z2_one_step_rmse = np.sqrt(np.mean((Z_true_np[1:, 1] - Z_one_step_np[1:, 1])**2))
        print(f"  z1 one-step RMSE: {z1_one_step_rmse:.6f}")
        print(f"  z2 one-step RMSE: {z2_one_step_rmse:.6f}")
    
    print(f"  CL RMSE (Autoencoder): {cl_rmse:.6f}")
    print(f"  CD RMSE (Autoencoder): {cd_rmse:.6f}")
    print(f"  CM RMSE (Autoencoder): {cm_rmse:.6f}")
    
    # Create figure for direct calculations
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Row 1: z1, z2 vs time, and phase portrait
    # z1 vs time
    axes[0, 0].plot(time_points, Z_true_np[:, 0], 'b-', label='True z1', linewidth=2)
    if Z_one_step_np is not None:
        z1_label = f'One-step z1'
        if z1_one_step_rmse is not None:
            z1_label += f' (RMSE: {z1_one_step_rmse:.4f})'
        axes[0, 0].plot(time_points, Z_one_step_np[:, 0], 'g--', label=z1_label, linewidth=1)
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('z1')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # z2 vs time
    axes[0, 1].plot(time_points, Z_true_np[:, 1], 'b-', label='True z2', linewidth=2)
    if Z_one_step_np is not None:
        z2_label = f'One-step z2'
        if z2_one_step_rmse is not None:
            z2_label += f' (RMSE: {z2_one_step_rmse:.4f})'
        axes[0, 1].plot(time_points, Z_one_step_np[:, 1], 'g--', label=z2_label, linewidth=1)
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('z2')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Phase portrait
    axes[0, 2].plot(Z_true_np[:, 0], Z_true_np[:, 1], 'b-', label='True', linewidth=2)
    if Z_one_step_np is not None:
        axes[0, 2].plot(Z_one_step_np[:, 0], Z_one_step_np[:, 1], 'g--', label='One-step', linewidth=2)
    axes[0, 2].scatter(Z_true_np[0, 0], Z_true_np[0, 1], color='green', s=100, marker='o', label='Start')
    axes[0, 2].scatter(Z_true_np[-1, 0], Z_true_np[-1, 1], color='purple', s=100, marker='s', label='End')
    if Z_one_step_np is not None:
        axes[0, 2].scatter(Z_one_step_np[0, 0], Z_one_step_np[0, 1], color='orange', s=100, marker='*', label='One-step Start')
        axes[0, 2].scatter(Z_one_step_np[-1, 0], Z_one_step_np[-1, 1], color='brown', s=100, marker='D', label='One-step End')
    axes[0, 2].set_xlabel('z1')
    axes[0, 2].set_ylabel('z2')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Row 2: CL, CD, CM vs time (True vs Autoencoder predictions)
    axes[1, 0].plot(time_points, cl_true_np, 'b-', label=f'True CL', linewidth=2)
    axes[1, 0].plot(time_points, cl_pred_np, 'r--', label=f'Autoencoder CL (RMSE: {cl_rmse:.4f})', linewidth=2)
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('CL')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(time_points, cd_true_np, 'b-', label=f'True CD', linewidth=2)
    axes[1, 1].plot(time_points, cd_pred_np, 'r--', label=f'Autoencoder CD (RMSE: {cd_rmse:.4f})', linewidth=2)
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('CD')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    axes[1, 2].plot(time_points, cm_true_np, 'b-', label=f'True CM', linewidth=2)
    axes[1, 2].plot(time_points, cm_pred_np, 'r--', label=f'Autoencoder CM (RMSE: {cm_rmse:.4f})', linewidth=2)
    axes[1, 2].set_xlabel('Time (s)')
    axes[1, 2].set_ylabel('CM')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle(f'Autoencoder Direct Predictions (with One-step-ahead SINDY): {test_case_name}', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    if save_path:
        base_path = os.path.splitext(save_path)[0]
        plt.savefig(f"{base_path}_direct.png", dpi=300, bbox_inches='tight')
    
    plt.show()
    
    return {
        'test_case': test_case_name,
        'cl_rmse': cl_rmse,
        'cd_rmse': cd_rmse,
        'cm_rmse': cm_rmse,
        'z1_one_step_rmse': z1_one_step_rmse,
        'z2_one_step_rmse': z2_one_step_rmse,
        'Z_true': Z_true_np,
        'Z_one_step': Z_one_step_np,
        'cl_true': cl_true_np,
        'cd_true': cd_true_np,
        'cm_true': cm_true_np,
        'cl_pred': cl_pred_np,
        'cd_pred': cd_pred_np,
        'cm_pred': cm_pred_np,
        'alpha': alpha_np,
        'time_points': time_points
    }

def plot_sindy_simulated(test_case_name, models_data, save_path=None):
    """
    Plot results using RK4 simulated z from the SINDY equation.
    Modified to use masked coefficients.
    """
    autoencoder = models_data['autoencoder']
    tensors = models_data['tensors']
    targets = models_data['targets']
    device = models_data['device']
    Xi = models_data.get('Xi')
    mask = models_data.get('mask')
    
    if test_case_name not in tensors:
        print(f"Test case '{test_case_name}' not found in data.")
        print(f"Available test cases: {list(tensors.keys())}")
        return
    
    if Xi is None or mask is None:
        print("Warning: No SINDy coefficients or mask found. Cannot simulate dynamics.")
        return
    
    cp_data = tensors[test_case_name].float().to(device)
    y_data = targets[test_case_name].float().to(device)
    
    print(f"Processing SINDY simulation for: {test_case_name}")
    print(f"  Time steps: {cp_data.shape[0]}")
    print(f"  SINDy coefficients shape: {Xi.shape}")
    print(f"  Mask shape: {mask.shape}")
    
    with torch.no_grad():
        # Convert alpha from degrees to radians
        alpha_true = y_data[:, 3].unsqueeze(-1) * (np.pi / 180.0)
        alpha_true = alpha_true.to(device)

        cl_true = y_data[:, 0].unsqueeze(-1).to(device)
        cd_true = y_data[:, 1].unsqueeze(-1).to(device)
        cm_true = y_data[:, 2].unsqueeze(-1).to(device)

        # Get true latent states from autoencoder (for initial condition)
        reconstructed, cl_pred, cd_pred, cm_pred, Z_true = autoencoder(cp_data, alpha_true)
        Z_true_np = Z_true.cpu().detach().numpy()
        
        # Get alpha_dot in radians/sec
        alpha_dot = y_data[:, 4].unsqueeze(-1) * (np.pi / 180.0)
        
        # Prepare time array
        n_time = cp_data.shape[0]
        time_points = np.linspace(0, n_time * 0.001, n_time)
        
        # Convert to numpy for simulation
        alpha_trajectory = alpha_true.cpu().detach().numpy().flatten()
        alpha_dot_trajectory = alpha_dot.cpu().detach().numpy().flatten()
        
        # Simulate dynamics using discrete integration (full trajectory)
        print("  Simulating SINDY dynamics with discrete integration...")
        try:
            Z_sim_np = simulate_discrete_dynamics(
                Xi=Xi,
                mask=mask,
                Z_initial=Z_true_np[0],
                alpha_data=alpha_trajectory,
                alpha_dot_data=alpha_dot_trajectory,
                time_points=time_points
            )
            
            # Should match exactly, but handle edge cases
            if Z_sim_np.shape[0] != n_time:
                print(f"  WARNING: Simulation returned {Z_sim_np.shape[0]} time points, expected {n_time}")
                if Z_sim_np.shape[0] < n_time:
                    # Pad with last value
                    pad_rows = n_time - Z_sim_np.shape[0]
                    Z_sim_np = np.pad(Z_sim_np, ((0, pad_rows), (0, 0)), mode='edge')
                else:
                    # Truncate
                    Z_sim_np = Z_sim_np[:n_time]
            
        except Exception as e:
            print(f"  ERROR in SINDY simulation: {e}")
            import traceback
            traceback.print_exc()
            Z_sim_np = np.zeros_like(Z_true_np)
        
        
        # Convert back to torch for decoding
        Z_sim = torch.from_numpy(Z_sim_np).float().to(device)
        
        # Decode to get force coefficients from simulated z
        cl_sim = autoencoder.head_cl(torch.cat([Z_sim, alpha_true], dim=-1))
        cd_sim = autoencoder.head_cd(torch.cat([Z_sim, alpha_true], dim=-1))
        cm_sim = autoencoder.head_cm(torch.cat([Z_sim, alpha_true], dim=-1))

    # Get alpha in degrees for plotting
    alpha_np = y_data[:, 3].cpu().detach().numpy()
    
    # Calculate RMSE for z1 and z2 (full simulation)
    z1_rmse = np.sqrt(np.mean((Z_true_np[:, 0] - Z_sim_np[:, 0])**2))
    z2_rmse = np.sqrt(np.mean((Z_true_np[:, 1] - Z_sim_np[:, 1])**2))
    
    
    print(f"  z1 full simulation RMSE: {z1_rmse:.6f}")
    print(f"  z2 full simulation RMSE: {z2_rmse:.6f}")
    
    # Convert to numpy arrays
    cl_true_np = cl_true.cpu().detach().numpy().flatten()
    cd_true_np = cd_true.cpu().detach().numpy().flatten()
    cm_true_np = cm_true.cpu().detach().numpy().flatten()
    cl_sim_np = cl_sim.cpu().detach().numpy().flatten()
    cd_sim_np = cd_sim.cpu().detach().numpy().flatten()
    cm_sim_np = cm_sim.cpu().detach().numpy().flatten()
    
    # Calculate RMSE for force coefficients
    cl_sim_rmse = np.sqrt(np.mean((cl_true_np - cl_sim_np)**2))
    cd_sim_rmse = np.sqrt(np.mean((cd_true_np - cd_sim_np)**2))
    cm_sim_rmse = np.sqrt(np.mean((cm_true_np - cm_sim_np)**2))
    
    print(f"  CL RMSE (SINDY): {cl_sim_rmse:.6f}")
    print(f"  CD RMSE (SINDY): {cd_sim_rmse:.6f}")
    print(f"  CM RMSE (SINDY): {cm_sim_rmse:.6f}")
    
    # Create figure for SINDY simulation
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Row 1: z1, z2 vs time (True vs SINDY), and phase portrait
    # z1 vs time
    axes[0, 0].plot(time_points, Z_true_np[:, 0], 'b-', label='True z1', linewidth=2)
    axes[0, 0].plot(time_points, Z_sim_np[:, 0], 'r--', label=f'Full SINDY z1 (RMSE: {z1_rmse:.4f})', linewidth=2)
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('z1')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # z2 vs time
    axes[0, 1].plot(time_points, Z_true_np[:, 1], 'b-', label='True z2', linewidth=2)
    axes[0, 1].plot(time_points, Z_sim_np[:, 1], 'r--', label=f'Full SINDY z2 (RMSE: {z2_rmse:.4f})', linewidth=2)
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('z2')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Phase portrait (True vs SINDY)
    axes[0, 2].plot(Z_true_np[:, 0], Z_true_np[:, 1], 'b-', label='True', linewidth=2)
    axes[0, 2].plot(Z_sim_np[:, 0], Z_sim_np[:, 1], 'r--', label='Full SINDY', linewidth=2)
    axes[0, 2].scatter(Z_true_np[0, 0], Z_true_np[0, 1], color='green', s=100, marker='o', label='Start')
    axes[0, 2].scatter(Z_true_np[-1, 0], Z_true_np[-1, 1], color='purple', s=100, marker='s', label='End')
    axes[0, 2].scatter(Z_sim_np[0, 0], Z_sim_np[0, 1], color='orange', s=100, marker='*', label='SINDY Start')
    axes[0, 2].scatter(Z_sim_np[-1, 0], Z_sim_np[-1, 1], color='brown', s=100, marker='D', label='SINDY End')
    axes[0, 2].set_xlabel('z1')
    axes[0, 2].set_ylabel('z2')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Row 2: CL, CD, CM vs time (True vs SINDY)
    axes[1, 0].plot(time_points, cl_true_np, 'b-', label=f'True CL', linewidth=2)
    axes[1, 0].plot(time_points, cl_sim_np, 'g:', label=f'SINDY CL (RMSE: {cl_sim_rmse:.4f})', linewidth=2)
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('CL')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(time_points, cd_true_np, 'b-', label=f'True CD', linewidth=2)
    axes[1, 1].plot(time_points, cd_sim_np, 'g:', label=f'SINDY CD (RMSE: {cd_sim_rmse:.4f})', linewidth=2)
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('CD')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    axes[1, 2].plot(time_points, cm_true_np, 'b-', label=f'True CM', linewidth=2)
    axes[1, 2].plot(time_points, cm_sim_np, 'g:', label=f'SINDY CM (RMSE: {cm_sim_rmse:.4f})', linewidth=2)
    axes[1, 2].set_xlabel('Time (s)')
    axes[1, 2].set_ylabel('CM')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    # Save plot
    if save_path:
        base_path = os.path.splitext(save_path)[0]
        plt.savefig(f"{base_path}_sindy.png", dpi=300, bbox_inches='tight')
    
    plt.show()
    
    return {
        'test_case': test_case_name,
        'z1_rmse': z1_rmse,
        'z2_rmse': z2_rmse,
        'cl_sim_rmse': cl_sim_rmse,
        'cd_sim_rmse': cd_sim_rmse,
        'cm_sim_rmse': cm_sim_rmse,
        'Z_true': Z_true_np,
        'Z_sim': Z_sim_np,
        'cl_true': cl_true_np,
        'cd_true': cd_true_np,
        'cm_true': cm_true_np,
        'cl_sim': cl_sim_np,
        'cd_sim': cd_sim_np,
        'cm_sim': cm_sim_np,
        'alpha': alpha_np,
        'time_points': time_points
    }

def main():
    """
    Main function to run both direct calculations and SINDY simulation.
    """
    # Configuration
    CHECKPOINT_PATH = 'checkpoints/final_model_functorch_pod.pth'
    DATA_FILE_PATH = [
        r'X:\MechEng\ResearchProjects\Aero\VFMS Processing\2025_12_CURRAN\Final process data\phaseAveraged_rampTests.h5'
    ]
    OUTPUT_DIR = "sindy_discrete_simulation_results"
    
    # Define test cases
    # TEST_CASES = [
    #     'step_aoa0.0_amp5.0_ramp25.00'
    # ]

    TEST_CASES =  ['step_aoa0.0_amp5.0_ramp25.00','step_aoa5.0_amp15.0_ramp10.00', 'step_aoa15.0_amp5.0_ramp5.00', 'step_aoa10.0_amp10.0_ramp75.00' ]

    
    print("="*60)
    print("SINDY DYNAMICS SIMULATION WITH MASKING")
    print("="*60)
    
    print("\nLoading models and data...")
    models_data = load_models_and_data(
        CHECKPOINT_PATH, 
        DATA_FILE_PATH  # Pass string directly
    )
    
    if models_data.get('Xi') is None or models_data.get('mask') is None:
        print("ERROR: Could not load SINDy coefficients or mask.")
        print(f"Xi loaded: {models_data.get('Xi') is not None}")
        print(f"Mask loaded: {models_data.get('mask') is not None}")
        return
    
    print(f"\nSINDy coefficients and mask loaded successfully.")
    print(f"Xi shape: {models_data['Xi'].shape}")
    print(f"Mask shape: {models_data['mask'].shape}")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Process each test case
    all_results = []
    for case_name in TEST_CASES:
        print(f"\n{'='*60}")
        print(f"Processing: {case_name}")
        print('='*60)
        
        # 1. Plot direct calculations
        print("\n1. Direct calculations from autoencoder:")
        direct_result = plot_direct_calculations(
            test_case_name=case_name,
            models_data=models_data,
            save_path=os.path.join(OUTPUT_DIR, f"{case_name}_direct.png")
        )
        
        # 2. Plot SINDY simulation
        print("\n2. SINDY simulation with RK4 and masking:")
        sindy_result = plot_sindy_simulated(
            test_case_name=case_name,
            models_data=models_data,
            save_path=os.path.join(OUTPUT_DIR, f"{case_name}_sindy.png")
        )
        
        if sindy_result:
            all_results.append(sindy_result)
    
    # Print summary
    if all_results:
        print(f"\n{'='*60}")
        print("SUMMARY")
        print('='*60)
        print(f"{'Test Case':<30} {'z1 Full RMSE':<12} {'z2 Full RMSE':<12} {'z1 One-step RMSE':<15} {'z2 One-step RMSE':<15}")
        print('-'*80)
        for result in all_results:
            z1_full = result['z1_rmse']
            z2_full = result['z2_rmse']
            z1_one_step = result.get('z1_one_step_rmse', 'N/A')
            z2_one_step = result.get('z2_one_step_rmse', 'N/A')
            
            if isinstance(z1_one_step, float):
                z1_one_step = f"{z1_one_step:.6f}"
            if isinstance(z2_one_step, float):
                z2_one_step = f"{z2_one_step:.6f}"
                
            print(f"{result['test_case']:<30} {z1_full:<12.6f} {z2_full:<12.6f} {z1_one_step:<15} {z2_one_step:<15}")
    
    print(f"\nAll plots saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("="*60)
    print("Simulation complete!")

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