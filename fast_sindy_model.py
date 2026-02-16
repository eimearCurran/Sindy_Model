import os
import argparse
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from functions import load_hdf5_data, prepare_train_test_data, RK4Layer,  weak_formulation_xdot, stability_regularization, compute_case_specific_statistics, load_data_with_pod_option, create_decoder_with_alpha_func
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.nn.functional as F
from Autoencoder import Cond_Autoencoder
from torch.optim.lr_scheduler import  ReduceLROnPlateau
from sindy_functions_masking import SINDyNonlinear
from torch.func import jacrev, vmap  # Updated import
import time




def main(data_type='pod', input_dim=10, jacobian_method='functorch', n_modes=10):

    # ------------ Setting regularisation coefficients ---------------------
    REG_COEFFS = {
        'recon': 1,
        'cl_output': 0.5,
        'cd_output': 0,        
        'cm_output': 0,        
        'cp_dot': 0.05,  
        'sindy':1,
        'sparsity': 0.0005, 
        'rk4_consistency': 1.0, 
        'stability': 100
    }
    

    # ------------- setting seed for reproducability ------------------------
    torch.manual_seed(42)
    np.random.seed(42)
    
    # ------------------- DEVICE SETUP WITH GPU SELECTION ----------------------------------
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_id = 5
        if gpu_id < gpu_count:
            device = torch.device("cuda:{}".format(gpu_id))
        else:
            print("GPU {} not available, using GPU 0".format(gpu_id))
            device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    
    device_name = "GPU" if torch.cuda.is_available() else "CPU"
    print(f"Using device: {device} ({device_name})")
    print(f"Jacobian method: {jacobian_method}")


    # --------------------- Setting up training --------------------------
    encoding_dim = 2  # number of encoding dimensions
    best_weak_params = {'K': 277, 'mt': 133, 'eta': 42} # weak derivative hyper-parameters - tuned to batch size of 2500 through random search 

    file_paths = [                                          
        r'X:\MechEng\ResearchProjects\Aero\VFMS Processing\2025_12_CURRAN\Final process data\phaseAveraged_rampTests.h5'
    ]

    # Load data based on data_type argument
    print(f"Loading data with type: {data_type}")
    
    if data_type == 'cp':
        # Load raw Cp data
        dataloaders, tensors, targets, global_scaler, case_info = load_hdf5_data(
            file_paths, 
            use_only_linear=False
        )
        input_dim = 36
        print(f"Using raw Cp data with input dimension: {input_dim}")
        
    elif data_type == 'pod':
        # Load POD data
        pod_dataloaders, pod_tensors, pod_targets, pod_scaler, pod_modes, pod_case_info = load_data_with_pod_option(
            file_paths,
            use_pod=True,
            n_modes=n_modes,
            use_only_linear=False
        )
        # Rename for compatibility with existing code
        dataloaders = pod_dataloaders
        tensors = pod_tensors
        targets = pod_targets
        global_scaler = pod_scaler  # This is actually pod_scaler, but we'll keep the name
        case_info = pod_case_info
        input_dim = n_modes
        print(f"Using POD data with {n_modes} modes, input dimension: {input_dim}")
        
        # Store POD modes for potential reconstruction
        pod_modes_tensor = torch.FloatTensor(pod_modes).to(device)
    
    # test_cases =  ['step_aoa0.0_amp10.0_ramp10.00']
    test_cases =  ['step_aoa0.0_amp5.0_ramp25.00','step_aoa5.0_amp15.0_ramp10.00', 'step_aoa15.0_amp5.0_ramp5.00', 'step_aoa10.0_amp10.0_ramp75.00' ]


    train_loaders, val_loaders, test_loaders = prepare_train_test_data(
        (dataloaders, tensors, targets),
        test_cases=test_cases,
        batch_size=2500
    )

    # --------------------- Set up dynamics model ------------------------
    # Z_dot = linear component + non-linear component 
    dm_params = []

    # SINDy nonlinear component - find equation for non-linear contributions to the dynamics 
    sindy_nonlinear = SINDyNonlinear(
        threshold=0.01,
        device=device
    ).to(device)

    sindy_consistency_rk4 = RK4Layer(sindy_nonlinear, dt=0.001).to(device)

    # Initialize SINDy with a dummy forward pass to determine n_terms
    with torch.no_grad():
        # Create dummy tensors to determine library size
        dummy_Z = torch.randn(10, encoding_dim, device=device)
        dummy_u = torch.randn(10, 2, device=device)
        dummy_library = sindy_nonlinear.build_library(dummy_Z, dummy_u)

    dm_params.extend(list(sindy_nonlinear.parameters()))

    # -------------- model initalisation ---------------------
    # Compute normalization statistics
    case_stats = compute_case_specific_statistics(dataloaders) # calculate case details for case by case normalisation

    # initialise model 
    model = Cond_Autoencoder(input_dim=input_dim, encoding_dim=encoding_dim).to(device)


    # set learning rates for ae - autoencoder and dm - dynamics model 
    ae_optimiser = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)  # Reduced from 1e-3
    ae_scheduler = ReduceLROnPlateau(ae_optimiser, mode='min', factor=0.5, patience=10, min_lr=1e-6)

    dm_optimiser = optim.Adam(dm_params, lr=1e-3, weight_decay=1e-5)  # Reduced from 1e-3
    dm_scheduler = ReduceLROnPlateau(dm_optimiser, mode='min', factor=0.5, patience=10, min_lr=1e-6)


    # -------------- model checkpoint set-up ---------------------
    best_val_loss = float('inf')
    best_train_loss = float('inf')
    checkpoint_dir = 'checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Training history tracking
    train_losses = []
    val_losses = []

    train_loss_components = {
        'recon': [], 'cl_output': [], 'cd_output': [], 'cm_output': [], 
        'cp_dot': [], 'cp_dot_alt': [], 'Sindy': [], 'sparisty': [], 'rk4_consistency': [], 'stability': []
    }
    val_loss_components = {
        'recon': [],  'cl_output': [], 'cd_output': [], 'cm_output': [], 
        'cp_dot': [], 'cp_dot_alt': [], 'Sindy': [], 'sparisty': [], 'rk4_consistency': [], 'stability': []
    }


    # Helper function to compute cp_dot using selected method
    def compute_cp_dot(method, reconstructed, Z, z_dot_sindy, alpha, model):
        """Compute cp_dot using the specified method"""
        if method == 'original':
            return compute_cp_dot_original(reconstructed, Z, z_dot_sindy)
        elif method == 'functorch':
            return compute_cp_dot_functorch(reconstructed, Z, z_dot_sindy, alpha, model)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def compute_cp_dot_original(reconstructed, Z, z_dot_sindy):
        """Original method: loop through each output dimension"""
        batch_size = reconstructed.shape[0]
        output_dim = reconstructed.shape[1]
        cp_dot = torch.zeros_like(reconstructed)
        
        for i in range(output_dim):
            dcp_dz_i = torch.autograd.grad(
                outputs=reconstructed[:, i], inputs=Z,
                grad_outputs=torch.ones(batch_size, device=device),
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0]
            cp_dot[:, i] = torch.sum(dcp_dz_i * z_dot_sindy, dim=1)
        
        return cp_dot
    
    def compute_cp_dot_functorch(reconstructed, Z, z_dot_sindy, alpha, model):
        """Functorch method: vectorized Jacobian computation"""
        # Create decoder function for this batch
        Z_with_alpha = torch.cat([Z, alpha], dim=-1)
        decoder_func = create_decoder_with_alpha_func(model)
        
        # Compute Jacobian using functorch
        jacobian = vmap(jacrev(decoder_func))(Z_with_alpha)  # Shape: [batch_size, output_dim, latent_dim + 1]
        
        # Extract only the part for Z (not alpha)
        jacobian_Z = jacobian[:, :, :-1]  # Shape: [batch_size, output_dim, latent_dim]
        
        # Compute cp_dot = J_Z * z_dot (where z_dot is only for Z, not alpha)
        cp_dot = torch.bmm(jacobian_Z, z_dot_sindy.unsqueeze(-1)).squeeze(-1)
        
        return cp_dot


    # ------------------- TRAINING LOOP -----------------------------------------   
    n_epochs = 4000
    no_improvement_count = 0 # track now long with no improvement for early stopping 
    
    for epoch in range(n_epochs):
        model.train()                       # auto-encoder 
        
        # initialise all the losses 
        epoch_recon_loss = 0.0
        epoch_cl_output_loss = 0.0
        epoch_cd_output_loss = 0.0
        epoch_cm_output_loss = 0.0
        epoch_cp_dot_loss = 0.0
        epoch_zdot_sindy_loss = 0.0
        epoch_sparsity_loss = 0.0
        epoch_stability_loss = 0.0
        epoch_rk4_consistency_loss = 0.0
        epoch_total_loss = 0.0

        total_batches_train = 0
        
        # loop through all batches 
        for case_name, loader in train_loaders.items():
            total_batches_train += len(loader)
            for batch_idx, (cp_batch, y_batch) in enumerate(loader):

                # Reset gradients at start of each batch
                ae_optimiser.zero_grad()
                dm_optimiser.zero_grad()
                
                # Move batch to device
                cp_batch = cp_batch.float().to(device)
                y_batch = y_batch.float().to(device)

                # Convert alpha to radians
                alpha = y_batch[:, 3].unsqueeze(-1) * (np.pi / 180.0)
                alpha = alpha.to(device)
                alpha_dot = y_batch[:, 4].unsqueeze(-1) * (np.pi / 180.0)
                alpha_dot = alpha_dot.to(device)
                
                # Get true force values
                cl_true = y_batch[:, 0].unsqueeze(1).to(device)
                cd_true = y_batch[:, 1].unsqueeze(1).to(device)
                cm_true = y_batch[:, 2].unsqueeze(1).to(device)

                # run the auto-encoder 
                reconstructed, cl_pred, cd_pred, cm_pred, Z = model(cp_batch, alpha)
                Z = Z.to(device)   # latnet space 
                Z.requires_grad_(True)

                u = torch.cat([alpha, alpha_dot], dim=-1) #  inputs to dynamics model 
                u = u.to(device)

                # Calculate reconstruction loss 
                combined_input = torch.cat([cp_batch, alpha], dim=1)
                recon_loss = F.mse_loss(reconstructed, combined_input)

                # -------------------- calculate per case normalised force losses ------------------------
                cl_loss = F.mse_loss(cl_pred, cl_true) / (case_stats[case_name]['cl']['std'] ** 2)
                cd_loss = F.mse_loss(cd_pred, cd_true) / (case_stats[case_name]['cd']['std'] ** 2)
                cm_loss = F.mse_loss(cm_pred, cm_true) / (case_stats[case_name]['cm']['std'] ** 2)

                # ---------------- calculate dynamics using equation ---------------------------------
                z_dot_sindy = sindy_nonlinear(Z, u)

                # --------------- Weak formulation for Z dot sindy loss -------------------------------------
                dt = 0.001
                T = Z.shape[0]
                t = torch.arange(T, device=device) * dt
                LHS_sindy, RHS_sindy = weak_formulation_xdot(t, Z, z_dot_sindy, **best_weak_params)
                residual = LHS_sindy - RHS_sindy
                zdot_loss_sindy = F.mse_loss(residual, torch.zeros_like(residual))

                # ----------------------- Compute cp_dot using selected method ---------------------------------
                # Time the selected method
                start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                
                # Compute cp_dot using selected method
                cp_dot = compute_cp_dot(jacobian_method, reconstructed, Z, z_dot_sindy, alpha, model)

                # Weak formulation for cp_dot
                T_cp = cp_dot.shape[0]
                t_cp = torch.arange(T_cp, device=device) * dt
                LHS_cp, RHS_cp = weak_formulation_xdot(t_cp, reconstructed, cp_dot, **best_weak_params)
                residual_cp = LHS_cp - RHS_cp
                cp_dot_loss = F.mse_loss(residual_cp, torch.zeros_like(residual_cp))


                # ----------------- Sparsity loss -----------------------------
                sparsity_loss = sindy_nonlinear.compute_sparsity_loss()

                # ------------------------ consistency using RK4 ---------------------------------------
                z_next_rk4 = sindy_consistency_rk4(Z, u)
                rk4_consistency_loss = F.mse_loss(z_next_rk4[:-1], Z[1:])

                # stability regularisation
                # extract Xi coefficients and apply mask from sindy 
                Xi = sindy_nonlinear.get_coefficient_matrix()
                A = Xi[0:2, :].T
                # make A a tensor
                A = torch.tensor(A, device=device, requires_grad=True)  

                stability_loss = stability_regularization(A)

                # --------------------- calculate total loss -----------------------------
                total_loss = (
                    REG_COEFFS['recon'] * recon_loss +
                    REG_COEFFS['cl_output'] * cl_loss +
                    REG_COEFFS['cd_output'] * cd_loss +
                    REG_COEFFS['cm_output'] * cm_loss +
                    REG_COEFFS['cp_dot'] * cp_dot_loss +
                    REG_COEFFS['sindy'] * zdot_loss_sindy +
                    REG_COEFFS['sparsity'] * sparsity_loss+
                    REG_COEFFS['rk4_consistency'] * rk4_consistency_loss +
                    REG_COEFFS['stability'] * stability_loss
                )

                # Backward pass
                total_loss.backward()                

                # Update optimisers
                ae_optimiser.step()
                dm_optimiser.step()
                
                # combine all batch losses in an epoch 
                epoch_recon_loss += recon_loss.item()
                epoch_cp_dot_loss += cp_dot_loss.item()
                epoch_cl_output_loss += cl_loss.item()
                epoch_cd_output_loss += cd_loss.item()
                epoch_cm_output_loss += cm_loss.item()
                epoch_rk4_consistency_loss += rk4_consistency_loss.item()
                epoch_zdot_sindy_loss += zdot_loss_sindy.item()
                epoch_sparsity_loss += sparsity_loss.item()
                epoch_stability_loss += stability_loss.item()
                epoch_total_loss += total_loss.item()
                
        # Calculate average training losses and gradient norms
        avg_recon_loss = epoch_recon_loss / total_batches_train
        avg_cp_dot_loss = epoch_cp_dot_loss / total_batches_train
        avg_cl_output_loss = epoch_cl_output_loss / total_batches_train
        avg_cd_output_loss = epoch_cd_output_loss / total_batches_train
        avg_cm_output_loss = epoch_cm_output_loss / total_batches_train
        avg_rk4_consistency_loss = epoch_rk4_consistency_loss / total_batches_train
        avg_zdot_sindy_loss = epoch_zdot_sindy_loss / total_batches_train
        avg_sparsity_loss = epoch_sparsity_loss / total_batches_train
        avg_stability_loss = epoch_stability_loss / total_batches_train
        avg_total_loss = epoch_total_loss / total_batches_train 
        
        # Store training components
        train_losses.append(avg_total_loss)
        train_loss_components['recon'].append(avg_recon_loss)
        train_loss_components['cp_dot'].append(avg_cp_dot_loss)
        train_loss_components['cl_output'].append(avg_cl_output_loss)
        train_loss_components['cd_output'].append(avg_cd_output_loss)
        train_loss_components['cm_output'].append(avg_cm_output_loss)
        train_loss_components['Sindy'].append(avg_zdot_sindy_loss)
        train_loss_components['sparisty'].append(avg_sparsity_loss)
        train_loss_components['stability'].append(avg_stability_loss)
        train_loss_components['rk4_consistency'].append(avg_rk4_consistency_loss)


        # Validation phase
        model.eval()

        # initialise validation losses 
        val_recon_loss = 0.0
        val_cp_dot_loss = 0.0
        val_cl_output_loss = 0.0
        val_cd_output_loss = 0.0
        val_cm_output_loss = 0.0
        val_zdot_sindy_loss = 0.0
        val_sparsity_loss = 0.0
        val_rk4_consistency_loss = 0.0
        val_stability_loss = 0.0
        val_total_loss = 0.0
        total_batches_val = 0

        # loop through validation batches 
        with torch.no_grad():
            for case_name, loader in val_loaders.items():
                total_batches_val += len(loader)
                for batch_idx, (cp_batch, y_batch) in enumerate(loader):
                    cp_batch = cp_batch.float().to(device)
                    y_batch = y_batch.float().to(device)

                    # Convert alpha to radians
                    alpha = y_batch[:, 3].unsqueeze(-1) * (np.pi / 180.0)
                    alpha_dot = y_batch[:, 4].unsqueeze(-1) * (np.pi / 180.0)
                    
                    # Get true force values
                    cl_true = y_batch[:, 0].unsqueeze(1).to(device)
                    cd_true = y_batch[:, 1].unsqueeze(1).to(device)
                    cm_true = y_batch[:, 2].unsqueeze(1).to(device)

                    # run the auto-encoder 
                    reconstructed, cl_pred, cd_pred, cm_pred, Z = model(cp_batch, alpha)
                    
                    u = torch.cat([alpha, alpha_dot], dim=-1) #  inputs to dynamics model 
                    u = u.to(device)
                    
                    # Calculate reconstruction loss
                    combined_input = torch.cat([cp_batch, alpha], dim=1)
                    recon_loss = F.mse_loss(reconstructed, combined_input)
                    

                    # -------------------- calculate per case normalised force losses ------------------------
                    cl_loss = F.mse_loss(cl_pred, cl_true) / (case_stats[case_name]['cl']['std'] ** 2)
                    cd_loss = F.mse_loss(cd_pred, cd_true) / (case_stats[case_name]['cd']['std'] ** 2)
                    cm_loss = F.mse_loss(cm_pred, cm_true) / (case_stats[case_name]['cm']['std'] ** 2)

                    # ---------------- calculate dynamics using equation ---------------------------------
                    z_dot_sindy = sindy_nonlinear(Z, u )

                    # --------------- Weak formulation for Z dot sindy loss -------------------------------------
                    dt = 0.001
                    T = Z.shape[0]
                    t = torch.arange(T, device=device) * dt
                    LHS_sindy, RHS_sindy = weak_formulation_xdot(t, Z, z_dot_sindy, **best_weak_params)
                    residual = LHS_sindy - RHS_sindy
                    zdot_loss_sindy = F.mse_loss(residual, torch.zeros_like(residual))


                    # --------------- Compute cp_dot for validation using selected method ------------------------------
                    # Note: We need to enable gradient computation for validation too
                    with torch.enable_grad():
                        Z_val = Z.detach().requires_grad_(True)
                        
                        # Re-run forward pass with gradient tracking
                        if jacobian_method == 'original':
                            # For original method, we need to reconstruct with gradients
                            conditioned_latent = torch.cat([Z_val, alpha], dim=-1)
                            reconstructed_val = model.decoder(conditioned_latent)
                            cp_dot_val = compute_cp_dot_original(reconstructed_val, Z_val, z_dot_sindy)
                        else:  # functorch method
                            # For functorch, we can use the same function
                            cp_dot_val = compute_cp_dot_functorch(reconstructed, Z_val, z_dot_sindy, alpha, model)

                    # Weak formulation with computed cp_dot
                    T_val = cp_dot_val.shape[0]
                    t_val = torch.arange(T_val, device=device) * dt
                    LHS_cp, RHS_cp = weak_formulation_xdot(t_val, reconstructed, cp_dot_val, **best_weak_params)
                    residual_cp = LHS_cp - RHS_cp
                    cp_dot_loss = F.mse_loss(residual_cp, torch.zeros_like(residual_cp))

                    # ----------------- Sparsity loss -----------------------------
                    sparsity_loss = sindy_nonlinear.compute_sparsity_loss()

                    # ------------------------ consistency using RK4 ---------------------------------------
                    z_next_rk4 = sindy_consistency_rk4(Z, u)
                    rk4_consistency_loss = F.mse_loss(z_next_rk4[:-1], Z[1:])

                    #----------------- stability regularisation -----------------------------
                    # extract Xi coefficients and apply mask from sindy
                    Xi = sindy_nonlinear.get_coefficient_matrix()
                    A = Xi[0:2, :].T
                    A = torch.tensor(A, device=device, requires_grad=True)
                    stability_loss = stability_regularization(A)


                    # ------------------------ Calculate total loss ---------------------------------------
                    batch_total_loss = (
                        REG_COEFFS['recon'] * recon_loss +
                        REG_COEFFS['cl_output'] * cl_loss +
                        REG_COEFFS['cd_output'] * cd_loss +
                        REG_COEFFS['cm_output'] * cm_loss +
                        REG_COEFFS['cp_dot'] * cp_dot_loss +  
                        REG_COEFFS['sindy'] * zdot_loss_sindy +
                        REG_COEFFS['sparsity'] * sparsity_loss +
                        REG_COEFFS['rk4_consistency'] * rk4_consistency_loss+
                        REG_COEFFS['stability'] * stability_loss
                    )

                    # combine all batch losses in an epoch 
                    val_recon_loss += recon_loss.item()
                    val_cl_output_loss += cl_loss.item()
                    val_cd_output_loss += cd_loss.item()
                    val_cm_output_loss += cm_loss.item()
                    val_cp_dot_loss += cp_dot_loss.item()
                    val_zdot_sindy_loss += zdot_loss_sindy.item()
                    val_sparsity_loss += sparsity_loss.item()
                    val_rk4_consistency_loss += rk4_consistency_loss.item()
                    val_stability_loss += stability_loss.item()
                    val_total_loss += batch_total_loss.item()

        # Calculate average validation losses
        if total_batches_val > 0:
            avg_val_recon = val_recon_loss / total_batches_val
            avg_val_cl_output = val_cl_output_loss / total_batches_val
            avg_val_cd_output = val_cd_output_loss / total_batches_val
            avg_val_cm_output = val_cm_output_loss / total_batches_val
            avg_val_cp_dot = val_cp_dot_loss / total_batches_val
            avg_val_zdot_sindy = val_zdot_sindy_loss / total_batches_val
            avg_val_sparsity = val_sparsity_loss / total_batches_val
            avg_val_rk4_consistency = val_rk4_consistency_loss / total_batches_val  
            avg_val_stability = val_stability_loss / total_batches_val
            avg_val_total_loss = val_total_loss / total_batches_val
        else:
            avg_val_recon = avg_val_cl_output = avg_val_cd_output = avg_val_cm_output  = avg_val_total_loss = avg_val_zdot_sindy = avg_val_sparsity = avg_val_rk4_consistency = avg_val_stability = 0.0


        # -------------------------- safe losses for loss graph ---------------------------------------------
        val_losses.append(avg_val_total_loss)
        val_loss_components['recon'].append(avg_val_recon)
        val_loss_components['cl_output'].append(avg_val_cl_output)
        val_loss_components['cd_output'].append(avg_val_cd_output)
        val_loss_components['cm_output'].append(avg_val_cm_output)
        val_loss_components['cp_dot'].append(avg_val_cp_dot)
        val_loss_components['rk4_consistency'].append(avg_val_rk4_consistency)
        val_loss_components['Sindy'].append(avg_val_zdot_sindy)
        val_loss_components['stability'].append(avg_val_stability)
        val_loss_components['sparisty'].append(avg_val_sparsity)

        # ------------------ Scheduler step --------------------------------------
        ae_scheduler.step(avg_val_total_loss)
        dm_scheduler.step(avg_val_total_loss)

        # update the mask every 50 epochs
        if (epoch + 1) % 20 == 0: 
            sindy_nonlinear.update_threshold_mask(dm_optimiser, threshold=0.005)
            print("Updated SINDy threshold mask")

        # -------------------------------- Print losses for epoch -------------------------------------
        print(f"\nEpoch {epoch+1}/{n_epochs}")
        print(f"Jacobian method: {jacobian_method}")
        
        print(f"TRAIN - Total: {avg_total_loss:.6f} | Recon: {avg_recon_loss:.6f} || CP_dot: {avg_cp_dot_loss:.6f}")
        print(f"       CL_out: {avg_cl_output_loss:.6f} | CD_out: {avg_cd_output_loss:.6f} | CM_out: {avg_cm_output_loss:.6f} | RK4_consistency: {avg_rk4_consistency_loss:.6f} | Stability: {avg_stability_loss:.6f}")
        # print sindy losses
        print(f"       Z_dot_sindy: {avg_zdot_sindy_loss:.6f} | Sparsity: {avg_sparsity_loss:.6f}")

        print(f"VAL   - Total: {avg_val_total_loss:.6f} | Recon: {avg_val_recon:.6f} | CP_dot: {avg_val_cp_dot:.6f}")
        print(f"       CL_out: {avg_val_cl_output:.6f} | CD_out: {avg_val_cd_output:.6f} | CM_out: {avg_val_cm_output:.6f} | RK4_consistency: {avg_val_rk4_consistency:.6f} | Stability: {avg_val_stability:.6f}")
        # print sindy losses
        print(f"       Z_dot_sindy: {avg_val_zdot_sindy:.6f} | Sparsity: {avg_val_sparsity:.6f}")
    
        # ----------------------- Print current learning rates ----------------------------------------------
        current_ae_lr = ae_optimiser.param_groups[0]['lr']
        current_ss_lr = dm_optimiser.param_groups[0]['lr']
        print(f"Learning rates - AE: {current_ae_lr:.2e}, SS: {current_ss_lr:.2e}")

        # ------------------------------ Save best model --------------------------------------------
        if avg_val_total_loss < best_val_loss:
            best_val_loss = avg_val_total_loss
            no_improvement_count = 0
            
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'ae_optimizer_state_dict': ae_optimiser.state_dict(),
                'ss_optimizer_state_dict': dm_optimiser.state_dict(),
                'train_loss': avg_total_loss,
                'val_loss': avg_val_total_loss,
                'best_val_loss': best_val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'train_loss_components': train_loss_components,
                'val_loss_components': val_loss_components,
                'reg_coeffs': REG_COEFFS,
                'encoding_dim': encoding_dim, 
                'sindy_nonlinear': sindy_nonlinear.state_dict(),
                'sindy_term_names': sindy_nonlinear.term_names, 
                'sindy_mask': sindy_nonlinear.mask,
                'jacobian_method': jacobian_method,
                'data_type': data_type,  # NEW: Save data type
                'input_dim': input_dim,       # NEW: Save input dimension
            }
            
            checkpoint_filename = f'best_val_model_{jacobian_method}_{data_type}.pth'
            torch.save(checkpoint, os.path.join(checkpoint_dir, checkpoint_filename))
            print(f"✓ New best model saved as {checkpoint_filename}! Validation loss: {best_val_loss:.6f}")
        else:
            no_improvement_count += 1

        # Save best training model
        best_train_loss = avg_total_loss
        
        train_checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'ae_optimizer_state_dict': ae_optimiser.state_dict(),
            'ss_optimizer_state_dict': dm_optimiser.state_dict(),
            'train_loss': avg_total_loss,
            'val_loss': avg_val_total_loss,
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_loss_components': train_loss_components,
            'val_loss_components': val_loss_components,
            'reg_coeffs': REG_COEFFS,
            'encoding_dim': encoding_dim, 
            'sindy_nonlinear': sindy_nonlinear.state_dict(),
            'sindy_term_names': sindy_nonlinear.term_names, 
            'sindy_mask': sindy_nonlinear.mask,
            'jacobian_method': jacobian_method,
            'data_type': data_type,  # NEW: Save data type
            'input_dim': input_dim,       # NEW: Save input dimension
        }

            
        train_checkpoint_filename = f'final_model_{jacobian_method}_{data_type}.pth'
        torch.save(train_checkpoint, os.path.join(checkpoint_dir, train_checkpoint_filename))
        print(f"✓ New training model saved as {train_checkpoint_filename}! Training loss: {best_train_loss:.6f}")

        # -------------------------------- Early stopping -----------------------------------------------
        if no_improvement_count >= 500:
            print(f"Early stopping at epoch {epoch+1} - no improvement for 100 epochs")
            break

if __name__ == "__main__":
    main()