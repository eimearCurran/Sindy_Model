import os
import argparse
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from functions import load_hdf5_data, prepare_train_test_data, weak_formulation_xdot, stability_regularization, compute_case_specific_statistics, load_data_with_pod_option, create_decoder_with_alpha_func
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.nn.functional as F
from Autoencoder import Cond_Autoencoder
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sindy_functions_masking import SINDyNonlinear
from torch.func import jacrev, vmap
import time
import random


class EfficientRK4:
    """Optimized RK4 implementation with precomputed constants"""
    def __init__(self, dt=0.001):
        self.dt = dt
        self.dt_half = dt * 0.5
        self.dt_sixth = dt / 6.0
        self.two = torch.tensor(2.0)
        
    def step(self, z, u, sindy_model):
        """Single optimized RK4 step"""
        k1 = sindy_model(z, u)
        k2 = sindy_model(z + self.dt_half * k1, u)
        k3 = sindy_model(z + self.dt_half * k2, u)
        k4 = sindy_model(z + self.dt * k3, u)
        
        return z + self.dt_sixth * (k1 + self.two*k2 + self.two*k3 + k4)

def compute_vectorized_rk4_loss(Z, u, sindy_nonlinear, n_steps=50, num_rollouts=30, dt=0.001):
    """Vectorized batch rollout for RK4 consistency loss"""
    batch_size = Z.shape[0]
    
    # Early return if batch is too small
    if batch_size < n_steps + 1:
        return torch.tensor(0.0, device=Z.device)
    
    # Use GPU random sampling (faster than CPU random.sample)
    max_start = batch_size - n_steps
    num_rollouts = min(num_rollouts, max_start)
    
    # Generate random indices on GPU
    start_indices = torch.randint(0, max_start, (num_rollouts,), device=Z.device)
    
    # Gather initial conditions
    Z_init = Z[start_indices]  # [num_rollouts, latent_dim]
    u_init = u[start_indices]  # [num_rollouts, input_dim]
    
    # Initialize RK4
    rk4 = EfficientRK4(dt=dt)
    
    # Rollout all trajectories simultaneously
    Z_current = Z_init
    total_loss = 0.0
    valid_steps = 0
    
    for step in range(n_steps):
        # Single RK4 step for all trajectories
        Z_current = rk4.step(Z_current, u_init, sindy_nonlinear)
        
        # Target indices
        target_idx = start_indices + step + 1
        
        # Get targets
        Z_target = Z[target_idx]
        
        # Compute loss for all valid trajectories
        loss = F.mse_loss(Z_current, Z_target, reduction='sum')
        total_loss += loss
        valid_steps += num_rollouts
    
    # Return average loss
    return total_loss / max(1, valid_steps)



class OptimizedRK4Layer(torch.nn.Module):
    """Optimized RK4 layer that can handle batch rollouts efficiently"""
    def __init__(self, sindy_model, dt=0.001, max_steps=50):
        super().__init__()
        self.sindy_model = sindy_model
        self.rk4 = EfficientRK4(dt=dt)
        self.max_steps = max_steps
        
    def forward_single_step(self, z_t, u):
        """Single RK4 step"""
        return self.rk4.step(z_t, u, self.sindy_model)
    
    def forward(self, z_t, u, mode='vectorized', num_rollouts=30):
        """Rollout with optimized implementation"""
        
        return compute_vectorized_rk4_loss(
            z_t, u, self.sindy_model, 
            n_steps=self.max_steps,
            num_rollouts=num_rollouts,
            dt=self.rk4.dt
        )
