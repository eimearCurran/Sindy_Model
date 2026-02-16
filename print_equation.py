import os
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from functions import load_hdf5_data, prepare_train_test_data, weak_formulation_xdot, stability_regularization, compute_case_specific_statistics 
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.nn.functional as F
from Autoencoder import Cond_Autoencoder
from torch.optim.lr_scheduler import  ReduceLROnPlateau
from sindy_functions_masking import SINDyNonlinear

def get_full_dynamics_equations(checkpoint_path, threshold=0.01):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Detach tensors before converting to numpy
    sindy_coeffs = checkpoint['sindy_nonlinear']['Xi'].detach().numpy()
    print(sindy_coeffs)
    term_names = checkpoint['sindy_term_names']

    mask = checkpoint['sindy_mask'].numpy()
    print(f"Using saved mask ({mask.sum()}/{mask.size} terms active)")
    # print full mask in matrix format 
    print("Full mask matrix:")
    print(mask)
    print("Mask shape:", mask.shape)

    
    print("SINDY Coefficients (only showing non-zero/masked ones):")
    print("="*70)
    
    for j in range(2):
        print(f"\nEquation for z{j+1}_dot:")
        print("-" * 40)
        
        # Find non-zero coefficients using mask
        nonlinear_terms = []
        for i, term in enumerate(term_names):
            coeff = sindy_coeffs[i, j]

            # apply mask to determine if term is active
            coeff = coeff if mask[i, j] else 0.0
            if mask[i, j]:  # Only show terms where mask is True
                sign = "+" if coeff >= 0 else "-"
                abs_coeff = abs(coeff)
                nonlinear_terms.append(f"{sign} {abs_coeff:.4f}*{term}")
        
        if nonlinear_terms:
            # Handle first term's sign
            if nonlinear_terms[0].startswith("+ "):
                nonlinear_terms[0] = nonlinear_terms[0][2:]
            equation = " ".join(nonlinear_terms)
        else:
            equation = "0"
        
        print(f"z{j+1}_dot = {equation}")
        
        # Print detailed coefficient table for this equation
        print("\nDetailed coefficients for z{}_dot:".format(j+1))
        print("{:20} {:>15} {:>15}".format("Term", "Coefficient", "Active"))
        print("-" * 50)
        for i, term in enumerate(term_names):
            coeff = sindy_coeffs[i, j]
            is_active = mask[i, j]
            if is_active or abs(coeff) > 0.001:  # Show all non-zero or active
                active_str = "✓" if is_active else "✗"
                print("{:20} {:>15.6f} {:>15}".format(term, coeff, active_str))
    
    print("\n" + "="*70)
    
    # Print sparsity statistics
    active_count = mask.sum()
    total_count = mask.size
    sparsity_percent = 100 * (total_count - active_count) / total_count
    
    print(f"\nSparsity Statistics:")
    print(f"Active terms: {active_count}/{total_count}")
    print(f"Sparsity: {sparsity_percent:.1f}%")
    print("="*70)

# Usage
get_full_dynamics_equations('checkpoints/final_model_functorch_pod.pth')
# get_full_dynamics_equations('0402.pth')  final_model_functorch_pod.pth
