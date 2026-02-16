import torch
import torch.nn as nn
import numpy as np


# ============================================================================
# LIBRARY BUILDER FUNCTIONS (unchanged)
# ============================================================================

def build_hybrid_library(Z, alpha, alpha_dot):
    batch_size = Z.shape[0]
    device = Z.device
    
    z1, z2 = Z[:, 0:1], Z[:, 1:2]
    
    # Initialize lists
    terms = []
    term_names = []
    
    # 1. Constant term
    
    # 2. Linear terms in z
    terms.append(z1)
    term_names.append('z1')
    terms.append(z2)
    term_names.append('z2')
    
    # 3. Linear term in alpha
    terms.append(alpha)
    term_names.append('α')
    
    # 4. Linear term in alpha_dot (ONLY linear, no polynomials!)
    terms.append(alpha_dot)
    term_names.append('α_dot')
    
    # 5. Quadratic terms in z (z1^2, z1*z2, z2^2)
    terms.append(z1**2)
    term_names.append('z1²')
    
    terms.append(z1*z2)
    term_names.append('z1z2')
    
    terms.append(z2**2)
    term_names.append('z2²')
    
    # 6. Cubic terms in z (z1^3, z1^2*z2, z1*z2^2, z2^3)
    terms.append(z1**3)
    term_names.append('z1³')
    
    terms.append(z1**2 * z2)
    term_names.append('z1²z2')
    
    terms.append(z1 * z2**2)
    term_names.append('z1z2²')
    
    terms.append(z2**3)
    term_names.append('z2³')
    
    # # 7. Mixed terms: z * alpha (linear in alpha, up to quadratic in z)
    # terms.append(z1 * alpha)
    # term_names.append('z1α')
    
    # terms.append(z2 * alpha)
    # term_names.append('z2α')
    
    # terms.append(z1**2 * alpha)
    # term_names.append('z1²α')
    
    # terms.append(z1*z2 * alpha)
    # term_names.append('z1z2α')
    
    # terms.append(z2**2 * alpha)
    # term_names.append('z2²α')
    
    # # 8. Mixed terms: z * alpha_dot (linear in alpha_dot, up to quadratic in z)
    # terms.append(z1 * alpha_dot)
    # term_names.append('z1α_dot')
    
    # terms.append(z2 * alpha_dot)
    # term_names.append('z2α_dot')

    # terms.append(z1**2 * alpha_dot)
    # term_names.append('z1²α_dot')       

    # terms.append(z1*z2 * alpha_dot)
    # term_names.append('z1z2α_dot')

    # terms.append(z2**2 * alpha_dot)
    # term_names.append('z2²α_dot')

    # # random nonlinear option to test masking
    # terms.append(z2**3 * alpha_dot)
    # term_names.append('z2³α_dot')
    
    # Concatenate all terms
    library = torch.cat(terms, dim=1)
    
    return library, term_names


# ============================================================================
# SINDY NONLINEAR COMPONENT CLASS (UPDATED)
# ============================================================================

class SINDyNonlinear(nn.Module):
    """SINDy-based nonlinear component for dynamics with PERMANENT one-way masking"""
    def __init__(self, threshold=0.01, device=None):
        super().__init__()
        
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        
        # set to none before building the library
        self.n_terms = None
        self.Xi = None  
        self.mask = None
        self.perm_mask = None  # NEW: Permanent mask (once masked, stays masked)
        self.term_names = None

    def compute_sparsity_loss(self):
        # Calculate L1 regularization on coefficients
        sparsity_loss = torch.sum(torch.abs(self.Xi))
        return sparsity_loss
        
    def initialize_parameters(self, n_terms):
        self.n_terms = n_terms
        # Initialize with small random values
        self.Xi = nn.Parameter(torch.ones(n_terms, 2, device=self.device))
        # Initialize working mask (all active)
        self.mask = torch.ones_like(self.Xi, dtype=torch.bool, device=self.device)
        # Initialize permanent mask (nothing masked yet)
        self.perm_mask = torch.zeros_like(self.Xi, dtype=torch.bool, device=self.device)
    
    def build_library(self, Z, u):
        # Split u into alpha and alpha_dot
        alpha = u[:, 0:1]
        alpha_dot = u[:, 1:2]
        
        # Build the constrained library
        library, term_names = build_hybrid_library(Z, alpha, alpha_dot)

        self.term_names = term_names
        # Only initialize if not already initialized
        if self.Xi is None:
            self.initialize_parameters(library.shape[1])
        
        return library
    
    def forward(self, Z, u):
        # Build library for current batch
        library = self.build_library(Z, u)
        
        # Apply PERMANENT mask to coefficients
        # Note: We multiply by (1 - perm_mask) to zero out permanently masked terms
        if self.perm_mask is not None:
            # Create active mask (inverse of permanent mask)
            active_mask = ~self.perm_mask
            # Apply mask to coefficients
            masked_Xi = self.Xi * active_mask.float()
        else:
            masked_Xi = self.Xi
        
        # Calculate nonlinear part
        nonlinear_part = library @ masked_Xi
        return nonlinear_part

    def update_threshold_mask(self, optimizer=None, threshold=0.01):
        """
        PERMANENT one-way masking: once a term is masked, it stays masked forever.
        No reactivation allowed.
        
        Args:
            optimizer: The optimizer used for training (to clear its state for masked terms)
            threshold: Terms with absolute coefficient value less than this threshold get permanently masked
        """
        
        with torch.no_grad():
            abs_coeffs = torch.abs(self.Xi.data)
            
            # Find terms below threshold THIS epoch
            newly_below = torch.zeros_like(self.perm_mask, dtype=torch.bool)
            
            for j in range(2):
                col_sum = abs_coeffs[:, j].sum()
                if col_sum > 0:
                    newly_below[:, j] = abs_coeffs[:, j] < threshold
                else:
                    # If all coefficients are zero, nothing new to mask
                    newly_below[:, j] = False
            
            # PERMANENTLY add them to the mask (one-way operation)
            self.perm_mask = self.perm_mask | newly_below
            
            # Update working mask (inverse of permanent mask)
            self.mask = ~self.perm_mask
            
            # Force permanently masked terms to exactly zero
            self.Xi.data = self.Xi.data * self.mask.float()
            
            # Clear optimizer state for newly masked terms
            if optimizer is not None and newly_below.any():
                state = optimizer.state.get(self.Xi)
                if state:
                    if 'exp_avg' in state:
                        state['exp_avg'][newly_below] = 0
                    if 'exp_avg_sq' in state:
                        state['exp_avg_sq'][newly_below] = 0
            
            # Also zero out any gradients for permanently masked terms
            if self.Xi.grad is not None:
                self.Xi.grad[self.perm_mask] = 0
        
        # Calculate statistics
        active_terms = self.mask.sum().item()
        total_terms = self.mask.numel()
        sparsity = 100 * (total_terms - active_terms) / total_terms
        
        print(f"Active terms: {active_terms}/{total_terms} ({sparsity:.1f}% sparse)")
        print(f"Permanently masked: {self.perm_mask.sum().item()}/{total_terms}")
        
        # Print detailed contribution analysis
        print("\nTerm Contributions (✗ = PERMANENTLY masked, ✓ = active):")
        print("-" * 50)
        Xi_np = self.Xi.detach().cpu().numpy()
        
        # Track changes
        newly_permanent_count = 0
        if hasattr(self, '_prev_perm_mask'):
            newly_permanent = self.perm_mask & (~self._prev_perm_mask)
            newly_permanent_count = newly_permanent.sum().item()
        else:
            newly_permanent = self.perm_mask.clone()
            newly_permanent_count = self.perm_mask.sum().item()
            self._prev_perm_mask = torch.zeros_like(self.perm_mask)
        
        for j in range(2):
            print(f"\nEquation {j+1} (z{j+1}_dot):")
            for i, term_name in enumerate(self.term_names):
                coeff = Xi_np[i, j]
                is_permanently_masked = self.perm_mask[i, j].item()
                is_newly_masked = newly_permanent[i, j].item() if i < newly_permanent.shape[0] else False
                
                if is_permanently_masked:
                    if is_newly_masked:
                        status = "✗Ⓝ"  # N for Newly permanent
                    else:
                        status = "✗"
                else:
                    status = "✓"
                
                print(f"  {status} {term_name:10s}: coeff={coeff:8.4f}")
        
        # Print summary of newly permanent masks
        if newly_permanent_count > 0:
            print(f"\nNEWLY PERMANENTLY MASKED this epoch ({newly_permanent_count} terms):")
            for j in range(2):
                for i, term_name in enumerate(self.term_names):
                    if i < newly_permanent.shape[0] and newly_permanent[i, j]:
                        coeff = Xi_np[i, j]
                        print(f"  Eq{j+1} {term_name}: now PERMANENTLY zero")
        
        # Save for next comparison
        self._prev_perm_mask = self.perm_mask.clone()
        
        return self.mask
    
    def get_sparsity_stats(self):
        """Calculate sparsity statistics"""
        if self.Xi is None:
            return 0, 0, 0.0
        
        if self.perm_mask is not None:
            active = (~self.perm_mask).sum().item()
        elif self.mask is not None:
            active = self.mask.sum().item()
        else:
            active = self.Xi.numel()
            
        total = self.Xi.numel()
        sparsity = 100 * (total - active) / total if total > 0 else 0.0
        return active, total, sparsity
    
    def print_equations(self):
        """Print discovered nonlinear equations"""
        if self.Xi is None or self.term_names is None:
            print("SINDy model not initialized yet")
            return
        
        # Use permanently masked coefficients for display
        if self.perm_mask is not None:
            Xi_display = self.Xi.data * (~self.perm_mask).float()
        else:
            Xi_display = self.Xi.data
            
        Xi_np = Xi_display.detach().cpu().numpy()
        
        print("\n" + "="*60)
        print("DISCOVERED SINDy NONLINEAR TERMS (permanently masked terms = 0):")
        print("="*60)
        
        for j in range(2):  # For z1 and z2
            eq_terms = []
            for i, term in enumerate(self.term_names):
                coeff = Xi_np[i, j]
                if abs(coeff) > 0.0001:  # Small threshold for display
                    sign = "-" if coeff < 0 else "+"
                    eq_terms.append(f"{sign} {abs(coeff):.4f}{term}")
            
            if eq_terms:
                if eq_terms[0].startswith("+ "):
                    eq_terms[0] = eq_terms[0][2:]
                equation = " ".join(eq_terms)
                print(f"F_{j+1}(z,α,α_dot) = {equation}")
            else:
                print(f"F_{j+1}(z,α,α_dot) = 0")
        
        active, total, sparsity = self.get_sparsity_stats()
        print(f"\nSparsity: {active}/{total} active coefficients ({sparsity:.1f}% sparse)")
        print("="*60)
    
    def get_coefficient_matrix(self):
        """Get the coefficient matrix for analysis (with permanent masking applied)"""
        if self.Xi is None:
            return None
        
        # Apply permanent mask before returning
        if self.perm_mask is not None:
            Xi_display = self.Xi.data * (~self.perm_mask).float()
        else:
            Xi_display = self.Xi.data
            
        return Xi_display.detach().cpu().numpy()
    
    def get_masks(self):
        """Get both working and permanent masks for analysis"""
        return {
            'working_mask': self.mask.cpu().numpy() if self.mask is not None else None,
            'permanent_mask': self.perm_mask.cpu().numpy() if self.perm_mask is not None else None,
            'coefficients': self.get_coefficient_matrix()
        }
    
    def get_coefficient_matrix(self):
        if self.perm_mask is not None:
            Xi_display = self.Xi.data * (~self.perm_mask).float()
        else:
            Xi_display = self.Xi.data

        return Xi_display.detach().cpu().numpy()
