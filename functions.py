import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
import re
from torch.func import jacrev, vmap  # Updated import


########################################################################################################################################
# ---------------------------------- loading data -----------------------------------------------------------------------------------
##########################################################################################################################################

def load_hdf5_data(file_paths, linear_duplication_count=3, nonlinear_duplication_count=2, use_only_linear=False):
    """Load and preprocess HDF5 data from multiple files into dataloaders """

    # can specify if you want only linear cases and if you want cases to be duplicated 

    
    dataloaders, tensors, targets = {}, {}, {}
    sensor_names = [f'sensor_{i}' for i in range(1, 37)]  # 36 sensors
    
    all_cases_data = []
    case_info = {}  # Store case data and target info
    
    for file_path in file_paths:
        print(f"\nProcessing file: {file_path}")
        
        with h5py.File(file_path, 'r') as f:            
            # Process cases in this file
            for case_name in f.keys():
                if case_name in case_info:
                    print(f"Case {case_name} already loaded, skipping duplicate")
                    continue
                
                # Classify case as linear or nonlinear
                case_type = classify_case_linearity(case_name, file_path)
                
                # Skip nonlinear cases if use_only_linear is True
                if use_only_linear and case_type == "nonlinear":
                    print(f"    Skipping nonlinear case: {case_name} (use_only_linear=True)")
                    continue
                
                # Check if this case should be duplicated 
                should_duplicate = should_extend_case(case_name) 
                
                # Determine duplication count based on case type and format
                if should_duplicate:
                    if case_type == "linear":
                        duplication_count = linear_duplication_count
                        duplication_type = f"linear_duplicate_{linear_duplication_count}x"
                    elif case_type == "nonlinear":
                        # Only duplicate nonlinear cases if count > 0
                        if nonlinear_duplication_count > 0:
                            duplication_count = nonlinear_duplication_count
                            duplication_type = f"nonlinear_duplicate_{nonlinear_duplication_count}x"
                        else:
                            # If nonlinear_duplication_count = 0, skip duplication but still load the case
                            duplication_count = 1
                            duplication_type = "nonlinear_no_duplication"
                else:
                    duplication_count = 1
                    duplication_type = "ramp_no_duplication"
                
                
                all_data, Y_values, n_timepoints = load_original_case_data(
                        f, case_name, sensor_names, extension_ratio=1.0
                    )
                
                
                # Duplicate both data AND targets based on duplication count
                if duplication_count > 1:
                    # Stack the data duplication_count times
                    all_data_duplicated = np.vstack([all_data] * duplication_count)
                    Y_values_duplicated = np.vstack([Y_values] * duplication_count)
                    print(f"    Duplicated {case_name} ({case_type}) {duplication_count} times: {len(all_data)} → {len(all_data_duplicated)} samples")
                else:
                    all_data_duplicated = all_data
                    Y_values_duplicated = Y_values
                
                # Store raw data for global scaling
                all_cases_data.append(all_data_duplicated)
                
                # Extract AOA for reporting
                aoa_value = extract_aoa_from_case_name(case_name)
                
                # Store case info
                case_info[case_name] = {
                    'data': all_data_duplicated,
                    'targets': Y_values_duplicated,
                    'original_length': n_timepoints,
                    'duplicated_length': len(all_data_duplicated),
                    'duplication_count': duplication_count,
                    'case_type': case_type,
                    'aoa': aoa_value if aoa_value is not None else 'unknown',
                    'duplication_type': duplication_type,
                    'source_file': file_path,
                    'should_duplicate': should_duplicate,
                    'original_data_shape': all_data.shape if all_data is not None else None
                }
    
    if not all_cases_data:
        raise ValueError("No data loaded from any file!")
    
    # Print summary of loaded cases
    print("\n" + "="*80)
    print("LOADED CASES SUMMARY")
    print("="*80)
    linear_cases = [k for k, v in case_info.items() if v['case_type'] == 'linear']
    nonlinear_cases = [k for k, v in case_info.items() if v['case_type'] == 'nonlinear']
    print(f"Total cases loaded: {len(case_info)}")
    print(f"Linear cases: {len(linear_cases)}")
    print(f"Nonlinear cases: {len(nonlinear_cases)}")
    
    if use_only_linear and nonlinear_cases:
        print(f"\nWARNING: use_only_linear=True but {len(nonlinear_cases)} nonlinear cases were loaded!")
        print("This might indicate issues with case classification.")
    
    # Fit global scaler on ALL data from ALL cases
    all_data_combined = np.vstack(all_cases_data)
    global_scaler = StandardScaler()
    global_scaler.fit(all_data_combined)
    
    # Second pass: scale each case with the global scaler
    for case_name, info in case_info.items():
        # Scale using the global scaler
        X_scaled = global_scaler.transform(info['data'])
        
        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X_scaled)
        Y_tensor = torch.FloatTensor(info['targets'])
        
        # Verify they have the same length
        assert X_tensor.shape[0] == Y_tensor.shape[0], f"Size mismatch in {case_name}: X={X_tensor.shape[0]}, Y={Y_tensor.shape[0]}"
        
        # Create dataset and dataloader
        dataset = TensorDataset(X_tensor, Y_tensor)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        # Store results
        dataloaders[case_name] = dataloader
        tensors[case_name] = X_tensor
        targets[case_name] = Y_tensor
    
    return dataloaders, tensors, targets, global_scaler, case_info


# actual loading function:
def load_original_case_data(f, case_name, sensor_names, extension_ratio):
    """Load data from original format HDF5 file."""
    try:
        # Load pressure data from all sensors
        pressure_data = f[case_name]['pressure']
        sample_data = pressure_data[sensor_names[0]][:]
        n_timepoints = len(sample_data)
        
        # Create array to store all sensor data (time × sensors)
        all_data = np.zeros((n_timepoints, len(sensor_names)))
        for i, sensor in enumerate(sensor_names):
            all_data[:, i] = pressure_data[sensor][:].flatten()

        # Prepare targets (mean Cl, Cd, Cm, alpha, alpha_dot)
        main_group = f[case_name]
        alpha = main_group['mean_alpha'][:]
        
        alpha_dot = np.zeros_like(alpha)
        dt = 0.001
        alpha_dot[1:-1] = (alpha[2:] - alpha[:-2]) / (2 * dt)  # central diff
        alpha_dot[0] = (alpha[1] - alpha[0]) / dt              # forward diff
        alpha_dot[-1] = (alpha[-1] - alpha[-2]) / dt           # backward diff
        alpha_dot[np.abs(alpha_dot) < 0.001] = 0
        
        Y_values = np.column_stack([
            main_group['mean_Cl'][:],
            main_group['mean_Cd'][:],
            main_group['mean_Cm'][:],
            alpha,
            alpha_dot
        ])
        
        return all_data, Y_values, n_timepoints
        
    except Exception as e:
        print(f"Error loading original case {case_name}: {e}")
        return None, None, 0

# extension function:
def extend_by_ratio(data, extension_ratio):
    """Extend data by repeating based on extension ratio."""
    current_length = len(data)
    target_length = int(current_length * extension_ratio)
    
    if current_length >= target_length:
        return data[:target_length]
    
    # Calculate how many repetitions needed
    repeats_needed = (target_length + current_length - 1) // current_length
    
    # Repeat the data
    extended_data = np.tile(data, (repeats_needed, 1))
    
    # Trim to exact target length
    return extended_data[:target_length]



# static data loading
def load_static_h5_data(static_file_path, global_scaler, target_dim=36, time_points=100):
    """
    Loads static pressure data from the new HDF5 format and formats it to match dynamic data structure.
    Creates a time series from the static averages to match the expected input format.
    """
    all_pressures = []
    all_alphas = []
    all_cls = []
    all_cds = []
    all_cms = []
    case_names = []
 
    print(f"Loading static data from {static_file_path}...")
   
    with h5py.File(static_file_path, 'r') as f:
        # Iterate through all groups in the root (they are named like 'static_aoa-6.55')
        for case_name in f.keys():
            case_group = f[case_name]
           
            # Check if this group has pressure data
            if 'pressure' in case_group:
                pressure_group = case_group['pressure']
               
                # Collect all sensor pressures
                pressure_avgs = []
                for sensor_idx in range(36):
                    sensor_key = f'sensor_{sensor_idx+1}'
                    pressure_avgs.append(pressure_group[sensor_key][()])

               
                # Convert to numpy array
                pressure_avg = np.array(pressure_avgs)
 
                # Get other values from the group - extract scalar values from arrays
                alpha_attr = case_group.attrs.get('AoA', -999.0)
                alpha = float(alpha_attr[0]) if len(alpha_attr) > 0 else -999.0
                
                cl_data = case_group['mean_Cl'][()]
                Cl = float(cl_data[0]) if hasattr(cl_data, '__len__') else float(cl_data)

                cd_data = case_group['mean_Cd'][()]
                Cd = float(cd_data[0]) if hasattr(cd_data, '__len__') else float(cd_data)
             
                cm_data = case_group['mean_Cm'][()]
                Cm = float(cm_data[0]) if hasattr(cm_data, '__len__') else float(cm_data)

                # Repeat the average value to create a time series that matches dynamic data format
                pressure_time_series = np.tile(pressure_avg, (time_points, 1))  # shape: (time_points, 36)
               
                all_pressures.append(pressure_time_series)
                all_alphas.extend([alpha] * time_points)  # Repeat alpha for each time point
                all_cls.extend([Cl] * time_points)        # Repeat Cl for each time point
                all_cds.extend([Cd] * time_points)        # Repeat Cd for each time point
                all_cms.extend([Cm] * time_points)        # Repeat Cm for each time point
                case_names.extend([case_name] * time_points)

 
    # Combine all static data (N_cases * time_points) x 36
    static_data_combined = np.vstack(all_pressures)
   
    # Scale the static data using the global scaler from the dynamic data - VERY IMPORTANT!!!
    X_scaled = global_scaler.transform(static_data_combined)
 
    # Convert to PyTorch tensors
    X_tensor = torch.FloatTensor(X_scaled)
    alpha_tensor = torch.FloatTensor(np.array(all_alphas).reshape(-1, 1))
    cl_tensor = torch.FloatTensor(np.array(all_cls))
    cd_tensor = torch.FloatTensor(np.array(all_cds))
    cm_tensor = torch.FloatTensor(np.array(all_cms))
   
    return X_tensor, alpha_tensor, cl_tensor, cd_tensor, cm_tensor, case_names



def prepare_train_test_data(data_dicts, train_cases=None, val_cases=None, test_cases=None, 
                           val_split=0.15, train_split=0.75, batch_size=64, seed=42):
    """Create DataLoaders with specific test cases and random train/val split.
    
    Args:
        data_dicts: Tuple of (dataloaders, tensors, targets)
        test_cases: List of case names to reserve for testing (optional)
        val_split: Fraction of remaining data for validation (default 0.15)
        train_split: Fraction of remaining data for training (default 0.75)
        batch_size: Batch size for DataLoaders
        seed: Random seed for reproducibility
    """
    dataloaders, tensors, targets = data_dicts
    all_case_names = sorted(dataloaders.keys())
    
    # Validate test cases exist
    if test_cases:
        test_names = []
        invalid_test_cases = []
        for case in test_cases:
            if case in all_case_names:
                test_names.append(case)
            else:
                invalid_test_cases.append(case)
        if invalid_test_cases:
            print(f"Warning: The following test cases were not found: {invalid_test_cases}")
    else:
        test_names = []
    
    # Remove test cases from available cases
    remaining_cases = [case for case in all_case_names if case not in test_names]
    
    # Check for manually specified train/val cases
    if train_cases is not None or val_cases is not None:
        # Use manually specified cases for train/val
        train_names = train_cases or []
        val_names = val_cases or []
        
        # Validate manual cases exist
        def validate_cases(case_list, split_name):
            valid = []
            invalid = []
            for case in case_list:
                if case in remaining_cases:
                    valid.append(case)
                else:
                    invalid.append(case)
            if invalid:
                print(f"Warning: The following {split_name} cases were not found in remaining cases: {invalid}")
            return valid
        
        train_names = validate_cases(train_names, "training")
        val_names = validate_cases(val_names, "validation")
        
        # Check for duplicates
        duplicates = set(train_names).intersection(set(val_names))
        if duplicates:
            print(f"Warning: The following cases appear in both train and val: {duplicates}")
        
    else:
        # Random split for remaining cases
        np.random.seed(seed)
        np.random.shuffle(remaining_cases)
        
        n_remaining = len(remaining_cases)
        n_val = max(1, int(n_remaining * val_split))
        
        # Split remaining cases into train and val
        val_names = remaining_cases[:n_val]
        train_names = remaining_cases[n_val:]
    
    # Print summary
    print("\n" + "="*60)
    print("DATA SPLIT SUMMARY")
    print("="*60)
    print(f"Total cases: {len(all_case_names)}")
    print(f"Test cases (specified): {len(test_names)}")
    print(f"Remaining cases for train/val: {len(remaining_cases)}")
    print(f"Training cases: {len(train_names)}")
    print(f"Validation cases: {len(val_names)}")
    print("-"*60)
    
    # Show which cases are in each split
    print(f"\nTest cases: {test_names}")
    print(f"\nTraining cases: {train_names}")
    print(f"\nValidation cases: {val_names}")
    
    # Create dataloaders
    train_loaders = {
        name: DataLoader(TensorDataset(tensors[name], targets[name]),
                         batch_size=batch_size, shuffle=False)
        for name in train_names
    }
    
    val_loaders = {
        name: DataLoader(TensorDataset(tensors[name], targets[name]),
                         batch_size=batch_size, shuffle=False)
        for name in val_names
    }
    
    test_loaders = {
        name: DataLoader(TensorDataset(tensors[name], targets[name]),
                        batch_size=len(tensors[name]), shuffle=False)
        for name in test_names
    }
    
    return train_loaders, val_loaders, test_loaders

###########################################################################################################################################
#---------------------------------------------- loading data with POD ------------------------------------------------------------------------
###############################################################################################################################################
def compute_pod_modes_and_project(data_dicts, n_modes=10, batch_size= 2500):

    # Unpack the data
    dataloaders, tensors, targets, global_scaler, case_info = data_dicts

    # Step 1: Collect all training data for POD computation
    all_training_data = []
    
    for case_name, tensor in tensors.items():
        # Convert tensor back to numpy for POD computation
        case_data = tensor.numpy()
        all_training_data.append(case_data)
    
    # Stack all data
    all_data_matrix = np.vstack(all_training_data)  # Shape: (n_total_samples × 36)

    # Center the data (subtract mean)
    data_mean = np.mean(all_data_matrix, axis=0, keepdims=True)
    data_centered = all_data_matrix - data_mean
    
    # Perform SVD
    U, S, Vt = np.linalg.svd(data_centered.T, full_matrices=False)  # Transpose for proper dimensions
    
    # Keep first n_modes
    pod_modes = U[:, :n_modes]  # Shape: (36 × n_modes)
    
    # Step 3: Project all cases onto POD modes
    pod_tensors = {}
    pod_coefficients_list = []
    
    for case_name, tensor in tensors.items():
        # Convert to numpy and project
        case_data = tensor.numpy()  # Shape: (n_samples × 36)
        
        # Project onto POD modes: coefficients = data × pod_modes
        pod_coefficients = case_data @ pod_modes  # Shape: (n_samples × n_modes)
        pod_tensors[case_name] = torch.FloatTensor(pod_coefficients)
        
        # Collect for scaling
        pod_coefficients_list.append(pod_coefficients)
        
        # Update case_info with POD statistics
        case_info[case_name]['pod_coefficients_shape'] = pod_coefficients.shape
        case_info[case_name]['original_data_shape'] = case_data.shape
    
    # Step 4: Create new scaler for POD coefficients
    all_pod_coefficients = np.vstack(pod_coefficients_list)
    pod_scaler = StandardScaler()
    pod_scaler.fit(all_pod_coefficients)
    
    # Step 5: Scale POD coefficients and create dataloaders
    pod_dataloaders = {}
    scaled_pod_tensors = {}
    
    for case_name in tensors.keys():
        # Get POD coefficients and scale them
        pod_coeff = pod_tensors[case_name].numpy()
        pod_coeff_scaled = pod_scaler.transform(pod_coeff)
        
        # Convert back to tensor
        scaled_pod_tensors[case_name] = torch.FloatTensor(pod_coeff_scaled)
        
        # Create dataloader
        dataset = TensorDataset(
            torch.FloatTensor(pod_coeff_scaled),  # POD coefficients as input
            targets[case_name]                    # Same targets as before
        )
        pod_dataloaders[case_name] = DataLoader(
            dataset, 
            batch_size= batch_size ,  # Match your original batch size
            shuffle=False
        )
    
    return (pod_dataloaders, scaled_pod_tensors, targets, 
            pod_scaler, pod_modes, case_info)


def load_data_with_pod_option(file_paths, use_pod=True, n_modes=10, 
                              pod_modes_path=None, **kwargs):
   
    # First, load the raw data using your existing function
    print("Loading raw data...")
    raw_data = load_hdf5_data(file_paths, **kwargs)
    
    if not use_pod:
        print("Using raw Cp data (no POD transformation)")
        return raw_data
    
    print(f"\nApplying POD transformation with {n_modes} modes...")
    
    # Generate default save path if not provided
    if pod_modes_path is None:
        import os
        pod_modes_path = os.path.join(
            os.path.dirname(file_paths[0]), 
            f'pod_modes_{n_modes}.h5'
        )
    

    
    # Apply POD transformation
    pod_data = compute_pod_modes_and_project(
        raw_data, 
        n_modes=n_modes
    )
    
    return pod_data

def reconstruct_cp_from_pod(pod_coefficients, pod_modes, data_mean=None):

    # Reconstruct: Cp = pod_coefficients × pod_modes.T + mean
    reconstructed = pod_coefficients @ pod_modes.T
    
    if data_mean is not None:
        reconstructed += data_mean
    
    return reconstructed


##########################################################################################################################################
# ---------------------------------- case classifations  -----------------------------------------------------------------------------------
##########################################################################################################################################
def extract_aoa_from_case_name(case_name):
    # Try to find pattern like "aoa5", "aoa10", "aoa15"
    match = re.search(r'aoa(\d+)', case_name)
    if match:
        return int(match.group(1))
    
    return 0  # Default for cases without clear AOA in name
        
def extract_amplitude_from_case_name(case_name):
    # --- Pattern: amp10, amp5, etc ---
    match = re.search(r'amp(\d+)', case_name, re.IGNORECASE)
    if match:
        return float(match.group(1))

    # No amplitude found → may be static
    return 0.0

def is_step_case(case_name):
    """Check if case name matches the step_aoaXX_ampXX_rampXXX format"""
    return bool(re.match(r'step_aoa\d+\.\d+_amp\d+\.\d+_ramp\d+\.\d+', case_name))

def classify_case_linearity(case_name, file_path):
    """
    Classify case as linear or nonlinear based on max angle of attack.
    max_AOA = aoa + amp
    Linear: max_AOA <= 10 degrees
    Nonlinear: max_AOA > 10 degrees
    """

    # --- 1. Try extracting from case name ---
    aoa = extract_aoa_from_case_name(case_name)
    amp = extract_amplitude_from_case_name(case_name)

    if aoa is not None and amp is not None:
        max_aoa = abs(aoa + amp)
        return "linear" if max_aoa <= 10 else "nonlinear"

    # --- 2. Otherwise load from HDF5 file ---
    try:
        with h5py.File(file_path, "r") as f:
            if case_name in f:
                grp = f[case_name]

                # Get AoA
                if "mean_alpha" in grp:
                    aoa_data = grp["mean_alpha"][:]
                    aoa = float(np.mean(aoa_data))  # or max/first depending on dataset

                # Get amplitude
                if "alpha_amp" in grp:
                    amp = float(grp["alpha_amp"][()])  # scalar
                else:
                    amp = None

                if aoa is not None and amp is not None:
                    max_aoa = abs(aoa + amp)
                    return "linear" if max_aoa <= 10 else "nonlinear"

    except Exception as e:
        print(f"Warning: could not read {file_path}: {e}")

    # --- 3. If nothing worked ---
    return "unknown"


def is_step_case(case_name):
    """Check if case name matches the step_aoaXX_ampXX_rampXXX format"""
    # This matches the exact step format you want to extend
    return bool(re.match(r'^step_aoa\d+\.\d+_amp\d+\.\d+_ramp\d+\.\d+$', case_name))


def is_sin_case(case_name):

    for pattern in r'.*freq.*': # Any case with "freq" in name
        if re.match(pattern, case_name):
            return True
    return False

def is_ramp_case(case_name):

    for pattern in r'.*ramp.*': # Any case with "freq" in name
        if re.match(pattern, case_name) :
            return True
    return False

def should_extend_case(case_name):
    """
    Determine if a case should be extended.
    Only step cases should be extended, ramp cases should not.
    """
    if is_step_case(case_name):
        return True
    elif is_ramp_case(case_name):
        return False
    else:
        # Default behavior for unknown formats - no extension
        return False
    



############################################################################################################################################
# ---------------------------------- training functions  -----------------------------------------------------------------------------------
############################################################################################################################################
def compute_case_specific_statistics(dataloaders):
    """Compute statistics for each individual case"""
    case_stats = {}
    
    for case_name, loader in dataloaders.items():
        case_cl = []
        case_cd = []
        case_cm = []
        
        for cp_batch, y_batch in loader:
            case_cl.append(y_batch[:, 0])
            case_cd.append(y_batch[:, 1])
            case_cm.append(y_batch[:, 2])
        
        case_cl = torch.cat(case_cl)
        case_cd = torch.cat(case_cd)
        case_cm = torch.cat(case_cm)
        
        case_stats[case_name] = {
            'cl': {'mean': case_cl.mean().item(), 'std': case_cl.std().item()},
            'cd': {'mean': case_cd.mean().item(), 'std': case_cd.std().item()},
            'cm': {'mean': case_cm.mean().item(), 'std': case_cm.std().item()}
        }
    return case_stats


def stability_regularization(A_matrix, weight=1, margin=0.1):
    """
    Encourage stable dynamics with a specified margin (gamma).
    Penalizes eigenvalues with real_part > -margin.
    """
    # Compute real parts of eigenvalues
    eigvals = torch.linalg.eigvals(A_matrix)
    real_parts = eigvals.real
    
    # Penalize eigenvalues that are greater than -margin (i.e., less stable)
    # F.relu(x + margin) is non-zero when x > -margin
    loss = torch.sum(F.relu(real_parts + margin))
    
    return weight * loss


# ------------------------------ general weak formulation function --------------------------------
def weak_formulation_xdot(t, X, X_dot, K=15, mt=15, eta=11):
    device = X.device
    t_np = t.detach().cpu().numpy().flatten()
    
    dt = float(t_np[1] - t_np[0])
    
    # Adjust parameters based on available data and ensure bumps don't start until the data does 
    mt = min(mt, len(t_np) // 2)    
    start_idx = mt // 2
    end_idx = len(t_np) - mt // 2 - 1
            
    tk_idx = np.linspace(start_idx, end_idx, K, dtype=int)
    tk = t_np[tk_idx]
    
    # Create bump functions
    phi_list = []
    phi_dot_list = []
    for k in range(K):
        bump = bump_func(t_np, eta, tk[k], mt)
        phi_list.append(bump)
        bump_derivative = np.gradient(bump, dt)
        phi_dot_list.append(bump_derivative)

    phi = torch.tensor(np.array(phi_list), dtype=torch.float32, device=device)
    phi_dot = torch.tensor(np.array(phi_dot_list), dtype=torch.float32, device=device)
    
    # Integration weights (trapezoidal rule)
    Q = torch.eye(len(t_np), device=device) * dt
    Q[0, 0] = torch.tensor(dt / 2, device=device)
    Q[-1, -1] = torch.tensor(dt / 2, device=device)
    
    # Compute integrals
    phi_Q = phi @ Q
    phi_dot_Q = phi_dot @ Q
    
    
    # Prepare matrices
    LHS = -phi_dot_Q @ X
    RHS = phi_Q @ X_dot
    
    return LHS, RHS

# necessary bump function for above 
def bump_func(t, eta, tk, mt):
    dt = t[1] - t[0]
    a = mt * dt
    denom = 1 - ((t - tk) / a) ** 2
    denom[denom < 0] = 0.0
    base = np.exp(-eta / np.maximum(denom, 1e-10))
    area = np.sum(base) * dt
    Cnorm = 1.0 / area
    return Cnorm * base



def create_decoder_with_alpha_func(model):
    """Create decoder function that expects Z_with_alpha = [Z, alpha]"""
    def decoder_func(Z_with_alpha):
        """Z_with_alpha shape: [latent_dim + 1]"""
        # Split into Z and alpha
        Z = Z_with_alpha[:-1].unsqueeze(0)  # Shape: [1, latent_dim]
        alpha = Z_with_alpha[-1:].unsqueeze(0)  # Shape: [1, 1]
        
        conditioned = torch.cat([Z, alpha], dim=-1)
        output = model.decoder(conditioned)
        return output.squeeze(0)  # Remove batch dimension
    
    return decoder_func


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
    Z_with_alpha = torch.cat([Z, alpha], dim=-1)
    decoder_func = create_decoder_with_alpha_func(model)
    
    jacobian = vmap(jacrev(decoder_func))(Z_with_alpha)
    jacobian_Z = jacobian[:, :, :-1]
    cp_dot = torch.bmm(jacobian_Z, z_dot_sindy.unsqueeze(-1)).squeeze(-1)
    
    return cp_dot


class RK4Layer(torch.nn.Module):
    def __init__(self, sindy_model, dt):
        super().__init__()
        self.sindy_model = sindy_model
        self.dt = dt
        
    def forward(self, z_t, u):
        """RK4 step with control input u"""
        # Single RK4 step
        k1 = self.sindy_model(z_t, u)
        k2 = self.sindy_model(z_t + 0.5*self.dt*k1, u)
        k3 = self.sindy_model(z_t + 0.5*self.dt*k2, u)
        k4 = self.sindy_model(z_t + self.dt*k3, u)
        
        z_next = z_t + (self.dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        return z_next
