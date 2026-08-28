"""
Ellipse Fitting Module
Fits best-fit ellipse to interface data and computes perturbations.
"""

import numpy as np
import pandas as pd
import os
import glob
from scipy.optimize import least_squares


def fit_ellipse_least_squares(x, y, verbose=False):
    """
    Fit an ellipse to points (x, y) using least squares method.
    Minimizes algebraic distance.
    
    Parameters:
    -----------
    x : np.array
        X coordinates of points
    y : np.array
        Y coordinates of points
    verbose : bool
        Print fit information
    
    Returns:
    --------
    ellipse_params : dict
        Dictionary containing:
        - 'center': (x0, y0)
        - 'a': semi-major axis
        - 'b': semi-minor axis
        - 'theta': rotation angle in radians
        - 'area': area of ellipse
        - 'rms_error': RMS fit error
        - 'coefficients': (A, B, C, D, E, F)
    """
    
    # Number of points
    n = len(x)
    
    # Mean center
    x_m = np.mean(x)
    y_m = np.mean(y)
    
    # Normalize coordinates
    x_n = x - x_m
    y_n = y - y_m
    
    # Build design matrix for algebraic ellipse: Ax^2 + Bxy + Cy^2 + Dx + Ey + F = 0
    ones = np.ones(n)
    M = np.column_stack([
        x_n**2,
        x_n * y_n,
        y_n**2,
        x_n,
        y_n,
        ones
    ])
    
    # SVD to find best fit
    U, S, Vt = np.linalg.svd(M)
    v = Vt[-1, :]  # Last row of V^T (eigenvector for smallest eigenvalue)
    
    # Extract coefficients
    A, B, C, D, E, F = v
    
    if verbose:
        print(f"    Algebraic coefficients: A={A:.6f}, B={B:.6f}, C={C:.6f}")
        print(f"                            D={D:.6f}, E={E:.6f}, F={F:.6f}")
    
    # Convert to canonical form
    # Find center
    denom = 4*A*C - B**2
    
    if np.abs(denom) < 1e-10:
        if verbose:
            print("    WARNING: Degenerate conic")
        return None
    
    x0 = (B*E - 2*C*D) / denom
    y0 = (B*D - 2*A*E) / denom
    
    # Center in original coordinates
    x0 += x_m
    y0 += y_m
    
    # Compute F'
    x0_n = x0 - x_m
    y0_n = y0 - y_m
    F_prime = F - D*x0_n - E*y0_n - A*x0_n**2 - B*x0_n*y0_n - C*y0_n**2
    
    # Semi-axes
    trace = A + C
    det = A*C - (B/2)**2
    
    if det <= 0:
        if verbose:
            print("    WARNING: Degenerate conic (not an ellipse)")
        return None
    
    lambda1 = (trace + np.sqrt(trace**2 - 4*det)) / 2
    lambda2 = (trace - np.sqrt(trace**2 - 4*det)) / 2
    
    # Semi-axes
    a_sq = -F_prime / lambda1
    b_sq = -F_prime / lambda2
    
    if a_sq < 0 or b_sq < 0:
        if verbose:
            print("    WARNING: Negative variance (not an ellipse)")
        return None
    
    a = np.sqrt(a_sq)
    b = np.sqrt(b_sq)
    
    # Rotation angle
    if np.abs(B) < 1e-10:
        if A < C:
            theta = 0
        else:
            theta = np.pi / 2
    else:
        theta = 0.5 * np.arctan2(B, A - C)
    
    if verbose:
        print(f"    Center: ({x0:.6f}, {y0:.6f})")
        print(f"    Semi-major axis a: {a:.6f}")
        print(f"    Semi-minor axis b: {b:.6f}")
        print(f"    Rotation angle: {np.degrees(theta):.2f}°")
    
    # Calculate fit error
    x_c = x - x0
    y_c = y - y0
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    
    # Rotate to ellipse frame
    x_rot = cos_t * x_c + sin_t * y_c
    y_rot = -sin_t * x_c + cos_t * y_c
    
    # Algebraic distance
    distances = np.abs((x_rot/a)**2 + (y_rot/b)**2 - 1)
    rms_error = np.sqrt(np.mean(distances**2))
    
    if verbose:
        print(f"    RMS fit error: {rms_error:.6e}")
    
    return {
        'center': (x0, y0),
        'a': a,
        'b': b,
        'theta': theta,
        'area': np.pi * a * b,
        'rms_error': rms_error,
        'coefficients': (A, B, C, D, E, F)
    }


def ellipse_to_polar(theta_array, ellipse_params):
    """
    Express ellipse as r(theta) in polar form.
    
    Parameters:
    -----------
    theta_array : np.array
        Array of angles in radians (from positive x-axis, counterclockwise)
    ellipse_params : dict
        Ellipse parameters from fit_ellipse_least_squares
    
    Returns:
    --------
    r : np.array
        Radial distance as function of theta
    """
    x0, y0 = ellipse_params['center']
    a = ellipse_params['a']
    b = ellipse_params['b']
    phi = ellipse_params['theta']
    
    cos_theta = np.cos(theta_array)
    sin_theta = np.sin(theta_array)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    
    u = cos_phi * cos_theta + sin_phi * sin_theta
    v = -sin_phi * cos_theta + cos_phi * sin_theta
    
    A = (u**2 / (a**2)) + (v**2 / (b**2))
    
    r = 1.0 / np.sqrt(A)
    
    return r


def compute_perturbations(df, ellipse_params):
    """
    Compute perturbations from fitted ellipse.
    
    Parameters:
    -----------
    df : DataFrame
        Interface data with columns: x, y, r, theta, timestep, center_x, center_y
    ellipse_params : dict
        Ellipse parameters from fit_ellipse_least_squares
    
    Returns:
    --------
    perturbations_df : DataFrame
        DataFrame with columns: x, y, r, theta, r_ellipse, perturbation
    """
    if ellipse_params is None:
        return None
    
    # Extract data
    x = df['x'].values
    y = df['y'].values
    r_actual = df['r'].values
    theta_actual = df['theta'].values
    
    # Compute r from fitted ellipse at actual theta values
    r_ellipse = ellipse_to_polar(theta_actual, ellipse_params)
    
    # Compute perturbations
    perturbations = r_actual - r_ellipse
    
    # Create output DataFrame
    perturbations_df = pd.DataFrame({
        'x': x,
        'y': y,
        'r': r_actual,
        'theta': theta_actual,
        'r_ellipse': r_ellipse,
        'perturbation': perturbations
    })
    
    return perturbations_df


def compute_amplitude_statistics(perturbations):
    """
    Compute amplitude statistics on perturbations.
    
    Parameters:
    -----------
    perturbations : np.array
        Array of perturbation values
    
    Returns:
    --------
    stats : dict
        Dictionary with keys: rms, max, mean, std
    """
    if perturbations is None or len(perturbations) == 0:
        return None
    
    stats = {
        'rms': np.sqrt(np.mean(perturbations**2)),
        'max': np.max(np.abs(perturbations)),
        'mean': np.mean(perturbations),
        'std': np.std(perturbations)
    }
    
    return stats


def process_single_timestep(csv_file, verbose=False):
    """
    Process a single interface CSV file and fit ellipse.
    
    Parameters:
    -----------
    csv_file : str
        Path to interface CSV file
    verbose : bool
        Print progress information
    
    Returns:
    --------
    result : dict
        Dictionary containing:
        - 'timestep': timestep index
        - 'ellipse_params': fitted ellipse parameters
        - 'perturbations_df': DataFrame with perturbations
        - 'amplitude_stats': amplitude statistics
        - 'success': whether processing was successful
    """
    
    try:
        # Load data
        df = pd.read_csv(csv_file)
        timestep = df['timestep'].iloc[0]
        
        if verbose:
            print(f"Processing timestep {timestep} ({len(df)} points)...")
        
        # Extract coordinates
        x = df['x'].values
        y = df['y'].values
        
        # Fit ellipse
        ellipse_params = fit_ellipse_least_squares(x, y, verbose=False)
        
        if ellipse_params is None:
            if verbose:
                print(f"  WARNING: Ellipse fit failed for timestep {timestep}")
            return {
                'timestep': timestep,
                'ellipse_params': None,
                'perturbations_df': None,
                'amplitude_stats': None,
                'success': False
            }
        
        # Compute perturbations
        perturbations_df = compute_perturbations(df, ellipse_params)
        
        # Compute amplitude statistics
        amplitude_stats = compute_amplitude_statistics(perturbations_df['perturbation'].values)
        
        if verbose:
            print(f"  ✓ Success")
            print(f"    Center: ({ellipse_params['center'][0]:.6f}, {ellipse_params['center'][1]:.6f})")
            print(f"    a={ellipse_params['a']:.6f}, b={ellipse_params['b']:.6f}")
            print(f"    RMS error: {ellipse_params['rms_error']:.6e}")
            print(f"    Amplitude RMS: {amplitude_stats['rms']:.6e}")
        
        return {
            'timestep': timestep,
            'ellipse_params': ellipse_params,
            'perturbations_df': perturbations_df,
            'amplitude_stats': amplitude_stats,
            'success': True
        }
    
    except Exception as e:
        print(f"  ERROR processing {csv_file}: {str(e)}")
        return {
            'timestep': None,
            'ellipse_params': None,
            'perturbations_df': None,
            'amplitude_stats': None,
            'success': False
        }


def batch_process_interfaces(input_dir, output_dir, pattern='interface_leading_edge_*.csv',
                            track_evolution=False, verbose=True):
    """
    Batch process all interface CSV files in directory.
    
    Parameters:
    -----------
    input_dir : str
        Directory containing interface CSV files
    output_dir : str
        Directory to save output files
    pattern : str
        File pattern to match
    track_evolution : bool
        Whether to track and save parameter evolution
    verbose : bool
        Print progress information
    
    Returns:
    --------
    results : list
        List of result dictionaries from each timestep
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Find input files
    csv_files = sorted(glob.glob(os.path.join(input_dir, pattern)))
    n_files = len(csv_files)
    
    if n_files == 0:
        print(f"ERROR: No files matching '{pattern}' in {input_dir}")
        return []
    
    print(f"Found {n_files} interface files to process")
    
    # Process each timestep
    results = []
    
    for file_idx, csv_file in enumerate(csv_files):
        if verbose:
            print(f"\n[{file_idx+1}/{n_files}] {os.path.basename(csv_file)}")
        
        result = process_single_timestep(csv_file, verbose=verbose)
        results.append(result)
    
    # Save ellipse parameters to summary CSV
    if verbose:
        print(f"\n[{n_files+1}] Saving results...")
    
    _save_ellipse_parameters(results, output_dir)
    _save_perturbations(results, output_dir)
    
    if track_evolution:
        _save_ellipse_evolution(results, output_dir)
    
    print("\n" + "="*60)
    print("BATCH PROCESSING COMPLETE")
    print("="*60)
    print(f"Successful fits: {sum([r['success'] for r in results])}/{n_files}")
    print(f"Output directory: {output_dir}")
    print("="*60 + "\n")
    
    return results


def _save_ellipse_parameters(results, output_dir):
    """Save ellipse parameters to CSV."""
    
    rows = []
    for result in results:
        if result['success']:
            x0, y0 = result['ellipse_params']['center']
            stats = result['amplitude_stats']
            
            rows.append({
                'timestep': result['timestep'],
                'center_x': x0,
                'center_y': y0,
                'semi_major_a': result['ellipse_params']['a'],
                'semi_minor_b': result['ellipse_params']['b'],
                'rotation_theta_rad': result['ellipse_params']['theta'],
                'rotation_theta_deg': np.degrees(result['ellipse_params']['theta']),
                'area': result['ellipse_params']['area'],
                'rms_fit_error': result['ellipse_params']['rms_error'],
                'perturbation_rms': stats['rms'],
                'perturbation_max': stats['max'],
                'perturbation_mean': stats['mean'],
                'perturbation_std': stats['std']
            })
    
    df_params = pd.DataFrame(rows)
    output_file = os.path.join(output_dir, 'ellipse_parameters.csv')
    df_params.to_csv(output_file, index=False)
    print(f"  Saved: {os.path.basename(output_file)}")


def _save_perturbations(results, output_dir):
    """Save perturbations for each timestep."""
    
    for result in results:
        if result['success']:
            timestep = result['timestep']
            df_pert = result['perturbations_df']
            
            output_file = os.path.join(output_dir, f'perturbations_t{timestep:04d}.csv')
            df_pert.to_csv(output_file, index=False)
    
    print(f"  Saved: {sum([r['success'] for r in results])} perturbation files")


def _save_ellipse_evolution(results, output_dir):
    """Save ellipse parameter evolution over time."""
    
    rows = []
    for result in results:
        if result['success']:
            x0, y0 = result['ellipse_params']['center']
            
            rows.append({
                'timestep': result['timestep'],
                'center_x': x0,
                'center_y': y0,
                'semi_major_a': result['ellipse_params']['a'],
                'semi_minor_b': result['ellipse_params']['b'],
                'rotation_theta_rad': result['ellipse_params']['theta'],
                'rotation_theta_deg': np.degrees(result['ellipse_params']['theta']),
                'eccentricity': np.sqrt(1 - (result['ellipse_params']['b']/result['ellipse_params']['a'])**2),
                'area': result['ellipse_params']['area']
            })
    
    df_evo = pd.DataFrame(rows)
    output_file = os.path.join(output_dir, 'ellipse_evolution.csv')
    df_evo.to_csv(output_file, index=False)
    print(f"  Saved: {os.path.basename(output_file)}")