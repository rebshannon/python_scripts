"""
Interface Extraction Runner
Reads large CSV files, extracts leading-edge interface,
writes results to output CSV files for instability analysis.
Memory-efficient for 12M+ line files.
"""

import numpy as np
import pandas as pd
import glob
import os
import re
from pathlib import Path
from extract_interface import (
    extract_interface_from_df,
    find_largest_connected_interface,
    extract_leading_edge,
    calculate_droplet_centroid,
    convert_to_polar
)


def extract_and_save_interface(csv_file, output_dir,timestep,
                               vf_threshold=0.5, vf_column='alpha.water',
                               flow_direction='+x', distance_threshold=8e-6,
                               verbose=True,theta_min_deg=105,theta_max_deg=180):
    """
    Extract interface from single CSV file and save to output file.
    Reads only necessary columns to minimize memory usage.
    
    Parameters:
    -----------
    csv_file : str
        Path to input CSV file
    output_dir : str
        Directory to save output interface CSV
    vf_threshold : float
        Volume fraction threshold
    vf_column : str
        Name of volume fraction column
    flow_direction : str
        Direction of flow: '+x', '-x', '+y', '-y'
    distance_threshold : float
        Distance threshold for connected component analysis
    verbose : bool
        Print progress information
    
    Returns:
    --------
    success : bool
        Whether extraction was successful
    n_interface_points : int
        Number of interface points found
    n_leading_edge_points : int
        Number of leading edge points
    """
    if verbose:
        print(f"\n[{timestep}] Processing: {os.path.basename(csv_file)}")
    
    try:
        # Read only needed columns to save memory
        df = pd.read_csv(csv_file, usecols=['cellCenterCoords:0', 'cellCenterCoords:1', vf_column])
        
        if verbose:
            print(f"  Loaded {len(df)} data points")
        
        # Extract interface points
        x_int_all, y_int_all = extract_interface_from_df(df, vf_threshold, vf_column)
        
        if len(x_int_all) == 0:
            if verbose:
                print(f"  WARNING: No interface found!")
            return False, 0, 0
        
        if verbose:
            print(f"  Found {len(x_int_all)} interface points")
        
        # Find primary droplet (largest connected component)
        x_primary, y_primary, n_filtered = find_largest_connected_interface(
            x_int_all, y_int_all, distance_threshold
        )

        #x_primary,y_primary = x_int_all,y_int_all
        #n_filtered = 0
        
        if n_filtered > 0 and verbose:
            print(f"  Filtered out {n_filtered} secondary droplet points")
        
        # Extract leading edge only
        x_leading, y_leading = extract_leading_edge(
             x_primary, y_primary, 
             flow_direction=flow_direction,
             theta_min_deg=theta_min_deg,
             theta_max_deg=theta_max_deg
         )
        #x_leading, y_leading = x_primary, y_primary
        
        if len(x_leading) == 0:
            if verbose:
                print(f"  WARNING: No leading edge points found!")
            return False, len(x_primary), 0
        
        if verbose:
            print(f"  Extracted {len(x_leading)} leading edge points")
        
        # Calculate centroid and polar coordinates
        center_x, center_y = calculate_droplet_centroid(x_primary, y_primary)
        r_leading, theta_leading = convert_to_polar(x_leading, y_leading, center_x, center_y)
        
        # Create output DataFrame
        output_df = pd.DataFrame({
            'x': x_leading,
            'y': y_leading,
            'r': r_leading,
            'theta': theta_leading,
            'timestep': timestep,
            'center_x': center_x,
            'center_y': center_y
        })
        
        # Save to CSV
        output_file = os.path.join(output_dir, f'interface_leading_edge_t{timestep:04d}.csv')
        output_df.to_csv(output_file, index=False)
        
        if verbose:
            print(f"  Saved to: {os.path.basename(output_file)}")
        
        return True, len(x_primary), len(x_leading)
    
    except Exception as e:
        print(f"  ERROR: {str(e)}")
        return False, 0, 0


def main():
    """Main interface extraction workflow"""
    
    # ========== CONFIGURATION ==========
    input_pattern = 'cellCenterData_*.csv'  # Pattern for input CSV files
    output_dir = 'interface_data'  # Directory for output interface CSVs
    vf_threshold = 0.5
    vf_column = 'alpha.water'
    flow_direction = '+x'  # Direction of flow
    distance_threshold = 75e-6  # Distance threshold for connected components
    theta_min_deg = 105  # Minimum angle (degrees from positive x-axis)
    theta_max_deg = 180  # Maximum angle (degrees from positive x-axis)

    caseHome = '/projectnb/aeracous/REBECCA/DOD_CAVSYM/'
    caseName = 'U267_D2_B3'
    postProc = '/postProcessing/pvData/'

    full_in = caseHome+caseName+postProc+input_pattern
    full_out = caseHome+caseName+'/postProcessing/'+output_dir

    # ========== CREATE OUTPUT DIRECTORY ==========
    os.makedirs(full_out, exist_ok=True)
    print(f"Output directory: {full_out}")
    
    # ========== FIND INPUT FILES ==========
    csv_files = sorted(glob.glob(full_in))
    n_files = len(csv_files)
    
    if n_files == 0:
        print(f"ERROR: No files matching pattern '{full_in}'")
        return
    
    print(f"Found {n_files} timestep files to process")
    print(f"Flow direction: {flow_direction}")
    
    # ========== EXTRACT INTERFACES ==========
    print("\n" + "="*60)
    print("INTERFACE EXTRACTION")
    print("="*60)
    
    statistics = {
        'total_files': n_files,
        'successful': 0,
        'failed': 0,
        'skipped': 0,
        'total_interface_points': 0,
        'total_leading_edge_points': 0
    }
    
    for csv_file in csv_files:
        timestep = int(re.split(r'[_,.]+',csv_file)[-2])
        if timestep > 220:
            statistics['skipped'] += 1
            continue

        success, n_int, n_leading = extract_and_save_interface(
            csv_file, full_out,
            vf_threshold=vf_threshold,
            vf_column=vf_column,
            flow_direction=flow_direction,
            distance_threshold=distance_threshold,
            theta_max_deg=theta_max_deg,
            theta_min_deg=theta_min_deg,
            timestep=timestep,
            verbose=True
        )
        
        if success:
            statistics['successful'] += 1
            statistics['total_interface_points'] += n_int
            statistics['total_leading_edge_points'] += n_leading
        else:
            statistics['failed'] += 1
    
    # ========== PRINT SUMMARY ==========
    print("\n" + "="*60)
    print("EXTRACTION SUMMARY")
    print("="*60)
    print(f"Successful extractions: {statistics['successful']}/{n_files}")
    print(f"Failed extractions: {statistics['failed']}/{n_files}")
    print(f"Skipped extractions: {statistics['skipped']}/{n_files}")
    print(f"Total interface points (all timesteps): {statistics['total_interface_points']}")
    print(f"Total leading edge points (all timesteps): {statistics['total_leading_edge_points']}")
    print(f"Avg leading edge points/timestep: {statistics['total_leading_edge_points']/max(statistics['successful'], 1):.0f}")
    print("="*60)
    
    print(f"\n✓ Interface extraction complete!")
    print(f"Output saved to: {output_dir}/")


if __name__ == "__main__":
    main()