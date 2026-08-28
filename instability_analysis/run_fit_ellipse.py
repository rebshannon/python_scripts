"""
Ellipse Fitting Runner
Fits ellipses to interface data and computes perturbations.
"""

from ellipse_fitting import batch_process_interfaces


def main():
    """Main ellipse fitting workflow"""
    
    # ========== CONFIGURATION ==========
    input_dir = 'interface_data'  # Directory containing interface_leading_edge_*.csv files
    output_dir = 'ellipse_data'  # Directory for output files
    pattern = 'interface_leading_edge_*.csv'  # File pattern
    
    # FEATURES
    track_evolution = True  # Track and save parameter evolution over time
    
    # ========== BATCH PROCESS ==========
    print("\n" + "="*60)
    print("ELLIPSE FITTING - BATCH PROCESSING")
    print("="*60)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Track evolution: {track_evolution}")
    print("="*60 + "\n")
    
    results = batch_process_interfaces(
        input_dir=input_dir,
        output_dir=output_dir,
        pattern=pattern,
        track_evolution=track_evolution,
        verbose=True
    )
    
    # ========== SUMMARY ==========
    print("OUTPUT FILES CREATED:")
    print("  ellipse_parameters.csv")
    print("    → Ellipse fit parameters and amplitude statistics for each timestep")
    print("\n  perturbations_t####.csv (multiple files)")
    print("    → Columns: x, y, r, theta, r_ellipse, perturbation")
    print("    → One file per timestep with actual vs fitted interface data")
    
    if track_evolution:
        print("\n  ellipse_evolution.csv")
        print("    → Time series of ellipse parameters (center, axes, rotation, eccentricity)")
    
    print("\n✓ Processing complete!\n")


if __name__ == "__main__":
    main()