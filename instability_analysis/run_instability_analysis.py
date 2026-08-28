"""
Instability Analysis Runner
Analyzes extracted leading-edge interface data to determine growth rates
and wavelengths characteristic of KH/RT instabilities.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from instability_analysis import (
    load_interface_data,
    fit_baseline_curve,
    extract_amplitude_evolution,
    fit_growth_rate,
    plot_amplitude_evolution,
    analyze_wavelength,
    plot_wavelength_analysis,
    plot_baseline_and_perturbation,
    plot_interface_evolution,
    print_analysis_summary
)


def main():
    """Main instability analysis workflow"""
    
    # ========== CONFIGURATION ==========
    caseHome = '/projectnb/aeracous/REBECCA/DOD_CAVSYM/'
    caseName = 'U267_D2_B1'

    interface_dir = caseHome+caseName+'postProcessing/interface_data'  # Directory with extracted interface CSVs
    interface_pattern = 'interface_leading_edge_*.csv'
    output_dir = caseHome+caseName+'postProcessing/instability_analysis_results'
    
    # BASELINE FITTING
    baseline_timestep_count = 3  # Use first N timesteps for baseline
    coordinate_system = 'cartesian'  # 'cartesian' or 'polar'
    poly_degree = 3  # Polynomial degree for baseline fit
    
    # GROWTH RATE ANALYSIS
    regime_fraction = 0.5  # Only fit up to 50% of max amplitude for linear regime
    amplitude_method = 'rms'  # 'rms' or 'max'
    
    # RAYLEIGH-TAYLOR THEORY COMPARISON
    g_eff = 1.0  # Effective gravitational acceleration (adjust if needed)
    
    # ========== CREATE OUTPUT DIRECTORY ==========
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # ========== 1. LOAD INTERFACE DATA ==========
    print("\n" + "="*60)
    print("LOADING INTERFACE DATA")
    print("="*60)
    
    timesteps, interfaces = load_interface_data(interface_dir, interface_pattern)
    
    if len(timesteps) == 0:
        print(f"ERROR: No interface files found in {interface_dir}")
        print(f"Make sure you've run interface extraction first!")
        return
    
    print(f"\nLoaded {len(timesteps)} timesteps")
    print(f"Timestep range: {timesteps[0]} to {timesteps[-1]}")
    
    # ========== 2. FIT BASELINE CURVE ==========
    print("\n" + "="*60)
    print(f"FITTING BASELINE CURVE ({coordinate_system})")
    print("="*60)
    
    # Combine early timesteps for robust baseline
    x_baseline_all = np.array([])
    y_baseline_all = np.array([])
    r_baseline_all = np.array([])
    theta_baseline_all = np.array([])
    
    n_baseline_steps = min(baseline_timestep_count, len(timesteps))
    
    for idx in range(n_baseline_steps):
        t = timesteps[idx]
        if t in interfaces:
            df = interfaces[t]
            x_baseline_all = np.concatenate([x_baseline_all, df['x'].values])
            y_baseline_all = np.concatenate([y_baseline_all, df['y'].values])
            r_baseline_all = np.concatenate([r_baseline_all, df['r'].values])
            theta_baseline_all = np.concatenate([theta_baseline_all, df['theta'].values])
            print(f"  Using timestep {t} for baseline ({len(df)} points)")
    
    baseline_fit = fit_baseline_curve(
        x_baseline_all, y_baseline_all, r_baseline_all, theta_baseline_all,
        coordinate_system=coordinate_system, poly_degree=poly_degree
    )
    print(f"Baseline fit complete ({len(x_baseline_all)} total points)")
    
    # ========== 3. PLOT BASELINE & PERTURBATIONS ==========
    print("\n[3] Plotting baseline and perturbations...")
    plot_baseline_and_perturbation(
        0, len(timesteps)-1, timesteps, interfaces, baseline_fit,
        coordinate_system=coordinate_system,
        savefig=os.path.join(output_dir, 'baseline_and_perturbations.png')
    )
    
    # ========== 4. CALCULATE AMPLITUDE EVOLUTION ==========
    print("\n" + "="*60)
    print("CALCULATING AMPLITUDE EVOLUTION")
    print("="*60)
    
    times, amplitudes = extract_amplitude_evolution(
        timesteps, interfaces, baseline_fit,
        coordinate_system=coordinate_system, method=amplitude_method
    )
    
    print(f"Amplitude range: {np.nanmin(amplitudes):.6e} to {np.nanmax(amplitudes):.6e}")
    
    # ========== 5. FIT GROWTH RATE ==========
    print("\n" + "="*60)
    print("FITTING GROWTH RATE")
    print("="*60)
    
    gamma_measured, amp0, time_linear, amp_linear = fit_growth_rate(
        times, amplitudes, regime_fraction=regime_fraction
    )
    
    print(f"Initial amplitude: {amp0:.6e}")
    print(f"Measured growth rate γ = {gamma_measured:.6f}")
    print(f"Linear regime: {len(time_linear)} timesteps")
    if len(time_linear) > 0:
        print(f"Regime covers timesteps {time_linear[0]:.0f} to {time_linear[-1]:.0f}")
    
    # ========== 6. PLOT AMPLITUDE EVOLUTION ==========
    print("\n[6] Plotting amplitude evolution...")
    plot_amplitude_evolution(
        times, amplitudes, gamma_measured, amp0,
        title='Detrended Leading-Edge Instability Growth Rate',
        savefig=os.path.join(output_dir, 'amplitude_evolution.png')
    )
    
    # ========== 7. WAVELENGTH ANALYSIS ==========
    print("\n" + "="*60)
    print("ANALYZING WAVELENGTH")
    print("="*60)
    
    wavelength_early = None
    wavelength_late = None
    
    # Early timestep
    t_early = timesteps[len(timesteps)//4]
    if t_early in interfaces:
        df_early = interfaces[t_early]
        x_int = df_early['x'].values
        y_int = df_early['y'].values
        
        if coordinate_system == 'cartesian':
            _, _, _, _, wavelength_early = analyze_wavelength(x_int, y_int)
        elif coordinate_system == 'polar':
            r_int = df_early['r'].values
            theta_int = df_early['theta'].values
            _, _, _, _, wavelength_early = analyze_wavelength(theta_int, r_int)
        
        print(f"Wavelength (early, t={t_early}): {wavelength_early:.6f}")
    
    # Late timestep
    t_late = timesteps[-1]
    if t_late in interfaces:
        df_late = interfaces[t_late]
        x_int = df_late['x'].values
        y_int = df_late['y'].values
        
        if coordinate_system == 'cartesian':
            _, _, _, _, wavelength_late = analyze_wavelength(x_int, y_int)
        elif coordinate_system == 'polar':
            r_int = df_late['r'].values
            theta_int = df_late['theta'].values
            _, _, _, _, wavelength_late = analyze_wavelength(theta_int, r_int)
        
        print(f"Wavelength (late, t={t_late}): {wavelength_late:.6f}")
    
    # ========== 8. PLOT WAVELENGTH ANALYSIS ==========
    print("\n[8] Plotting wavelength analysis...")
    plot_wavelength_analysis(
        timesteps, interfaces,
        indices_to_plot=[len(timesteps)//4, len(timesteps)-1],
        savefig=os.path.join(output_dir, 'wavelength_analysis.png')
    )
    
    # ========== 9. PLOT INTERFACE EVOLUTION ==========
    print("\n[9] Plotting interface evolution...")
    plot_interface_evolution(
        timesteps, interfaces, step=None,
        savefig=os.path.join(output_dir, 'interface_evolution.png')
    )
    
    # ========== 10. RAYLEIGH-TAYLOR THEORY COMPARISON ==========
    print("\n" + "="*60)
    print("RAYLEIGH-TAYLOR THEORY COMPARISON")
    print("="*60)
    
    gamma_RT_theory = None
    atwood = None
    
    if wavelength_late is not None and wavelength_late != np.inf and not np.isnan(wavelength_late):
        # Estimate Atwood number from interface shape
        # For a simple droplet, we can estimate from density contrast if available
        # For now, use a placeholder value
        # In a real application, you would read this from your simulation data
        
        # Example: estimate from interface curvature
        # atwood = 0.5  # Placeholder - adjust based on your simulation
        
        # If you want to compare to theory, you need the actual Atwood number
        # This requires reading from your simulation data
        
        # Calculate theoretical growth rate assuming Atwood number
        # γ_theory = sqrt(A * g_eff * k)
        # where k = 2π/λ
        
        k_dominant = 2*np.pi / wavelength_late
        
        print(f"Dominant wavelength: {wavelength_late:.6f}")
        print(f"Wave number k: {k_dominant:.6f}")
        
        # For Rayleigh-Taylor: γ = sqrt(A*g*k)
        # You need to provide Atwood number
        print("\nTo compare with Rayleigh-Taylor theory:")
        print(f"  Need Atwood number A (density contrast)")
        print(f"  Formula: γ = sqrt(A * g_eff * k)")
        print(f"  With g_eff = {g_eff}, k = {k_dominant:.6f}")
        print(f"  γ_theory = sqrt(A * {g_eff} * {k_dominant:.6f})")
    else:
        print("Could not determine dominant wavelength for theory comparison")
    
    # ========== 11. PRINT SUMMARY ==========
    print("\n" + "="*60)
    print("ANALYSIS SUMMARY")
    print("="*60)
    
    print_analysis_summary(
        gamma_measured,
        gamma_RT_theory=gamma_RT_theory,
        atwood=atwood,
        wavelength=wavelength_late,
        coordinate_system=coordinate_system
    )
    
    # ========== 12. SAVE RESULTS TO TEXT FILE ==========
    print("[12] Saving results summary...")
    
    results_file = os.path.join(output_dir, 'analysis_results.txt')
    with open(results_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("INSTABILITY WAVE ANALYSIS - RESULTS\n")
        f.write("="*60 + "\n\n")
        
        f.write("CONFIGURATION\n")
        f.write("-"*60 + "\n")
        f.write(f"Interface directory: {interface_dir}\n")
        f.write(f"Output directory: {output_dir}\n")
        f.write(f"Coordinate system: {coordinate_system}\n")
        f.write(f"Baseline polynomial degree: {poly_degree}\n")
        f.write(f"Number of baseline timesteps: {n_baseline_steps}\n")
        f.write(f"Linear regime fraction: {regime_fraction}\n")
        f.write(f"Amplitude method: {amplitude_method}\n")
        f.write(f"Effective g: {g_eff}\n\n")
        
        f.write("TIMESTEP INFORMATION\n")
        f.write("-"*60 + "\n")
        f.write(f"Total timesteps analyzed: {len(timesteps)}\n")
        f.write(f"Timestep range: {timesteps[0]} to {timesteps[-1]}\n\n")
        
        f.write("GROWTH RATE ANALYSIS\n")
        f.write("-"*60 + "\n")
        f.write(f"Initial amplitude: {amp0:.6e}\n")
        f.write(f"Measured growth rate γ: {gamma_measured:.6f}\n")
        f.write(f"Linear regime timesteps: {len(time_linear)}\n")
        if len(time_linear) > 0:
            f.write(f"Linear regime range: {time_linear[0]:.0f} to {time_linear[-1]:.0f}\n")
        f.write(f"Amplitude range: {np.nanmin(amplitudes):.6e} to {np.nanmax(amplitudes):.6e}\n\n")
        
        f.write("WAVELENGTH ANALYSIS\n")
        f.write("-"*60 + "\n")
        if wavelength_early is not None and not np.isnan(wavelength_early):
            f.write(f"Dominant wavelength (early, t={t_early}): {wavelength_early:.6f}\n")
        if wavelength_late is not None and not np.isnan(wavelength_late):
            f.write(f"Dominant wavelength (late, t={t_late}): {wavelength_late:.6f}\n")
            k_dominant = 2*np.pi / wavelength_late
            f.write(f"Wave number k: {k_dominant:.6f}\n\n")
            
            f.write("RAYLEIGH-TAYLOR THEORY\n")
            f.write("-"*60 + "\n")
            f.write("Formula: γ_theory = sqrt(A * g_eff * k)\n")
            f.write(f"where A = Atwood number, g_eff = {g_eff}, k = {k_dominant:.6f}\n")
            f.write("Note: Provide Atwood number (density contrast) for complete comparison\n\n")
        
        f.write("OUTPUT FILES\n")
        f.write("-"*60 + "\n")
        f.write("amplitude_evolution.png - Growth rate vs time\n")
        f.write("wavelength_analysis.png - Power spectrum analysis\n")
        f.write("baseline_and_perturbations.png - Detrended interface analysis\n")
        f.write("interface_evolution.png - Interface shape evolution\n")
        f.write("analysis_results.txt - This file\n")
        f.write("="*60 + "\n")
    
    print(f"Results saved to: {results_file}")
    
    # ========== 13. PRINT FILE SUMMARY ==========
    print("\n" + "="*60)
    print("OUTPUT FILES CREATED")
    print("="*60)
    print(f"\nIn directory: {output_dir}/\n")
    print("  ✓ amplitude_evolution.png")
    print("    → Shows exponential growth rate fit")
    print("    → Growth rate γ = {:.6f}".format(gamma_measured))
    print("\n  ✓ wavelength_analysis.png")
    print("    → Power spectrum and dominant wavelength")
    if wavelength_late is not None:
        print("    → Wavelength λ = {:.6f}".format(wavelength_late))
    print("\n  ✓ baseline_and_perturbations.png")
    print("    → Detrended perturbations on leading edge")
    print("\n  ✓ interface_evolution.png")
    print("    → Interface shape over time")
    print("\n  ✓ analysis_results.txt")
    print("    → Summary of all results and parameters")
    print("\n" + "="*60)
    
    print("\n✓ Instability analysis complete!")
    
    return {
        'timesteps': timesteps,
        'gamma_measured': gamma_measured,
        'wavelength_late': wavelength_late,
        'amp0': amp0,
        'amplitudes': amplitudes,
        'times': times
    }


if __name__ == "__main__":
    results = main()