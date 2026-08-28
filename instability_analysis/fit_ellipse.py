"""
Ellipse Fitting Module
Fits best-fit ellipse to (x,y) points and provides conversion to polar form.
"""

import numpy as np
import matplotlib.pyplot as plt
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
        - 'residuals': fit residuals
        - 'fit_error': RMS error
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
    # Rearrange to: A*x^2 + B*x*y + C*y^2 + D*x + E*y + F = 0
    # With constraint that we want coefficient of x^2 to be 1 (or normalize differently)
    
    # Better: use the standard form with constraint
    # Design matrix for: a*x^2 + b*x*y + c*y^2 + d*x + e*y + f = 0
    # We can set f = -1 for numerical stability
    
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
        print(f"  Algebraic coefficients: A={A:.6f}, B={B:.6f}, C={C:.6f}")
        print(f"                          D={D:.6f}, E={E:.6f}, F={F:.6f}")
    
    # Convert to canonical form
    # Find center by solving: 2*A*x0 + B*y0 + D = 0, B*x0 + 2*C*y0 + E = 0
    denom = 4*A*C - B**2
    
    if np.abs(denom) < 1e-10:
        print("Warning: Degenerate conic (not an ellipse)")
        return None
    
    x0 = (B*E - 2*C*D) / denom
    y0 = (B*D - 2*A*E) / denom
    
    # Center in original coordinates
    x0 += x_m
    y0 += y_m
    
    # Compute F' = F - D*x0 - E*y0 - A*x0^2 - B*x0*y0 - C*y0^2
    # (after shifting to center)
    x0_n = x0 - x_m
    y0_n = y0 - y_m
    F_prime = F - D*x0_n - E*y0_n - A*x0_n**2 - B*x0_n*y0_n - C*y0_n**2
    
    # Semi-axes and rotation
    # Eigenvalues of matrix [[A, B/2], [B/2, C]]
    trace = A + C
    det = A*C - (B/2)**2
    
    if det <= 0:
        print("Warning: Degenerate conic (not an ellipse)")
        return None
    
    lambda1 = (trace + np.sqrt(trace**2 - 4*det)) / 2
    lambda2 = (trace - np.sqrt(trace**2 - 4*det)) / 2
    
    # Semi-axes
    a_sq = -F_prime / lambda1
    b_sq = -F_prime / lambda2
    
    if a_sq < 0 or b_sq < 0:
        print("Warning: Negative variance (not an ellipse)")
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
        print(f"  Center: ({x0:.6f}, {y0:.6f})")
        print(f"  Semi-major axis a: {a:.6f}")
        print(f"  Semi-minor axis b: {b:.6f}")
        print(f"  Rotation angle: {np.degrees(theta):.2f}°")
    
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
    fit_error = np.sqrt(np.mean(distances**2))
    
    return {
        'center': (x0, y0),
        'a': a,
        'b': b,
        'theta': theta,
        'area': np.pi * a * b,
        'residuals': distances,
        'fit_error': fit_error,
        'coefficients': (A, B, C, D, E, F)
    }


def ellipse_to_cartesian(theta_array, ellipse_params):
    """
    Convert ellipse in polar form to Cartesian (x, y) points.
    
    Parameters:
    -----------
    theta_array : np.array
        Array of angles in radians
    ellipse_params : dict
        Ellipse parameters from fit_ellipse_least_squares
    
    Returns:
    --------
    x : np.array
        X coordinates
    y : np.array
        Y coordinates
    """
    x0, y0 = ellipse_params['center']
    a = ellipse_params['a']
    b = ellipse_params['b']
    theta = ellipse_params['theta']
    
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    
    # Parametric form in ellipse frame: x' = a*cos(t), y' = b*sin(t)
    x_ell = a * np.cos(theta_array)
    y_ell = b * np.sin(theta_array)
    
    # Rotate back to original frame
    x = x0 + cos_t * x_ell - sin_t * y_ell
    y = y0 + sin_t * x_ell + cos_t * y_ell
    
    return x, y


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
    phi = ellipse_params['theta']  # Rotation angle of ellipse
    
    # Ellipse equation: ((x-x0)*cos(phi) + (y-y0)*sin(phi))^2 / a^2 
    #                 + (-(x-x0)*sin(phi) + (y-y0)*cos(phi))^2 / b^2 = 1
    # In polar: x = r*cos(theta) + x0, y = r*sin(theta) + y0
    # Substitute and solve for r(theta)
    
    cos_theta = np.cos(theta_array)
    sin_theta = np.sin(theta_array)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    
    # Coefficients for: A*r^2 + B*r + C = 0
    # where x_rel = r*cos(theta), y_rel = r*sin(theta)
    
    u = cos_phi * cos_theta + sin_phi * sin_theta  # coefficient with a^2
    v = -sin_phi * cos_theta + cos_phi * sin_theta  # coefficient with b^2
    
    A = (u**2 / (a**2)) + (v**2 / (b**2))
    
    r = 1.0 / np.sqrt(A)  # For point on ellipse
    
    return r


def plot_ellipse_fit(x, y, ellipse_params, savefig=None):
    """
    Plot the original points and fitted ellipse.
    
    Parameters:
    -----------
    x, y : np.array
        Original data points
    ellipse_params : dict
        Ellipse parameters
    savefig : str, optional
        Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left plot: ellipse fit in Cartesian
    ax1.scatter(x, y, alpha=0.5, s=20, label='Data points')
    
    theta_plot = np.linspace(0, 2*np.pi, 500)
    x_ell, y_ell = ellipse_to_cartesian(theta_plot, ellipse_params)
    ax1.plot(x_ell, y_ell, 'r-', linewidth=2, label='Fitted ellipse')
    
    x0, y0 = ellipse_params['center']
    ax1.plot(x0, y0, 'r+', markersize=15, markeredgewidth=2, label='Center')
    
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('Ellipse Fit (Cartesian)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.axis('equal')
    
    # Right plot: radial deviation
    x_c = x - x0
    y_c = y - y0
    r_actual = np.sqrt(x_c**2 + y_c**2)
    theta_actual = np.arctan2(y_c, x_c)
    
    r_ell = ellipse_to_polar(theta_actual, ellipse_params)
    
    ax2.scatter(np.degrees(theta_actual), r_actual - r_ell, alpha=0.5, s=20)
    ax2.axhline(0, color='r', linestyle='--', linewidth=2)
    ax2.set_xlabel('θ (degrees)')
    ax2.set_ylabel('Radial deviation (r_actual - r_ellipse)')
    ax2.set_title('Deviations from Fitted Ellipse')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if savefig:
        plt.savefig(savefig, dpi=300)
    plt.show()


def print_ellipse_summary(ellipse_params):
    """
    Print summary of ellipse fit results.
    
    Parameters:
    -----------
    ellipse_params : dict
        Ellipse parameters
    """
    print("\n" + "="*60)
    print("ELLIPSE FIT RESULTS")
    print("="*60)
    
    x0, y0 = ellipse_params['center']
    print(f"Center: ({x0:.6f}, {y0:.6f})")
    print(f"Semi-major axis a: {ellipse_params['a']:.6f}")
    print(f"Semi-minor axis b: {ellipse_params['b']:.6f}")
    print(f"Eccentricity: {np.sqrt(1 - (ellipse_params['b']/ellipse_params['a'])**2):.6f}")
    print(f"Rotation angle: {np.degrees(ellipse_params['theta']):.2f}°")
    print(f"Area: {ellipse_params['area']:.6f}")
    print(f"RMS fit error: {ellipse_params['fit_error']:.6e}")
    print("="*60 + "\n")