"""
Interface Extraction Module
Efficient extraction of leading-edge interface from large CSV files.
Designed for 12M+ line files with minimal memory footprint.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def extract_interface_from_df(df, vf_threshold=0.5, vf_column='alpha.water'):
    """
    Extract interface location from volume fraction field.
    Efficient for large DataFrames.
    
    Parameters:
    -----------
    df : DataFrame
        Data containing x, y, and volume_fraction columns (pre-filtered)
    vf_threshold : float
        Volume fraction threshold for interface (default: 0.5)
    vf_column : str
        Name of volume fraction column
    
    Returns:
    --------
    x_int : np.array
        X coordinates of interface points
    y_int : np.array
        Y coordinates of interface points
    """
    interface_points = []
    
    # Group by x to find crossings at each x location
    x_unique = np.sort(df['cellCenterCoords:0'].unique())
    
    for x_val in x_unique:
        x_slice = df[df['cellCenterCoords:0'] == x_val].sort_values('cellCenterCoords:1')
        vf = x_slice[vf_column].values
        y_vals = x_slice['cellCenterCoords:1'].values
        
        # Find zero crossings (where vf crosses threshold)
        crossings = np.where(np.diff(np.sign(vf - vf_threshold)))[0]
        
        if len(crossings) > 0:
            for crossing_idx in crossings:
                y1, y2 = y_vals[crossing_idx], y_vals[crossing_idx + 1]
                vf1, vf2 = vf[crossing_idx], vf[crossing_idx + 1]
                
                # Linear interpolation
                y_interp = y1 + (vf_threshold - vf1) * (y2 - y1) / (vf2 - vf1)
                interface_points.append((x_val, y_interp))
    
    if interface_points:
        x_int = np.array([p[0] for p in interface_points])
        y_int = np.array([p[1] for p in interface_points])
        return x_int, y_int
    else:
        return np.array([]), np.array([])


def find_largest_connected_interface(x_int, y_int, distance_threshold=8e-6):
    """
    Find the largest connected component of interface points.
    Filters out smaller shed droplets.
    
    Parameters:
    -----------
    x_int : np.array
        X coordinates of all interface points
    y_int : np.array
        Y coordinates of all interface points
    distance_threshold : float
        Maximum distance to consider points as connected (default: 2.0)
    
    Returns:
    --------
    x_primary : np.array
        X coordinates of primary droplet interface
    y_primary : np.array
        Y coordinates of primary droplet interface
    n_filtered : int
        Number of points filtered out
    """
    if len(x_int) == 0:
        return np.array([]), np.array([]), 0
    
    # Stack coordinates
    points = np.column_stack([x_int, y_int])
    n_points = len(points)
    
    # Build adjacency: which points are connected?
    visited = np.zeros(n_points, dtype=bool)
    clusters = []
    
    for i in range(n_points):
        if visited[i]:
            continue
        
        # BFS to find connected component
        cluster = [i]
        visited[i] = True
        queue = [i]
        
        while queue:
            current = queue.pop(0)
            current_point = points[current]
            
            # Find all unvisited points close to current point
            for j in range(n_points):
                if not visited[j]:
                    distance = np.linalg.norm(points[j] - current_point)
                    if distance <= distance_threshold:
                        visited[j] = True
                        cluster.append(j)
                        queue.append(j)
        
        clusters.append(cluster)
    
    # Find largest cluster
    if len(clusters) == 0:
        return np.array([]), np.array([]), len(x_int)
    
    largest_cluster_idx = np.argmax([len(c) for c in clusters])
    largest_cluster = clusters[largest_cluster_idx]
    
    # Extract points from largest cluster
    x_primary = x_int[largest_cluster]
    y_primary = y_int[largest_cluster]
    n_filtered = len(x_int) - len(x_primary)
    
    return x_primary, y_primary, n_filtered

def extract_leading_edge(x_primary, y_primary, flow_direction='+x',
                        theta_min_deg=105, theta_max_deg=180):
    """
    Extract only the leading (windward) edge of the primary droplet.
    Keeps points within specified angular range from center of mass.
    Theta is measured from positive x-axis, counterclockwise positive.
    
    Parameters:
    -----------
    x_primary : np.array
        X coordinates of primary droplet interface
    y_primary : np.array
        Y coordinates of primary droplet interface
    flow_direction : str
        Direction of flow (informational, not used in this version)
    theta_min_deg : float
        Minimum angle in degrees (default: 105)
    theta_max_deg : float
        Maximum angle in degrees (default: 180)
    
    Returns:
    --------
    x_leading : np.array
        X coordinates of leading edge
    y_leading : np.array
        Y coordinates of leading edge
    
    Example:
    --------
    # Keep points between 105° and 180° (upper left quadrant)
    x_leading, y_leading = extract_leading_edge(x_primary, y_primary,
                                               theta_min_deg=105,
                                               theta_max_deg=180)
    """
    if len(x_primary) == 0:
        return np.array([]), np.array([])
    
    # Find droplet center
    center_x = np.mean(x_primary)
    center_y = 0 #np.mean(y_primary)
    
    # Convert to polar coordinates centered on droplet
    # theta = arctan2(dy, dx) gives angle from positive x-axis
    # positive theta is counterclockwise
    dx = x_primary - center_x
    dy = y_primary - center_y
    theta_rad = np.arctan2(dy, dx)
    theta_deg = np.degrees(theta_rad)  # Convert to degrees
    
    # Create mask for points within angular range
    # Assumes theta_min < theta_max (no wrapping around ±180)
    mask = (theta_deg >= theta_min_deg) & (theta_deg <= theta_max_deg)
    
    x_leading = x_primary[mask]
    y_leading = y_primary[mask]
    
    return x_leading, y_leading


def calculate_droplet_centroid(x_int, y_int):
    """
    Calculate centroid of interface.
    
    Parameters:
    -----------
    x_int : np.array
        X coordinates of interface
    y_int : np.array
        Y coordinates of interface
    
    Returns:
    --------
    center_x : float
        X coordinate of centroid
    center_y : float
        Y coordinate of centroid
    """
    if len(x_int) == 0:
        return np.nan, np.nan
    return np.mean(x_int), 0


def convert_to_polar(x_int, y_int, center_x, center_y):
    """
    Convert interface points to polar coordinates.
    
    Parameters:
    -----------
    x_int : np.array
        X coordinates
    y_int : np.array
        Y coordinates
    center_x : float
        Center X coordinate
    center_y : float
        Center Y coordinate
    
    Returns:
    --------
    r : np.array
        Radial distance
    theta : np.array
        Angle in radians
    """
    dx = x_int - center_x
    dy = y_int - center_y
    r = np.sqrt(dx**2 + dy**2)
    theta = np.arctan2(dy, dx)
    return r, theta