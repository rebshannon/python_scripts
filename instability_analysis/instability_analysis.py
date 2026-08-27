

# get interface position
def extract_interface(df, vf_threshold=0.5, direction='y'):
    """
    Extract interface location from volume fraction
    Returns: average interface position at each x
    """
    # Find points where volume fraction crosses threshold
    interface_points = []
    
    # get list of all x-values
    x_unique = np.sort(df['cellCenterCoords:0'].unique())
    
    for x_val in x_unique:
        # loop over each x value and get the alpha and y values (one row at a time)
        x_slice = df[df['cellCenterCoords:0'] == x_val].sort_values('cellCenterCoords:1')
        vf = x_slice['alpha.water'].values
        y_vals = x_slice['cellCenterCoords:1'].values
        
        # Find zero crossings (where vf crosses 0.5)
        crossings = np.where(np.diff(np.sign(vf - vf_threshold)))[0]
        
        if len(crossings) > 0:
            # Interpolate to find exact crossing
            for crossing_idx in crossings:
                y1, y2 = y_vals[crossing_idx], y_vals[crossing_idx + 1]
                vf1, vf2 = vf[crossing_idx], vf[crossing_idx + 1]
                
                # Linear interpolation
                y_interp = y1 + (vf_threshold - vf1) * (y2 - y1) / (vf2 - vf1)
                interface_points.append((x_val, y_interp))
    
    if interface_points:
        interface_x = np.array([p[0] for p in interface_points])
        interface_y = np.array([p[1] for p in interface_points])
        return interface_x, interface_y
    else:
        return None, None