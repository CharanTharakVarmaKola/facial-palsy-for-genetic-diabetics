import numpy as np

def compute_symmetry(landmarks_array):
    # Anchor points for similarity transform normalization
    left_eye = landmarks_array[33]
    right_eye = landmarks_array[263]
    io_dist = np.linalg.norm(left_eye - right_eye)
    
    if io_dist < 1e-6:
        io_dist = 1.0
        
    # Project and normalize space (for simplicity of the metric extraction, we'll just divide by IO distance)
    # 17-dimensional vector mappings (dummy pairs representing brow, eyelid, nasal ala, nasolabial fold, oral commissure, lip, cheek)
    pairs = [
        (105, 334), (107, 336), (65, 295), (55, 285),   # Brow
        (159, 386), (145, 374),                         # Eyelid
        (98, 327), (64, 294),                           # Nasal ala
        (205, 425), (212, 432),                         # Nasolabial fold
        (61, 291),                                      # Oral commissure
        (13, 14), (0, 17),                              # Lip midpoints
        (50, 280), (123, 352),                          # Cheek references
        (116, 345), (147, 376)                          # Extra points
    ]
    
    vec = []
    for (l_idx, r_idx) in pairs:
        pt_l = landmarks_array[l_idx]
        pt_r = landmarks_array[r_idx]
        # signed horizontal displacement (assuming midline is somewhat y-axis centered)
        # horizontal
        dx = abs(pt_l[0] - pt_r[0]) / io_dist
        dy = abs(pt_l[1] - pt_r[1]) / io_dist
        vec.append(dx + dy)
        
    symmetry_vector = [float(v) for v in vec[:17]]
    
    # Specific targeted metrics
    # Brow elevation asymmetry
    b_l = landmarks_array[105]
    b_r = landmarks_array[334]
    brow_asym = float(abs(b_l[1] - b_r[1]) / io_dist)
    
    # Nasolabial angle difference
    n_l = landmarks_array[205]
    n_r = landmarks_array[425]
    naso_diff = float(abs(n_l[0] - n_r[0]) / io_dist)
    
    # Oral commissure displacement
    o_l = landmarks_array[61]
    o_r = landmarks_array[291]
    oral_disp = float(abs(o_l[1] - o_r[1]) / io_dist)
    
    # Eye aperture ratio
    e_l_top = landmarks_array[159]
    e_l_bot = landmarks_array[145]
    e_r_top = landmarks_array[386]
    e_r_bot = landmarks_array[374]
    
    left_aperture = np.linalg.norm(e_l_top - e_l_bot)
    right_aperture = np.linalg.norm(e_r_top - e_r_bot)
    
    if right_aperture > 1e-6:
        eye_ratio = float(left_aperture / right_aperture)
    else:
        eye_ratio = 1.0
        
    return {
        "symmetry_vector": symmetry_vector,
        "brow_elevation_asymmetry": brow_asym,
        "nasolabial_angle_difference": naso_diff,
        "oral_commissure_displacement": oral_disp,
        "eye_aperture_ratio": eye_ratio
    }
