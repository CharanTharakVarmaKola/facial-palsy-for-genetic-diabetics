import numpy as np

def compute_symmetry(landmarks_array):
    # Normalized Inter-Ocular distance for scale normalization
    # MediaPipe FaceMesh indices: Left eye outer 33, Right eye outer 263
    left_eye_outer = landmarks_array[33]
    right_eye_outer = landmarks_array[263]
    io_dist = np.linalg.norm(left_eye_outer - right_eye_outer)
    
    if io_dist < 1e-6:
        io_dist = 1.0
        
    # Midline definition (indices of points on the vertical axis)
    # 10 is forehead, 152 is chin, 1 is nose tip
    midline_indices = [10, 151, 9, 8, 168, 6, 1, 4, 5, 19, 94, 2, 164, 18, 200, 199, 175, 152]
    midline_points = landmarks_array[midline_indices]
    midline_x = np.mean(midline_points[:, 0])

    # 17-dimensional vector mappings (Bilateral pairs: Left, Right)
    # These are verified pairs for Brow, Eye, Nasal, Morphological, Oral palsy assessment
    pairs = [
        (105, 334), (107, 336), (65, 295), (55, 285),   # Brow
        (159, 386), (145, 374), (133, 362),             # Eyelid / Canthus
        (98, 327), (64, 294),                           # Nasal ala
        (205, 425), (212, 432),                         # Nasolabial fold
        (61, 291), (78, 308), (95, 324),                # Oral commissure / Lip
        (50, 280), (123, 352),                          # Cheek
        (116, 345)                                      # Extra
    ]
    
    symmetry_vector = []
    total_asymmetry = 0.0
    
    for (l_idx, r_idx) in pairs:
        pt_l = landmarks_array[l_idx]
        pt_r = landmarks_array[r_idx]
        
        # 1. Horizontal Distance to Midline Asymmetry
        dist_l = midline_x - pt_l[0]
        dist_r = pt_r[0] - midline_x
        h_asym = abs(dist_l - dist_r) / io_dist
        
        # 2. Vertical Alignment Asymmetry (most important for palsy)
        v_asym = abs(pt_l[1] - pt_r[1]) / io_dist
        
        # Combined localized asymmetry
        asym = h_asym + v_asym
        symmetry_vector.append(float(asym))
        total_asymmetry += asym
        
    # Specific targeted metrics
    # Brow elevation asymmetry
    brow_asym = (abs((midline_x - landmarks_array[105][0]) - (landmarks_array[334][0] - midline_x)) + \
                 abs(landmarks_array[105][1] - landmarks_array[334][1])) / io_dist
    
    # Nasolabial angle difference (proxy using horizontal stretch)
    naso_diff = abs((midline_x - landmarks_array[205][0]) - (landmarks_array[425][0] - midline_x)) / io_dist
    
    # Oral commissure displacement (vertical drop)
    oral_disp = abs(landmarks_array[61][1] - landmarks_array[291][1]) / io_dist
    
    # Eye lid points (indices for vertical aperture)
    # Right eye: 159 (top), 145 (bottom)
    # Left eye: 386 (top), 374 (bottom)
    r_aperture = np.linalg.norm(landmarks_array[159] - landmarks_array[145])
    l_aperture = np.linalg.norm(landmarks_array[386] - landmarks_array[374])
    
    # Clinical ratio: Left / Right
    eye_ratio = float(l_aperture / max(1e-6, r_aperture))
        
    return {
        "symmetry_vector": symmetry_vector,
        "brow_elevation_asymmetry": float(brow_asym),
        "nasolabial_angle_difference": float(naso_diff),
        "oral_commissure_displacement": float(oral_disp),
        "eye_aperture_ratio": eye_ratio
    }
