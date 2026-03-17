import numpy as np

def normalize_points(pts):
    """
    Translates and scales points so the centroid is at (0,0) 
    and the average distance to the origin is sqrt(2).
    """
    # Compute centroid
    mean = np.mean(pts, axis=0)
    
    # Compute average distance from centroid
    shifted_pts = pts - mean
    avg_dist = np.mean(np.sqrt(np.sum(shifted_pts**2, axis=1)))
    
    # Scale factor
    scale = np.sqrt(2) / avg_dist
    
    # Transformation matrix T
    T = np.array([
        [scale, 0, -scale * mean[0]],
        [0, scale, -scale * mean[1]],
        [0, 0, 1]
    ])
    
    # Apply transformation to points
    pts_homo = np.column_stack((pts, np.ones(len(pts))))
    normalized_pts = (T @ pts_homo.T).T
    
    return normalized_pts, T

def compute_fundamental_matrix(pts1, pts2):
    """
    Computes the Fundamental Matrix F using the normalized 8-point algorithm.
    pts1: Nx2 array of points in Image 1
    pts2: Nx2 array of points in Image 2
    """
    if pts1.shape[0] < 8:
        raise ValueError("At least 8 point correspondences are required.")

    # 1. Normalize points to improve numerical stability
    npts1, T1 = normalize_points(pts1)
    npts2, T2 = normalize_points(pts2)

    # 2. Construct the A matrix (from the constraint x2' * F * x1 = 0)
    # Each row: [u2*u1, u2*v1, u2, v2*u1, v2*v1, v2, u1, v1, 1]
    A = np.zeros((len(pts1), 9))
    for i in range(len(pts1)):
        u1, v1 = npts1[i, 0], npts1[i, 1]
        u2, v2 = npts2[i, 0], npts2[i, 1]
        A[i] = [u2*u1, u2*v1, u2, v2*u1, v2*v1, v2, u1, v1, 1]

    # 3. Solve Af = 0 using SVD (Singular Value Decomposition)
    _, _, Vh = np.linalg.svd(A)
    F_vec = Vh[-1]
    F_norm = F_vec.reshape(3, 3)

    # 4. Enforce Singularity Constraint (Rank 2)
    # This ensures det(F) = 0, meaning all epipolar lines meet at the epipole.
    U, S, Vh = np.linalg.svd(F_norm)
    S[2] = 0 # Force the smallest singular value to 0
    F_rank2 = U @ np.diag(S) @ Vh

    # 5. Denormalize to get F in original pixel coordinates
    # Formula: F = T2_transpose * F_normalized * T1
    F = T2.T @ F_rank2 @ T1
    
    # Normalize the matrix so the last element is 1
    return F / F[2, 2]

# --- Example Usage with Sample Data ---
if __name__ == "__main__":
    # 8 corresponding points between two images (Left and Right)
    points_img1 = np.array([
    [299, 712],   # P1
    [299, 1126],  # P2
    [496, 1071],  # P3
    [549, 676],   # P4
    [624, 607],   # P5
    [176, 680],   # P6
    [866, 1290],  # P7
    [164, 187]    # P8
])
    
    points_img2 = np.array([
    [77, 507],   # P1
    [155, 945],  # P2
    [336, 984],  # P3
    [317, 545],  # P4
    [432, 525],  # P5
    [22, 456],   # P6
    [475, 1354], # P7
    [807, 228]   # P8
])

    F = compute_fundamental_matrix(points_img1, points_img2)
    
    print("Fundamental Matrix F:")
    print(np.round(F, 6))

    # Simple verification for the first point pair
    p1 = np.array([736,1071 ,1])
    p2 = np.array([555, 1107, 1])
    error = p2.T @ F @ p1
    print(f"\nVerification Error for Point 1 (should be ~0): {error:.12f}")