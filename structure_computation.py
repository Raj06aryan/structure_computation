import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- 1. YOUR REAL CALIBRATION DATA ---
# --- 1. YOUR REAL CALIBRATION DATA (14 Images) ---
K = np.array([
    [3448.07657, 0.0, 1701.24648],
    [0.0, 3451.20756, 2331.02383],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

# We can use the REAL distortion now because it is stable!
dist = np.array([
    [0.07020346, -0.40540443, -0.00076819, -0.00134629, 0.54113846]
], dtype=np.float64)

def get_matched_points_and_matrices(img1_path, img2_path):
    # Load images in grayscale
    img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)
    
    if img1 is None or img2 is None:
        print("Error: Could not load images. Check your file paths.")
        return None, None, None, None

    # --- 2. UNDISTORT THE IMAGES BEFORE DOING ANY MATH ---
    img1 = cv2.undistort(img1, K, dist)
    img2 = cv2.undistort(img2, K, dist)

    # Step 1: Feature Matching with SIFT
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)
    
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches = flann.knnMatch(des1, des2, k=2)
    
    good_matches = []
    for m, n in matches:
        if m.distance < 0.8 * n.distance:
            good_matches.append(m)
            
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])
    
    # --- 3. COMPUTE ESSENTIAL MATRIX (Using real K matrix) ---
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    pts1 = pts1[mask.ravel() == 1]
    pts2 = pts2[mask.ravel() == 1]
    
    # Step 4: Recover Pose (Rotation and Translation)
    _, R, t, _ = cv2.recoverPose(E, pts1, pts2, K)
    
    # Step 5: Build Projection Matrices P and P'
    P = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P_prime = K @ np.hstack((R, t))
    
    # Show the SIFT matches visually
    img_matches = cv2.drawMatches(img1, kp1, img2, kp2, good_matches[:50], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    # Resize window to fit laptop screen
    cv2.namedWindow('Result 1: SIFT Feature Matches', cv2.WINDOW_NORMAL)
    cv2.imshow('Result 1: SIFT Feature Matches', img_matches)
    cv2.waitKey(1000) 
    
    return pts1, pts2, P, P_prime

def optimal_triangulation(x_coord, x_prime_coord, P, P_prime):
    # Convert points to homogeneous coordinates
    x_hat = np.array([x_coord[0], x_coord[1], 1.0])
    x_prime_hat = np.array([x_prime_coord[0], x_prime_coord[1], 1.0])
    
    # Build Matrix A for AX = 0 
    A = np.zeros((4, 4))
    A[0] = x_hat[0] * P[2] - P[0]
    A[1] = x_hat[1] * P[2] - P[1]
    A[2] = x_prime_hat[0] * P_prime[2] - P_prime[0]
    A[3] = x_prime_hat[1] * P_prime[2] - P_prime[1]
    
    # Solve using SVD to find the right null vector
    U, S, Vt = np.linalg.svd(A)
    X = Vt[-1]
    
    # Convert back from homogeneous 4D to standard 3D coordinates
    return X[:3] / X[3]

def build_point_cloud(img1_path, img2_path):
    print("Extracting features and matrices...")
    pts1, pts2, P, P_prime = get_matched_points_and_matrices(img1_path, img2_path)
    
    if pts1 is None:
        return
        
    print(f"Running optimal triangulation on {len(pts1)} points...")
    point_cloud = []
    
    # --- NEW: EXTRACT TRUE COLORS FROM THE IMAGE ---
    # 1. Load the original image in color and undistort it so it perfectly matches our 3D points
    img1_color = cv2.undistort(cv2.imread(img1_path), K, dist) 
    # 2. OpenCV loads as BGR, so we convert to normal RGB and normalize to 0-1 for Matplotlib
    img1_rgb = cv2.cvtColor(img1_color, cv2.COLOR_BGR2RGB) / 255.0 
    # 3. Sample the exact color pixel for every single 3D point!
    colors = [img1_rgb[int(pt[1]), int(pt[0])] for pt in pts1] 
    # -----------------------------------------------

    # Run the optimization on every single matched point
    for i in range(len(pts1)):
        point_3d = optimal_triangulation(pts1[i], pts2[i], P, P_prime)
        point_cloud.append(point_3d)
        
    point_cloud = np.array(point_cloud)
    
    # Render the 3D Point Cloud
    print("Rendering 3D Point Cloud...")
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    # --- UPDATED: Paint the points using our extracted 'colors' array instead of 'blue' ---
    ax.scatter(point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2], s=5, c=colors, marker='o')
    
    ax.set_title("Result 2: Colorized 3D Structure")
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Depth')
    
    plt.show()
    print("Extracting features and matrices...")
    pts1, pts2, P, P_prime = get_matched_points_and_matrices(img1_path, img2_path)
    
    if pts1 is None:
        return
        
    print(f"Running optimal triangulation on {len(pts1)} points...")
    point_cloud = []
    
    # Run the optimization on every single matched point
    for i in range(len(pts1)):
        point_3d = optimal_triangulation(pts1[i], pts2[i], P, P_prime)
        point_cloud.append(point_3d)
        
    point_cloud = np.array(point_cloud)
    
    # Render the 3D Point Cloud
    print("Rendering 3D Point Cloud...")
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot the points
    ax.scatter(point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2], s=2, c='blue', marker='o')
    
    ax.set_title("Result 2: Computed 3D Structure")
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Depth')
    
    plt.show()

# --- Execution ---
build_point_cloud('left.jpg', 'right.jpg')