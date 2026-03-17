import numpy as np
import cv2
import glob
import os

def run_calibration():
    # --- CONFIGURATION ---
    # Change this to the exact name of the folder containing your 14 images
    image_folder = 'calibration_images' 
    
    # Based on your 8x10 board (which has 6x8 inner corners)
    checkerboard_size = (7, 9) 
    
    # The physical size of the squares in millimeters
    square_size_mm = 20.0 
    # ---------------------

    # Termination criteria for refining the corner coordinates to sub-pixel accuracy
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Prepare the "perfect" 3D object points based on your physical measurements
    # This creates a grid like (0,0,0), (20,0,0), (40,0,0) ... (140, 100, 0)
    objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)
    objp *= square_size_mm

    # Arrays to store object points and image points from all the images.
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.

    # Grab all .jpg or .png images from your folder
    search_path = os.path.join(image_folder, '*.*')
    images = glob.glob(search_path)
    
    # Filter to only include common image formats
    images = [img for img in images if img.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not images:
        print(f"Error: No images found in the folder '{image_folder}'. Please check the path.")
        return

    print(f"Found {len(images)} images. Starting calibration...")
    success_count = 0

    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Find the chess board corners
        ret, corners = cv2.findChessboardCorners(gray, checkerboard_size, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK)

        # If found, add object points, image points (after refining them)
        if ret == True:
            success_count += 1
            objpoints.append(objp)
            
            # Refine the corner locations for maximum accuracy
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(corners2)
            
            print(f"[{success_count}/{len(images)}] Successfully found corners in {os.path.basename(fname)}")
        else:
            print(f"[X] Could not find all corners in {os.path.basename(fname)}. Skipping.")

    if success_count == 0:
        print("\nCalibration failed: Could not detect the checkerboard in any images.")
        return

    print(f"\nComputing the camera matrix using {success_count} valid images... this might take a few seconds.")
    
    # The core mathematical function that calculates K and distortion
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

    # Calculate Reprojection Error (This tells you how good your calibration is!)
    mean_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        mean_error += error
    
    total_error = mean_error / len(objpoints)

    print("\n" + "="*40)
    print("🏆 CALIBRATION COMPLETE 🏆")
    print("="*40)
    print("\n1. Intrinsic Camera Matrix (K):")
    print("Copy this array into your 3D reconstruction script:")
    print(np.array_repr(K))
    
    print("\n2. Distortion Coefficients (dist):")
    print(np.array_repr(dist))
    
    print(f"\n3. Overall Reprojection Error: {total_error:.4f} pixels")
    if total_error < 0.5:
        print("   -> Excellent calibration! You are ready for 3D reconstruction.")
    elif total_error < 1.0:
        print("   -> Good calibration. This will work well.")
    else:
        print("   -> High error. Your 3D model might be a bit warped. Consider retaking photos with better lighting or less blur.")

if __name__ == "__main__":
    run_calibration()