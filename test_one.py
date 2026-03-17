import cv2

# Put the exact name of ONE of your new, cut images here
image_path = 'calibration_images/cc10.jpg' 

img = cv2.imread(image_path)

if img is None:
    print("Could not load image! Check the file path.")
    exit()

# FIX: Resize massive phone images so OpenCV doesn't get overwhelmed
height, width = img.shape[:2]
if width > 1500:
    scale = 1500 / width
    img = cv2.resize(img, (int(width * scale), int(height * scale)))

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Test both orientations automatically
for size in [(7, 9), (9, 7)]:
    print(f"Testing inner corners: {size}...")
    ret, corners = cv2.findChessboardCorners(
        gray, size, 
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    
    if ret:
        print(f"✅ SUCCESS! Found corners using {size}")
        cv2.drawChessboardCorners(img, size, corners, ret)
        cv2.imshow('SUCCESS - Press any key to close', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        exit()

print("❌ FAILED. Could not find all corners.")
cv2.imshow('FAILED - Press any key to close', img)
cv2.waitKey(0)
cv2.destroyAllWindows()