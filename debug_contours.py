import cv2
import numpy as np

def debug_contours():
    src_path = './image/LINEemoji1.png'
    img = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
    
    if img.shape[2] == 4:
        bgr_img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    else:
        bgr_img = img.copy()
        
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((15, 15), np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"Found {len(contours)} contours in {src_path}")
    
    for i, cnt in enumerate(contours):
        if cv2.contourArea(cnt) < 500:
            continue
            
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            x, y, w, h = cv2.boundingRect(cnt)
            print(f"Contour {i}: Center=({cX}, {cY}), BBox=({x},{y},{w},{h}), Area={cv2.contourArea(cnt)}")

if __name__ == "__main__":
    debug_contours()
