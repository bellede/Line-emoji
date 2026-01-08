import cv2
import numpy as np
import os

def fix_by_coordinates():
    # Target definitions: (SourceFile, TargetFilename, (CenterX, CenterY))
    TARGETS = [
        ('./image/LINEemoji1.png', '004.png', (614, 807)),
        ('./image/LINEemoji1.png', '008.png', (731, 994)),
        ('./image/LINEemoji3.png', '035.png', (1887, 963))
    ]
    
    OUTPUT_DIR = './output_fix_rejected'
    TARGET_SIZE = 180
    CONTENT_MAX = 160
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    for src_path, filename, (target_x, target_y) in TARGETS:
        print(f"--- Processing {filename} from {src_path} at ({target_x}, {target_y}) ---")
        
        img = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Error: Could not load {src_path}")
            continue
            
        if img.shape[2] == 4:
            bgr_img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        else:
            bgr_img = img.copy()
            
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        
        # 1. Segmentation (Same as original to match contours)
        _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        kernel = np.ones((15, 15), np.uint8)
        dilated = cv2.dilate(binary, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 2. Find the contour containing the target point
        target_contour = None
        for cnt in contours:
            # Check if point is inside contour
            # measureDist=False returns +1 if inside, -1 if outside, 0 if on edge
            dist = cv2.pointPolygonTest(cnt, (target_x, target_y), False)
            if dist >= 0:
                target_contour = cnt
                break
        
        if target_contour is None:
            # Fallback: Find nearest contour center
            min_dist = float('inf')
            for cnt in contours:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                    d = np.sqrt((cX - target_x)**2 + (cY - target_y)**2)
                    if d < min_dist:
                        min_dist = d
                        target_contour = cnt
            
            if min_dist > 50: # Threshold: must be reasonably close
                print(f"Error: No contour found near point ({target_x}, {target_y}). Nearest was {min_dist:.2f}px away.")
                continue
            else:
                print(f"Warning: Using nearest contour (dist={min_dist:.2f}px)")
            
        # 3. Process this specific contour
        x, y, w, h = cv2.boundingRect(target_contour)
        
        if img.shape[2] == 3:
            crop = cv2.cvtColor(img[y:y+h, x:x+w], cv2.COLOR_BGR2BGRA)
        else:
            crop = img[y:y+h, x:x+w].copy()

        # --- STRONGER Transparency (Fixing the white dots) ---
        h_crop, w_crop = crop.shape[:2]
        crop_bgr = crop[:,:,:3].copy()
        
        flooded_mask = np.zeros((h_crop+2, w_crop+2), np.uint8)
        # High tolerance
        diff = (30, 30, 30)
        
        seeds = [(0, 0), (w_crop-1, 0), (0, h_crop-1), (w_crop-1, h_crop-1)]
        for seed in seeds:
            cv2.floodFill(crop_bgr, flooded_mask, seed, (0,0,0), diff, diff, flags=cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8))

        alpha_mask = flooded_mask[1:-1, 1:-1]
        crop[:, :, 3][alpha_mask == 255] = 0
        
        # --- Resize & Center ---
        scale = min(CONTENT_MAX / w_crop, CONTENT_MAX / h_crop)
        new_w = int(w_crop * scale)
        new_h = int(h_crop * scale)
        
        resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        final_canvas = np.zeros((TARGET_SIZE, TARGET_SIZE, 4), dtype=np.uint8)
        
        off_x = (TARGET_SIZE - new_w) // 2
        off_y = (TARGET_SIZE - new_h) // 2
        
        final_canvas[off_y:off_y+new_h, off_x:off_x+new_w] = resized
        
        out_path = os.path.join(OUTPUT_DIR, filename)
        cv2.imwrite(out_path, final_canvas)
        print(f"Saved fixed image to {out_path}")

if __name__ == "__main__":
    fix_by_coordinates()
