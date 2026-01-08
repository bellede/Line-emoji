import cv2
import numpy as np
import os

def fix_by_bbox():
    # Targets: (SourceFile, TargetFilename, (x, y, w, h))
    TARGETS = [
        ('./image/LINEemoji4.png', '004.png', (29, 642, 133, 116)),
        ('./image/LINEemoji2.png', '008.png', (365, 310, 141, 138)),
        ('./image/LINEemoji2.png', '035.png', (560, 888, 100, 102))
    ]
    
    OUTPUT_DIR = './output_fix_rejected'
    TARGET_SIZE = 180
    CONTENT_MAX = 160
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    for src_path, filename, (x, y, w, h) in TARGETS:
        print(f"--- Processing {filename} from {src_path} at BBox({x}, {y}, {w}, {h}) ---")
        
        img = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Error: Could not load {src_path}")
            continue
            
        if img.shape[2] == 4:
            bgr_img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        else:
            bgr_img = img.copy() # Should be loaded with alpha if available
            
        # Crop directly
        if img.shape[2] == 3:
            # Add alpha if missing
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
    fix_by_bbox()
