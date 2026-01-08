import cv2
import numpy as np
import os
import shutil

def process_smart():
    FILES = ['LINEemoji1.png', 'LINEemoji2.png', 'LINEemoji3.png', 'LINEemoji4.png']
    TARGET_SIZE = 180
    CONTENT_MAX = 160
    OUTPUT_DIR = './output_smart'
    
    # Setup Output Directory
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    else:
        # Clean directory
        for f in os.listdir(OUTPUT_DIR):
            os.remove(os.path.join(OUTPUT_DIR, f))

    global_count = 0

    for src_filename in FILES:
        SOURCE_IMAGE = f'./image/{src_filename}'
        print(f"--- Processing {src_filename} ---")
        
        # 1. Load Image
        img = cv2.imread(SOURCE_IMAGE, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Error: Could not load image {SOURCE_IMAGE}.")
            continue

        if img.shape[2] == 4:
            bgr_img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        else:
            bgr_img = img.copy()

        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

        # 2. Binary Threshold & Invert
        _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

        # 3. Morphological Dilation
        kernel = np.ones((15, 15), np.uint8)
        dilated = cv2.dilate(binary, kernel, iterations=1)

        # 4. Find Contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = []
        min_area = 500
        for cnt in contours:
            if cv2.contourArea(cnt) > min_area:
                valid_contours.append(cnt)

        print(f"[{src_filename}] Found {len(valid_contours)} valid contours.")

        # 5. Sorting Logic
        bounding_boxes = [cv2.boundingRect(c) for c in valid_contours]
        bounding_boxes.sort(key=lambda b: b[1])
        
        rows = []
        current_row = []
        if bounding_boxes:
            current_row_y = bounding_boxes[0][1]
            current_row_h = bounding_boxes[0][3]
            
            for box in bounding_boxes:
                x, y, w, h = box
                if y < current_row_y + current_row_h * 0.5:
                    current_row.append(box)
                    current_row_h = max(current_row_h, h)
                else:
                    rows.append(current_row)
                    current_row = [box]
                    current_row_y = y
                    current_row_h = h
            if current_row:
                rows.append(current_row)

        sorted_boxes = []
        for row in rows:
            row.sort(key=lambda b: b[0])
            sorted_boxes.extend(row)

        # 6. Process Items
        local_count = 0
        for (x, y, w, h) in sorted_boxes:
            global_count += 1
            local_count += 1
            
            if img.shape[2] == 3:
                crop = cv2.cvtColor(img[y:y+h, x:x+w], cv2.COLOR_BGR2BGRA)
            else:
                crop = img[y:y+h, x:x+w].copy()

            # --- Smart Transparency (Fixed Range) ---
            h_crop, w_crop = crop.shape[:2]
            crop_bgr = crop[:,:,:3].copy()
            
            flooded_mask = np.zeros((h_crop+2, w_crop+2), np.uint8)
            diff = (5, 5, 5)
            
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
            
            filename = f"{global_count:03d}.png"
            cv2.imwrite(os.path.join(OUTPUT_DIR, filename), final_canvas)
            
        print(f"[{src_filename}] Processed {local_count} images (Total: {global_count}).")

if __name__ == "__main__":
    process_smart()
