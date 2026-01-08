import cv2
import numpy as np
import os

def identify_indices():
    FILES = ['LINEemoji1.png', 'LINEemoji2.png', 'LINEemoji3.png', 'LINEemoji4.png']
    
    # User uploaded references (expected to be 180x180ish)
    refs = [
        ("User004", r"C:/Users/belle/.gemini/antigravity/brain/50e45cf9-9a32-49e9-9be2-5c4d6828c7a7/uploaded_image_0_1767692934203.png"),
        ("User008", r"C:/Users/belle/.gemini/antigravity/brain/50e45cf9-9a32-49e9-9be2-5c4d6828c7a7/uploaded_image_1_1767692934203.png"),
        ("User035", r"C:/Users/belle/.gemini/antigravity/brain/50e45cf9-9a32-49e9-9be2-5c4d6828c7a7/uploaded_image_2_1767692934203.png")
    ]
    
    loaded_refs = []
    for name, path in refs:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is not None:
            # Resize ref to 180x180 if needed for standard comparison, though they should be that size
            # We will resize BOTH candidate and ref to a small normalized size for comparison (e.g. 64x64)
            img_small = cv2.resize(img, (64, 64))
            # Use only RGB or Gray for comparison to avoid alpha noise issues?
            # Or use alpha to match shape?
            # Let's use Alpha channel as shape signature + RGB.
            loaded_refs.append((name, img_small))
        else:
            print(f"Failed to load {path}")

    global_count = 0
    
    # Best match tracking: {ref_name: (best_score, best_index, best_filename, best_bbox)}
    # Score: lower is better (MSE)
    matches = {name: (float('inf'), -1, "", None) for name, _ in loaded_refs}

    for src_filename in FILES:
        src_path = f'./image/{src_filename}'
        if not os.path.exists(src_path):
            continue
            
        img = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
        if img is None: continue

        if img.shape[2] == 4:
            bgr_img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        else:
            bgr_img = img.copy()

        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        kernel = np.ones((15, 15), np.uint8)
        dilated = cv2.dilate(binary, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = []
        for cnt in contours:
            if cv2.contourArea(cnt) > 500:
                valid_contours.append(cnt)

        # Sorting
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

        for (x, y, w, h) in sorted_boxes:
            global_count += 1
            
            # Extract Candidate
            if img.shape[2] == 3:
                crop = cv2.cvtColor(img[y:y+h, x:x+w], cv2.COLOR_BGR2BGRA)
            else:
                crop = img[y:y+h, x:x+w].copy()

            # Normalize candidate
            # We don't need perfect transparent processing here, just content match.
            # But the user image has transparency.
            # Let's resize candidate to 64x64
            cand_small = cv2.resize(crop, (64, 64))
            
            # Compare with all refs
            for name, ref_img in loaded_refs:
                # Compare Alpha
                score_alpha = np.mean((cand_small[:,:,3] - ref_img[:,:,3])**2)
                # Compare RGB
                score_rgb = np.mean((cand_small[:,:,:3] - ref_img[:,:,:3])**2)
                
                total_score = score_alpha + score_rgb
                
                if total_score < matches[name][0]:
                    matches[name] = (total_score, global_count, src_filename, (x, y, w, h))

    print("\n--- Identification Results ---")
    for name in matches:
        score, idx, fname, bbox = matches[name]
        print(f"{name}: Best Match = Index {idx} (File: {fname}, BBox: {bbox}, Score: {score:.2f})")

if __name__ == "__main__":
    identify_indices()
