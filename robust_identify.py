import cv2
import numpy as np
import os

def robust_identify():
    FILES = ['LINEemoji1.png', 'LINEemoji2.png', 'LINEemoji3.png', 'LINEemoji4.png']
    
    # New User uploaded references
    refs = [
        ("Ref_0", r"C:/Users/belle/.gemini/antigravity/brain/50e45cf9-9a32-49e9-9be2-5c4d6828c7a7/uploaded_image_0_1767693601326.png"),
        ("Ref_1", r"C:/Users/belle/.gemini/antigravity/brain/50e45cf9-9a32-49e9-9be2-5c4d6828c7a7/uploaded_image_1_1767693601326.png"),
        ("Ref_2", r"C:/Users/belle/.gemini/antigravity/brain/50e45cf9-9a32-49e9-9be2-5c4d6828c7a7/uploaded_image_2_1767693601326.png")
    ]
    
    loaded_refs = []
    for name, path in refs:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is not None:
            # Resize ref to logical comparison size (e.g. 100x100)
            # Users pngs are likely already cropped and centered or padded?
            # If they are from the "output" folder, they are 180x180 with padding.
            # If they are raw screenshots, might be different.
            # Assuming they are the REJECTED files, i.e., 180x180 pngs.
            
            # Extract content from ref to handle padding differences
            if img.shape[2] == 4:
                alpha = img[:,:,3]
                coords = cv2.findNonZero(alpha)
                if coords is not None:
                    x, y, w, h = cv2.boundingRect(coords)
                    img_content = img[y:y+h, x:x+w]
                else:
                    img_content = img
            else:
                img_content = img

            loaded_refs.append((name, img_content))
            print(f"Loaded {name}: content shape {img_content.shape}")
        else:
            print(f"Failed to load {path}")

    # Collect all candidates
    candidates = []
    
    for src_filename in FILES:
        src_path = f'./image/{src_filename}'
        if not os.path.exists(src_path): continue
            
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
        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if cv2.contourArea(cnt) > 500:
                x, y, w, h = cv2.boundingRect(cnt)
                
                if img.shape[2] == 3:
                    crop = cv2.cvtColor(img[y:y+h, x:x+w], cv2.COLOR_BGR2BGRA)
                else:
                    crop = img[y:y+h, x:x+w].copy()
                
                candidates.append({
                    "src_file": src_path, 
                    "bbox": (x,y,w,h),
                    "image": crop
                })

    print(f"Collected {len(candidates)} candidates from source files.")

    # Match each ref to candidates
    results = []
    
    for ref_name, ref_img in loaded_refs:
        best_score = float('inf')
        best_cand = None
        
        # Resize ref for comparison? No, resize candidate to ref size
        ref_h, ref_w = ref_img.shape[:2]
        
        for cand in candidates:
            cand_img = cand["image"]
            # Resize candidate to match ref dimensions for direct pixel comparison
            cand_resized = cv2.resize(cand_img, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
            
            # Compare Alpha Channels (Shape)
            # Weighted more heavily as color might vary slightly due to compression or resizing artifacts
            score_alpha = np.mean(np.abs(cand_resized[:,:,3].astype(int) - ref_img[:,:,3].astype(int)))
            
            # Compare RGB (only where alpha > 0 in both? or just globally)
            # Simple global diff
            score_rgb = np.mean(np.abs(cand_resized[:,:,:3].astype(int) - ref_img[:,:,:3].astype(int)))
            
            total_score = score_alpha * 2 + score_rgb
            
            if total_score < best_score:
                best_score = total_score
                best_cand = cand
        
        print(f"Best match for {ref_name}: Score {best_score:.2f}, File {best_cand['src_file']}, BBox {best_cand['bbox']}")
        results.append((ref_name, best_cand))

    # Generate Fix Script content dynamically based on findings?
    # Or just print for now.
    
    # save debug match
    if not os.path.exists("./debug_matches"): os.makedirs("./debug_matches")
    for i, (name, cand) in enumerate(results):
        cv2.imwrite(f"./debug_matches/match_{name}.png", cand["image"])

if __name__ == "__main__":
    robust_identify()
