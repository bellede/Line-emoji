import cv2
import numpy as np
import os
import glob

def find_source_coordinates():
    # User's uploaded reference images
    uploaded_refs = [
        r"C:/Users/belle/.gemini/antigravity/brain/50e45cf9-9a32-49e9-9be2-5c4d6828c7a7/uploaded_image_0_1767692934203.png",
        r"C:/Users/belle/.gemini/antigravity/brain/50e45cf9-9a32-49e9-9be2-5c4d6828c7a7/uploaded_image_1_1767692934203.png",
        r"C:/Users/belle/.gemini/antigravity/brain/50e45cf9-9a32-49e9-9be2-5c4d6828c7a7/uploaded_image_2_1767692934203.png"
    ]
    
    # Source files provided in previous steps
    source_files = ['./image/LINEemoji1.png', './image/LINEemoji2.png', './image/LINEemoji3.png', './image/LINEemoji4.png']
    
    # Map to expected indices for clarity
    target_names = ["004(UserRef)", "008(UserRef)", "035(UserRef)"]

    for i, ref_path in enumerate(uploaded_refs):
        if not os.path.exists(ref_path):
            print(f"Ref file not found: {ref_path}")
            continue
            
        ref_img = cv2.imread(ref_path, cv2.IMREAD_UNCHANGED)
        if ref_img is None:
            continue
            
        # Extract the alpha channel or convert to BGR for matching
        # Template matching works best on BGR or Grayscale.
        # The ref images are likely cropped and resized versions of the original.
        # We need to be careful about scale. The source is high res, the output 004/008/035 are resized to 180x180.
        # BUT the uploaded images look like the final 180x180 versions.
        # So we should match the *content*.
        
        # Let's try matching the center of the ref image to the source.
        # Or just match the resized ref against the source?
        # Actually, the source is likely composed of the raw drawings.
        # The easiest way is to match feature descriptors or just template match at different scales?
        # Let's assume 1:1 scale for now, if not, we might need a more robust feature matcher.
        # Wait, the user uploaded "uploaded_image..." which are likely the REJECTED images they downloaded or screenshotted.
        # If they are from the output folder, they are 180x180. The source in 'image/' might be larger.
        
        # Let's use feature matching (SIFT/ORB) which is scale invariant-ish.
        orb = cv2.ORB_create()
        kp1, des1 = orb.detectAndCompute(ref_img, None)
        
        best_match = None
        max_valid_matches = 0
        
        print(f"\n--- Searching for {target_names[i]} ---")
        
        for src_path in source_files:
            if not os.path.exists(src_path):
                continue
                
            src_img = cv2.imread(src_path)
            # Find contours in source to identify candidate regions?
            # Or just slide matching? Sliding window is slow.
            # Let's use feature matching.
            
            kp2, des2 = orb.detectAndCompute(src_img, None)
            
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            if des1 is None or des2 is None:
                continue
                
            matches = bf.match(des1, des2)
            matches = sorted(matches, key = lambda x:x.distance)
            
            # Take top good matches
            good_matches = [m for m in matches if m.distance < 50]
            
            if len(good_matches) > max_valid_matches:
                max_valid_matches = len(good_matches)
                # Estimate location based on matches
                src_pts = np.float32([ kp2[m.trainIdx].pt for m in good_matches ]).reshape(-1,1,2)
                if len(src_pts) > 0:
                     # Just take the mean center of matches
                    center = np.mean(src_pts, axis=0)[0]
                    best_match = (src_path, center)

        if best_match:
            print(f"FOUND MATCH for {target_names[i]}:")
            print(f"  Source File: {best_match[0]}")
            print(f"  Approx Center: x={int(best_match[1][0])}, y={int(best_match[1][1])}")
        else:
            print(f"NO MATCH found for {target_names[i]}")

if __name__ == "__main__":
    find_source_coordinates()
