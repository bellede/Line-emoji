import cv2
import numpy as np
import os

def verify_fixes():
    OLD_DIR = './Asahiso-emoji_vol1'
    NEW_DIR = './output_fix_rejected'
    INDICES = ['004.png', '008.png', '035.png']

    for filename in INDICES:
        old_path = os.path.join(OLD_DIR, filename)
        new_path = os.path.join(NEW_DIR, filename)
        
        old_img = cv2.imread(old_path, cv2.IMREAD_UNCHANGED)
        new_img = cv2.imread(new_path, cv2.IMREAD_UNCHANGED)
        
        if old_img is None or new_img is None:
            print(f"Error loading images for {filename}")
            continue
            
        # Count non-zero alpha pixels
        old_alpha = old_img[:, :, 3]
        new_alpha = new_img[:, :, 3]
        
        old_count = np.count_nonzero(old_alpha)
        new_count = np.count_nonzero(new_alpha)
        
        diff = old_count - new_count
        print(f"[{filename}] Old Pixels: {old_count}, New Pixels: {new_count}, Diff: {diff}")
        
        if diff > 0:
            print(f"  -> SUCCESS: removed {diff} pixels (likely background noise).")
        elif diff == 0:
            print(f"  -> RANK WARNING: No change in pixel count.")
        else:
            print(f"  -> WARNING: New image has MORE pixels?")

if __name__ == "__main__":
    verify_fixes()
