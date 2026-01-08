import cv2
import numpy as np
import os

def generate_assets():
    SRC_PATH = './Asahiso-emoji_vol1/001.png'
    OUTPUT_DIR = './output_assets'
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # Load Source
    img = cv2.imread(SRC_PATH, cv2.IMREAD_UNCHANGED)
    if img is None:
        print("Error loading 001.png")
        return

    # 1. Crop to content (BBox)
    # Find non-transparent pixels
    if img.shape[2] == 4:
        alpha = img[:, :, 3]
        pts = cv2.findNonZero(alpha)
        x, y, w, h = cv2.boundingRect(pts)
        crop = img[y:y+h, x:x+w]
    else:
        crop = img.copy() # Should not happen based on previous steps

    # Function to place centered on canvas
    def place_on_canvas(content, canvas_w, canvas_h, padding=0):
        # Resize content to fit
        max_w = canvas_w - (padding * 2)
        max_h = canvas_h - (padding * 2)
        
        h_c, w_c = content.shape[:2]
        scale = min(max_w / w_c, max_h / h_c)
        
        new_w = int(w_c * scale)
        new_h = int(h_c * scale)
        
        resized = cv2.resize(content, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Canvas
        canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
        
        # Center
        off_x = (canvas_w - new_w) // 2
        off_y = (canvas_h - new_h) // 2
        
        # Paste
        # Proper alpha blending is not needed if canvas is transparent and we just paste
        # BUT OpenCV simple assignment works for replacing 0 with content
        canvas[off_y:off_y+new_h, off_x:off_x+new_w] = resized
        
        return canvas

    # 2. Main Image (240 x 240)
    # User requested "Large placement", balance adjusted.
    # We use small padding (10px) to keep it large but safe.
    main_img = place_on_canvas(crop, 240, 240, padding=10)
    cv2.imwrite(os.path.join(OUTPUT_DIR, 'main.png'), main_img)
    print("Generated main.png (240x240)")

    # 3. Tab Image (96 x 74)
    # User requested "High visibility", so minimal padding (2-4px).
    tab_img = place_on_canvas(crop, 96, 74, padding=2)
    cv2.imwrite(os.path.join(OUTPUT_DIR, 'tab.png'), tab_img)
    print("Generated tab.png (96x74)")

if __name__ == "__main__":
    generate_assets()
