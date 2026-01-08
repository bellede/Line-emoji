import os
from PIL import Image, ImageDraw

def process_emojis():
    # Configuration
    SOURCE_IMAGE = './image/LINEemoji1.png'
    OUTPUT_DIR = './output'
    # Corrected Grid based on visual inspection
    # Image is 1792 x 2400
    ROWS = 8
    COLS = 4  # Changed from 8 to 4
    CELL_W = 448 # 1792 / 4 = 448
    CELL_H = 300 # 2400 / 8 = 300 (Assuming 8 rows for now)
    TARGET_SIZE = 180
    PADDING = 10
    TOLERANCE = 50

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    try:
        img = Image.open(SOURCE_IMAGE).convert("RGBA")
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    width, height = img.size
    print(f"Image loaded: {width}x{height}")
    
    # Verify dimensions
    if width != CELL_W * COLS or height != CELL_H * ROWS:
        print(f"Warning: Image dimensions {width}x{height} do not exactly match Grid {CELL_W*COLS}x{CELL_H*ROWS}")

    count = 0

    for i in range(ROWS * COLS):
        row = i // COLS
        col = i % COLS
        
        # 1. Extract Cell
        left = col * CELL_W
        top = row * CELL_H
        right = left + CELL_W
        bottom = top + CELL_H
        
        cell = img.crop((left, top, right, bottom))
        
        # 2. Flood Fill Background Removal
        # Fill from corners
        ImageDraw.floodfill(cell, (0, 0), (0, 0, 0, 0), thresh=TOLERANCE)
        ImageDraw.floodfill(cell, (CELL_W-1, 0), (0, 0, 0, 0), thresh=TOLERANCE)
        ImageDraw.floodfill(cell, (0, CELL_H-1), (0, 0, 0, 0), thresh=TOLERANCE)
        ImageDraw.floodfill(cell, (CELL_W-1, CELL_H-1), (0, 0, 0, 0), thresh=TOLERANCE)

        # 3. Get Bounding Box
        bbox = cell.getbbox()
        
        if not bbox:
            print(f"Cell {i} is empty, skipping.")
            continue
            
        content = cell.crop(bbox)
        content_w, content_h = content.size
        
        # 4. Resize and Center
        max_content_size = TARGET_SIZE - (PADDING * 2)
        
        scale = min(max_content_size / content_w, max_content_size / content_h)
        
        new_w = int(content_w * scale)
        new_h = int(content_h * scale)
        
        resized_content = content.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        final_img = Image.new("RGBA", (TARGET_SIZE, TARGET_SIZE), (0, 0, 0, 0))
        
        paste_x = (TARGET_SIZE - new_w) // 2
        paste_y = (TARGET_SIZE - new_h) // 2
        
        final_img.paste(resized_content, (paste_x, paste_y))
        
        # 5. Save
        count += 1
        filename = f"{count:03d}.png"
        save_path = os.path.join(OUTPUT_DIR, filename)
        final_img.save(save_path)
        print(f"Saved {filename}")

    # Clean up any extra files if we processed fewer than before
    # (previous run made 64, this run makes 32)
    for j in range(count + 1, 65):
        extra_file = os.path.join(OUTPUT_DIR, f"{j:03d}.png")
        if os.path.exists(extra_file):
            os.remove(extra_file)
            print(f"Removed extra file {extra_file}")

    print(f"Done. Processed {count} emojis.")

if __name__ == "__main__":
    process_emojis()
