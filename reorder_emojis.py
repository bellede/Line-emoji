import os
import shutil

def reorder():
    SRC_DIR = './output_selected'
    DST_DIR = './output_selected1'
    
    # Defined order based on visual analysis (Happy -> Active -> Angry -> Sad -> Lazy -> Eating)
    ORDERED_FILES = [
        "052.png", "173.png", "157.png", "058.png", "164.png", 
        "187.png", "075.png", "158.png", "176.png", "059.png", # 1-10 (Happy)
        
        "172.png", "064.png", "078.png", "079.png", "077.png", 
        "143.png", "134.png", # 11-17 (Action/Smug)
        
        "160.png", "165.png", # 18-19 (Motivation)
        
        "076.png", "190.png", "060.png", "168.png", # 20-23 (No/Angry)
        
        "067.png", "053.png", "155.png", "161.png", "163.png", 
        "061.png", "167.png", # 24-30 (Sad/Shock)
        
        "140.png", "159.png", "178.png", # 31-33 (Sleep)
        
        "181.png", "057.png", "080.png", "191.png", "188.png", 
        "192.png", "189.png" # 34-40 (Life/Eating)
    ]
    
    if not os.path.exists(DST_DIR):
        os.makedirs(DST_DIR)
    
    print(f"Values check: {len(ORDERED_FILES)} files listed.")

    for i, filename in enumerate(ORDERED_FILES):
        src_path = os.path.join(SRC_DIR, filename)
        new_name = f"{i+1:03d}.png"
        dst_path = os.path.join(DST_DIR, new_name)
        
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            print(f"Copied {filename} -> {new_name}")
        else:
            print(f"WARNING: Source file missing: {src_path}")

if __name__ == "__main__":
    reorder()
