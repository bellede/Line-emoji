from PIL import Image
import os

file_path = 'd:/Line-emoji/image/LINEemoji1.png'

try:
    with Image.open(file_path) as img:
        print(f"Format: {img.format}")
        print(f"Size: {img.size}")
        print(f"Mode: {img.mode}")
        
        # Analyze potential grid
        width, height = img.size
        print(f"Width: {width}, Height: {height}")
        
except Exception as e:
    print(f"Error: {e}")
