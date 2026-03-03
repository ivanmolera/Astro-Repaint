import numpy as np
from PIL import Image
import os

def create_annular_mask(img_size, center_y, center_x, inner_radius, outer_radius):
    mask = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255
    y, x = np.ogrid[:img_size, :img_size]
    dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    annular_region = (dist_from_center >= inner_radius) & (dist_from_center <= outer_radius)
    mask[annular_region] = 0
    return mask

# Create the specific mask needed
mask = create_annular_mask(64, 27, 28, 24, 28)
im = Image.fromarray(mask)
im.save("repaint_data/masks/annular_27-28-24-28.png")
print("✓ Created annular_27-28-24-28.png")