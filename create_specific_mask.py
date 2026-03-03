#!/usr/bin/env python3
"""
Create the specific annular mask needed for repaint
"""

import numpy as np
from PIL import Image
import os

def create_annular_mask(img_size, center_y, center_x, inner_radius, outer_radius):
    """Create an annular (ring-shaped) mask."""
    mask = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255
    
    y, x = np.ogrid[:img_size, :img_size]
    
    # Calculate distance from center
    dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    
    # Create annular region (ring)
    annular_region = (dist_from_center >= inner_radius) & (dist_from_center <= outer_radius)
    
    # Set annular region to 0 (inpaint region)
    mask[annular_region] = 0
    
    return mask

# Create the masks directory
os.makedirs("repaint_data/masks", exist_ok=True)

# Generate multiple masks that might be needed
mask_configs = [
    (27, 28, 24, 28),  # Current one needed
    (27, 28, 26, 28),  # Previous one needed
    (27, 28, 30, 32),  # Large one from before
    (27, 28, 20, 25),  # Medium size
    (27, 28, 15, 20),  # Smaller size
    (27, 28, 4, 10),   # Original size
]

for center_y, center_x, inner_radius, outer_radius in mask_configs:
    print(f"\nCreating mask: annular_{center_y}-{center_x}-{inner_radius}-{outer_radius}.png")
    print(f"Mask will cover area from radius {inner_radius} to {outer_radius} around point ({center_y}, {center_x})")
    
    # Check if the mask would fit in the image
    if (center_y - outer_radius >= 0 and center_y + outer_radius < 64 and 
        center_x - outer_radius >= 0 and center_x + outer_radius < 64):
        print("✓ Mask fits within image bounds")
        
        # Create the mask
        mask = create_annular_mask(64, center_y, center_x, inner_radius, outer_radius)
        
        # Save the mask
        filename = f"repaint_data/masks/annular_{center_y}-{center_x}-{inner_radius}-{outer_radius}.png"
        im = Image.fromarray(mask)
        im.save(filename)
        
        print(f"✓ Successfully created: {filename}")
        
        # Show mask statistics
        mask_area = np.sum(mask[:,:,0] == 0)  # Count black pixels (inpaint region)
        total_area = 64 * 64
        coverage_percent = (mask_area / total_area) * 100
        
        print(f"  Coverage: {coverage_percent:.1f}% of image")
        
    else:
        print("⚠ Warning: Mask extends outside image bounds - skipping")
        print(f"  Bounds: Y={center_y-outer_radius} to {center_y+outer_radius}, X={center_x-outer_radius} to {center_x+outer_radius}")

print(f"\n✓ Finished creating masks!")