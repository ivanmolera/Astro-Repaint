#!/usr/bin/env python3
"""
Test script for annular mask generation without full dependencies
"""

import numpy as np
from PIL import Image
import os

def create_annular_mask(img_size, center_y, center_x, inner_radius, outer_radius):
    """
    Create an annular (ring-shaped) mask.
    
    Args:
        img_size: Size of the square image (assumes square image)
        center_y, center_x: Center coordinates of the annulus
        inner_radius: Inner radius of the annulus
        outer_radius: Outer radius of the annulus
        
    Returns:
        numpy array: Mask where 0=inpaint region (ring), 255=keep region
    """
    mask = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255
    
    y, x = np.ogrid[:img_size, :img_size]
    
    # Calculate distance from center
    dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    
    # Create annular region (ring)
    annular_region = (dist_from_center >= inner_radius) & (dist_from_center <= outer_radius)
    
    # Set annular region to 0 (inpaint region)
    mask[annular_region] = 0
    
    return mask

def test_annular_masks():
    """Test the annular mask generation"""
    print("Testing annular mask generation...")
    
    # Create output directory
    os.makedirs("test_masks", exist_ok=True)
    
    # Test parameters
    img_size = 64
    center_y, center_x = 32, 32
    
    # Test different inner/outer radius combinations
    test_cases = [
        (4, 10),
        (6, 12),
        (8, 15),
        (2, 8),
        (10, 18)
    ]
    
    for inner_r, outer_r in test_cases:
        print(f"Creating annular mask with inner_r={inner_r}, outer_r={outer_r}")
        
        mask = create_annular_mask(img_size, center_y, center_x, inner_r, outer_r)
        
        # Save the mask
        im = Image.fromarray(mask)
        filename = f"test_masks/annular_{center_y}-{center_x}-{inner_r}-{outer_r}.png"
        im.save(filename)
        print(f"Saved: {filename}")
    
    print("Annular mask test completed successfully!")

if __name__ == "__main__":
    test_annular_masks()