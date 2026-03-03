#!/usr/bin/env python3
"""
Standalone script to generate comprehensive annular masks with different 
inner radii and thicknesses for astronomical inpainting.
"""

import numpy as np
from PIL import Image
import os
from pathlib import Path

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

def generate_comprehensive_annular_masks():
    """Generate comprehensive set of annular masks with various parameters"""
    
    print("Generating comprehensive annular mask library...")
    
    # Create output directory
    output_dir = "repaint_data/masks"
    os.makedirs(output_dir, exist_ok=True)
    
    # Image and positioning parameters
    img_size = 64
    r_start, r_end = 27, 36
    c_start, c_end = 28, 37
    
    total_masks = 0
    
    # 1. Systematic coverage with different inner radii and thicknesses
    print("1. Generating systematic thickness and inner radius combinations...")
    # Generate ALL combinations that might be needed
    inner_radii = list(range(1, 33))  # ALL radii from 1 to 32
    thicknesses = list(range(1, 16))  # ALL thicknesses from 1 to 15
    
    for inner_r in inner_radii:
        for thickness in thicknesses:
            outer_r = inner_r + thickness
            
            # Skip if outer radius is too large
            if outer_r > 32:  # Allow up to 32 pixel radius for 64x64 image
                continue
            
            # Generate masks for each position
            for r_idx in range(9):
                for c_idx in range(9):
                    center_y = r_start + r_idx
                    center_x = c_start + c_idx
                    
                    # Allow masks that partially extend outside bounds (more permissive)
                    # Just ensure the center and most of the mask is within bounds
                    if (center_y < 5 or center_y >= img_size - 5 or 
                        center_x < 5 or center_x >= img_size - 5 or 
                        outer_r > 35):  # Only skip if truly excessive
                        continue
                    
                    mask = create_annular_mask(img_size, center_y, center_x, inner_r, outer_r)
                    im = Image.fromarray(mask)
                    filename = f"{output_dir}/annular_{center_y}-{center_x}-{inner_r}-{outer_r}.png"
                    im.save(filename)
                    total_masks += 1
    
    # 2. Very thin rings (thickness = 1-2) with fine inner radius control
    print("2. Generating very thin rings...")
    for inner_r in range(2, 30):  # Extended to 30
        for thickness in [1, 2]:
            outer_r = inner_r + thickness
            if outer_r > 32:  # Allow up to 32
                continue
                
            for r_idx in range(9):
                for c_idx in range(9):
                    center_y = r_start + r_idx
                    center_x = c_start + c_idx
                    
                    if (center_y - outer_r >= 0 and center_y + outer_r < img_size and 
                        center_x - outer_r >= 0 and center_x + outer_r < img_size):
                        
                        # Check if this combination doesn't already exist
                        filename = f"{output_dir}/annular_{center_y}-{center_x}-{inner_r}-{outer_r}.png"
                        if not os.path.exists(filename):
                            mask = create_annular_mask(img_size, center_y, center_x, inner_r, outer_r)
                            im = Image.fromarray(mask)
                            im.save(filename)
                            total_masks += 1
    
    # 3. Thick rings (good for larger structures)
    print("3. Generating thick rings...")
    for thickness in [10, 12, 15, 18, 20, 22, 25, 28]:  # Added larger thicknesses
        for inner_r in [1, 2, 3, 4, 5, 6, 8]:  # More inner radii options
            outer_r = inner_r + thickness
            if outer_r > 32:  # Allow up to 32
                continue
                
            for r_idx in range(9):
                for c_idx in range(9):
                    center_y = r_start + r_idx
                    center_x = c_start + c_idx
                    
                    if (center_y - outer_r >= 0 and center_y + outer_r < img_size and 
                        center_x - outer_r >= 0 and center_x + outer_r < img_size):
                        
                        filename = f"{output_dir}/annular_{center_y}-{center_x}-{inner_r}-{outer_r}.png"
                        if not os.path.exists(filename):
                            mask = create_annular_mask(img_size, center_y, center_x, inner_r, outer_r)
                            im = Image.fromarray(mask)
                            im.save(filename)
                            total_masks += 1
    
    # 4. Medium thickness with systematic coverage
    print("4. Generating medium thickness systematic coverage...")
    for inner_r in range(1, 25):  # Extended range
        for thickness in range(3, 15):  # Extended thickness range
            outer_r = inner_r + thickness
            if outer_r > 32:  # Allow up to 32
                continue
                
            for r_idx in range(9):
                for c_idx in range(9):
                    center_y = r_start + r_idx
                    center_x = c_start + c_idx
                    
                    if (center_y - outer_r >= 0 and center_y + outer_r < img_size and 
                        center_x - outer_r >= 0 and center_x + outer_r < img_size):
                        
                        filename = f"{output_dir}/annular_{center_y}-{center_x}-{inner_r}-{outer_r}.png"
                        if not os.path.exists(filename):
                            mask = create_annular_mask(img_size, center_y, center_x, inner_r, outer_r)
                            im = Image.fromarray(mask)
                            im.save(filename)
                            total_masks += 1
    
    # 5. Generate specific large masks that might be needed
    print("5. Generating specific large masks...")
    specific_masks = [
        (27, 28, 30, 32),  # The one you need right now
        (27, 28, 28, 32),  # Alternative large masks
        (30, 31, 28, 32),
        (29, 30, 26, 32),
        (28, 29, 24, 32),
    ]
    
    for center_y, center_x, inner_r, outer_r in specific_masks:
        if (center_y - outer_r >= 0 and center_y + outer_r < img_size and 
            center_x - outer_r >= 0 and center_x + outer_r < img_size):
            
            filename = f"{output_dir}/annular_{center_y}-{center_x}-{inner_r}-{outer_r}.png"
            if not os.path.exists(filename):
                mask = create_annular_mask(img_size, center_y, center_x, inner_r, outer_r)
                im = Image.fromarray(mask)
                im.save(filename)
                total_masks += 1
                print(f"Generated specific large mask: {filename}")

    print(f"\n✓ Generated {total_masks} annular masks successfully!")
    
    # Generate summary of available combinations
    summary = {}
    mask_files = Path(output_dir).glob("annular_*.png")
    
    for mask_file in mask_files:
        parts = mask_file.stem.split('_')[1].split('-')  # annular_27-28-4-10.png -> ['27', '28', '4', '10']
        if len(parts) >= 4:
            inner_r = int(parts[2])
            outer_r = int(parts[3])
            thickness = outer_r - inner_r
            
            if inner_r not in summary:
                summary[inner_r] = set()
            summary[inner_r].add(thickness)
    
    print(f"\nSummary of available combinations:")
    print("Inner Radius -> Available Thicknesses")
    for inner_r in sorted(summary.keys()):
        thicknesses = sorted(summary[inner_r])
        print(f"  {inner_r:2d} -> {thicknesses}")
    
    print(f"\nMasks saved to: {output_dir}/")
    return total_masks

if __name__ == "__main__":
    generate_comprehensive_annular_masks()