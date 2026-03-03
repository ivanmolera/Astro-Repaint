#!/usr/bin/env python3
"""
Convert FITS file to NPY format for repaint processing
"""

import numpy as np
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy import units as u
import json
import argparse
from pathlib import Path

def extract_cutouts_from_fits(fits_path, output_npy_path, cutout_size=64, num_cutouts=1024):
    """
    Extract random cutouts from a FITS file and save as .npy
    
    Args:
        fits_path: Path to input FITS file
        output_npy_path: Path for output .npy file
        cutout_size: Size of square cutouts (default: 64)
        num_cutouts: Number of cutouts to extract (default: 1024)
    """
    
    print(f"Loading FITS file: {fits_path}")
    
    # Load FITS file
    with fits.open(fits_path) as hdul:
        data = hdul[0].data
        header = hdul[0].header
        
    print(f"FITS data shape: {data.shape}")
    print(f"FITS data type: {data.dtype}")
    
    # Handle different data dimensions
    if len(data.shape) == 3:
        # If 3D, take the first slice
        data = data[0]
    elif len(data.shape) == 4:
        # If 4D, take first slice of first two dimensions
        data = data[0, 0]
    
    print(f"Using 2D slice shape: {data.shape}")
    
    height, width = data.shape
    cutouts = []
    
    print(f"Extracting {num_cutouts} cutouts of size {cutout_size}x{cutout_size}")
    
    # Find the brightest pixel in the image to center cutouts on
    brightest_y, brightest_x = np.unravel_index(np.argmax(data), data.shape)
    print(f"Brightest pixel found at: ({brightest_y}, {brightest_x}) with value {data[brightest_y, brightest_x]:.6f}")
    
    margin = cutout_size // 2
    
    # Generate positions focused around the brightest pixel
    np.random.seed(42)  # For reproducible results
    
    for i in range(num_cutouts):
        if i == 0:
            # First cutout: exact brightest pixel location
            center_y = brightest_y
            center_x = brightest_x
        elif i < num_cutouts // 4:
            # First quarter: small offsets from brightest pixel
            center_y = brightest_y + np.random.randint(-cutout_size, cutout_size+1)
            center_x = brightest_x + np.random.randint(-cutout_size, cutout_size+1)
        else:
            # Rest: wider distribution but still biased toward brightest pixel
            center_y = np.random.normal(brightest_y, height//4)
            center_x = np.random.normal(brightest_x, width//4)
            
        # Ensure bounds
        center_y = max(margin, min(height - margin - 1, int(center_y)))
        center_x = max(margin, min(width - margin - 1, int(center_x)))
        
        # Extract cutout
        y_start = center_y - margin
        y_end = center_y + margin
        x_start = center_x - margin  
        x_end = center_x + margin
        
        cutout = data[y_start:y_end, x_start:x_end]
        
        # Ensure exact size (in case of edge effects)
        if cutout.shape != (cutout_size, cutout_size):
            print(f"Warning: Cutout {i} has shape {cutout.shape}, skipping")
            continue
            
        cutouts.append(cutout)
        
        if (i + 1) % 100 == 0:
            print(f"Extracted {i + 1}/{num_cutouts} cutouts")
    
    # Convert to numpy array
    cutouts_array = np.array(cutouts, dtype=np.float32)
    print(f"Final cutouts array shape: {cutouts_array.shape}")
    
    # Save as .npy
    np.save(output_npy_path, cutouts_array)
    print(f"Saved cutouts to: {output_npy_path}")
    
    # Print statistics
    print(f"Data statistics:")
    print(f"  Min value: {cutouts_array.min():.6f}")
    print(f"  Max value: {cutouts_array.max():.6f}")
    print(f"  Mean value: {cutouts_array.mean():.6f}")
    print(f"  Std value: {cutouts_array.std():.6f}")
    
    return cutouts_array

def create_batch_json(npy_files, output_json_path):
    """
    Create batch_source_full.json for the NPY files
    
    Args:
        npy_files: List of .npy file names (without .npy extension)
        output_json_path: Path for output JSON file
    """
    
    batch_dict = {}
    
    for i, npy_file in enumerate(npy_files):
        # For now, just use the first image (index "0") from each file
        # You can modify this to use multiple images per file
        batch_dict[str(i)] = ["0"]
    
    with open(output_json_path, 'w') as f:
        json.dump(batch_dict, f)
    
    print(f"Created batch JSON: {output_json_path}")
    print(f"Batch mapping: {batch_dict}")

def main():
    parser = argparse.ArgumentParser(description='Convert FITS file to NPY format for repaint')
    parser.add_argument('fits_file', help='Path to input FITS file')
    parser.add_argument('--output', '-o', default='data', help='Output directory (default: data)')
    parser.add_argument('--file_id', '-id', default='1', help='File ID for naming (default: 1)')
    parser.add_argument('--cutout_size', '-s', type=int, default=64, help='Cutout size (default: 64)')
    parser.add_argument('--num_cutouts', '-n', type=int, default=1024, help='Number of cutouts (default: 1024)')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)
    
    # Set output paths
    npy_path = output_dir / f"{args.file_id}.npy"
    json_path = output_dir / "batch_source_full.json"
    
    # Extract cutouts
    cutouts = extract_cutouts_from_fits(
        args.fits_file, 
        npy_path, 
        args.cutout_size, 
        args.num_cutouts
    )
    
    # Update or create batch JSON
    if json_path.exists():
        # Load existing JSON and add new file
        with open(json_path, 'r') as f:
            batch_dict = json.load(f)
        batch_dict[args.file_id] = ["0"]
        with open(json_path, 'w') as f:
            json.dump(batch_dict, f)
        print(f"Updated existing batch JSON with file ID {args.file_id}")
    else:
        # Create new JSON
        create_batch_json([args.file_id], json_path)

if __name__ == "__main__":
    main()