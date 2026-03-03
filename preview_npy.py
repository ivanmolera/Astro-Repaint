#!/usr/bin/env python3
"""
Quick preview of NPY cutout data
"""
import numpy as np
import matplotlib.pyplot as plt

# Load the NPY file
data = np.load('data/0.npy')
print(f"NPY data shape: {data.shape}")
print(f"Data type: {data.dtype}")
print(f"Data range: {data.min():.6f} to {data.max():.6f}")

# Show the first cutout (most likely to be centered)
if len(data) > 0:
    first_cutout = data[0]
    print(f"First cutout shape: {first_cutout.shape}")
    
    plt.figure(figsize=(8, 6))
    plt.imshow(first_cutout, cmap='Greys_r', origin='lower')
    plt.colorbar(label='Flux')
    plt.title('First NPY Cutout (Center-focused)')
    plt.xlabel('Pixel X')
    plt.ylabel('Pixel Y')
    
    # Add center crosshairs
    center_y, center_x = first_cutout.shape[0] // 2, first_cutout.shape[1] // 2
    plt.axhline(y=center_y, color='red', linestyle='--', alpha=0.7, linewidth=1)
    plt.axvline(x=center_x, color='red', linestyle='--', alpha=0.7, linewidth=1)
    
    plt.tight_layout()
    plt.savefig('npy_cutout_preview.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Preview saved as npy_cutout_preview.png")