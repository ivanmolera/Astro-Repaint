#!/usr/bin/env python3
"""
Fix the missing batch_source_full.json file by reading the .npy files
and creating the proper mapping structure.
"""

import os
import numpy as np
import json
from pathlib import Path

data_dir = "data"
json_path = os.path.join(data_dir, "batch_source_full.json")

print("Scanning .npy files...")
npy_files = list(Path(data_dir).glob("*.npy"))
npy_files = [f for f in npy_files if f.name != "batch_source_full.json"]

print(f"Found {len(npy_files)} .npy files")

combined_dict = {}

for npy_file in npy_files:
    batch_id = npy_file.stem  # filename without extension
    
    # Load the numpy file to count entries
    try:
        data = np.load(npy_file)
        print(f"Processing {npy_file.name}: shape {data.shape}")
        
        # Each .npy file contains a batch of images
        # Create a list of indices for this batch
        num_images = data.shape[0] if len(data.shape) > 0 else 1
        indices = list(range(num_images))
        
        # Store as strings (matching the expected format)
        combined_dict[batch_id] = [str(i) for i in indices]
        
    except Exception as e:
        print(f"Error processing {npy_file}: {e}")
        continue

print(f"Generated mapping for {len(combined_dict)} batches")
print(f"Total images mapped: {sum(len(v) for v in combined_dict.values())}")

# Save the JSON file
with open(json_path, 'w') as f:
    json.dump(combined_dict, f, indent=2)

print(f"Saved {json_path}")

# Show a sample of the structure
sample_keys = list(combined_dict.keys())[:3]
for key in sample_keys:
    print(f"Batch {key}: {len(combined_dict[key])} images")