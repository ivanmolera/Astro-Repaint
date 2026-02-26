#!/usr/bin/env python3
"""
Script to download Euclid tiles catalog for a given astronomical object or coordinates.

IMPORTANT: This script requires astroquery to be installed.
Install with: pip install astroquery

Usage:
    python download_euclid_tiles.py --target "NGC 6505" --radius 0.1
    python download_euclid_tiles.py --coords 267.73 25.87 --radius 0.2

Alternative manual approach if astroquery is not available:
1. Go to https://irsa.ipac.caltech.edu/applications/DUST/
2. Search for your target coordinates
3. Look for Euclid data products
4. Download the relevant catalog files manually
"""

import argparse
import os
import sys

try:
    from astroquery.ipac.irsa import Irsa
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    import astropy.units as u
    from astropy.utils.data import download_file
    import warnings
    ASTROQUERY_AVAILABLE = True
except ImportError as e:
    print(f"Required packages not available: {e}")
    print("Please install astroquery and astropy:")
    print("pip install astroquery astropy")
    print("\nAlternatively, you can download Euclid catalogs manually from:")
    print("https://irsa.ipac.caltech.edu/applications/DUST/")
    ASTROQUERY_AVAILABLE = False

def get_coordinates(target=None, ra=None, dec=None):
    """Get SkyCoord object from target name or coordinates."""
    if target:
        print(f"Resolving coordinates for: {target}")
        coord = SkyCoord.from_name(target)
        print(f"Found coordinates: RA={coord.ra.deg:.6f}°, DEC={coord.dec.deg:.6f}°")
    elif ra is not None and dec is not None:
        coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg)
        print(f"Using provided coordinates: RA={ra}°, DEC={dec}°")
    else:
        raise ValueError("Either --target or both --coords (RA DEC) must be provided")
    
    return coord

def create_manual_instructions(tile_id, coord, output_dir):
    """Create manual download instructions when automatic download fails."""
    print(f"\n=== MANUAL DOWNLOAD INSTRUCTIONS ===")
    print(f"Tile ID found: {tile_id}")
    print(f"Coordinates: RA={coord.ra.deg:.6f}°, DEC={coord.dec.deg:.6f}°")
    print(f"\nTo manually download the catalog for tile {tile_id}:")
    print(f"1. Go to: https://irsa.ipac.caltech.edu/")
    print(f"2. Navigate to 'Catalogs' → 'Euclid'")
    print(f"3. Search for tile: {tile_id}")
    print(f"4. Look for files matching: EUC_MER_FINAL-CAT_TILE{tile_id}*.fits")
    print(f"5. Download to your '{output_dir}/' directory")
    
    print(f"\nAlternative direct search:")
    print(f"https://irsa.ipac.caltech.edu/applications/DUST/")
    print(f"Search coordinates: {coord.ra.deg:.6f}, {coord.dec.deg:.6f}")
    print(f"Look for Euclid MER Final Catalog products")
    
    return None, None

def query_euclid_catalogs(coord, radius_arcmin=0.2):
    """Query Euclid catalogs using different methods."""
    search_radius = radius_arcmin * u.arcmin
    print(f"Searching with radius: {search_radius}")
    
    # Method 1: Try SIA query for Euclid MER mosaics (as used in get_mosaic.py)
    print("Attempting SIA query for Euclid MER mosaics...")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sia_results = Irsa.query_sia(
                pos=(coord, search_radius), 
                collection="euclid_DpdMerBksMosaic"
            )
        
        if len(sia_results) > 0:
            print(f"Found {len(sia_results)} mosaic entries via SIA")
            return sia_results, "sia"
        else:
            print("No results from MER mosaics SIA query")
            
    except Exception as e:
        print(f"SIA query for mosaics failed: {e}")
    
    # Method 2: Try SIA query for Euclid catalogs with different collection names
    euclid_collections = [
        "euclid_DpdMerFinalCatalog",
        "euclid_DpdMerCatalog", 
        "euclid_MerCatalog",
        "euclid_catalog"
    ]
    
    for collection in euclid_collections:
        print(f"Trying SIA query with collection: {collection}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sia_results = Irsa.query_sia(
                    pos=(coord, search_radius), 
                    collection=collection
                )
            
            if len(sia_results) > 0:
                print(f"Found {len(sia_results)} entries via SIA with {collection}")
                return sia_results, "sia"
                
        except Exception as e:
            print(f"SIA query for {collection} failed: {e}")
    
    # Method 3: Try larger search radius for mosaics
    print("Trying larger search radius (5 arcmin) for mosaics...")
    try:
        large_radius = 5 * u.arcmin
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sia_results = Irsa.query_sia(
                pos=(coord, large_radius), 
                collection="euclid_DpdMerBksMosaic"
            )
        
        if len(sia_results) > 0:
            print(f"Found {len(sia_results)} mosaic entries with larger radius")
            return sia_results, "sia"
            
    except Exception as e:
        print(f"Large radius SIA query failed: {e}")
    
    return None, None

def download_catalog(results, method, coord, output_dir="catalogs"):
    """Download the catalog file based on query results."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")
    
    if method == "sia":
        # Extract tile information from SIA results
        first_result = results[0]
        print(f"Processing SIA result: {first_result['obs_id']}")
        
        # Extract tile ID (typically first 9 characters)
        obs_id = first_result['obs_id']
        tile_id = obs_id[:9] if len(obs_id) >= 9 else obs_id
        print(f"Found tile ID: {tile_id}")
        
        # If this is a mosaic result, we need to look for the corresponding catalog
        if 'access_url' in first_result.colnames:
            file_url = first_result['access_url']
            
            # Check if this is a mosaic file (contains MOSAIC or BKSUB)
            if 'MOSAIC' in file_url.upper() or 'BKSUB' in file_url.upper():
                print("Found mosaic file, now searching for corresponding catalog...")
                
                # Method 1: Try direct SIA query for catalogs in this tile
                catalog_collections = [
                    "euclid_DpdMerFinalCatalog",
                    "euclid_DpdMerCatalog",
                    "euclid_MerCatalog"
                ]
                
                catalog_url = None
                for collection in catalog_collections:
                    try:
                        print(f"Searching for catalogs in collection: {collection}")
                        catalog_results = Irsa.query_sia(
                            pos=(coord, 10 * u.arcmin),  # Larger radius
                            collection=collection
                        )
                        
                        # Look for catalog entries matching this tile
                        for row in catalog_results:
                            if tile_id in row['obs_id'] and 'FINAL-CAT' in row['obs_id']:
                                catalog_url = row['access_url']
                                print(f"Found matching catalog: {row['obs_id']}")
                                break
                        
                        if catalog_url:
                            break
                            
                    except Exception as e:
                        print(f"Catalog search in {collection} failed: {e}")
                
                # Method 2: If no catalog found, construct URL based on tile structure
                if not catalog_url:
                    print("No catalog found via SIA, attempting URL construction...")
                    # Based on your existing catalog files pattern
                    base_url = file_url.replace(file_url.split('/')[-1], '')  # Remove filename
                    # Try different catalog file patterns
                    potential_patterns = [
                        f"EUC_MER_FINAL-CAT_TILE{tile_id}*.fits",
                        f"*FINAL-CAT*{tile_id}*.fits"
                    ]
                    
                    print(f"Catalog might be at: {base_url}")
                    print("Manual download recommended - see output below")
                    
                    # For now, skip downloading the large mosaic file
                    print(f"Skipping {file_url.split('/')[-1]} (large mosaic file)")
                    return create_manual_instructions(tile_id, coord, output_dir)
                    
            else:
                catalog_url = file_url
            
            print(f"Downloading from URL: {catalog_url}")
            
            try:
                # Download the file
                local_file = download_file(
                    catalog_url,
                    cache=True,
                    show_progress=True,
                    pkgname='astroquery'
                )
                
                # Determine file type and create appropriate output name
                if 'MOSAIC' in catalog_url.upper():
                    output_filename = f"EUC_MER_MOSAIC_TILE{tile_id}.fits"
                else:
                    output_filename = f"EUC_MER_FINAL-CAT_TILE{tile_id}.fits"
                    
                output_path = os.path.join(output_dir, output_filename)
                
                # Read and write to ensure proper format
                catalog_table = Table.read(local_file)
                catalog_table.write(output_path, format='fits', overwrite=True)
                
                print(f"Successfully downloaded to: {output_path}")
                print(f"File contains {len(catalog_table)} entries")
                
                return output_path, catalog_table
                
            except Exception as e:
                print(f"Failed to download file: {e}")
                return None, None
        else:
            print("No access_url found in SIA results")
            return None, None
    
    elif method == "region":
        # Save the region query results directly
        output_filename = f"region_catalog_{coord.ra.deg:.6f}_{coord.dec.deg:.6f}.fits"
        output_path = os.path.join(output_dir, output_filename)
        
        results.write(output_path, format='fits', overwrite=True)
        print(f"Saved region query results to: {output_path}")
        print(f"Catalog contains {len(results)} sources")
        
        return output_path, results
    
    return None, None

def main():
    if not ASTROQUERY_AVAILABLE:
        print("\nManual coordinates lookup for NGC 6505:")
        print("RA: 267.73125° (17h 50m 55.5s)")  
        print("DEC: +25.8675° (+25° 52' 03\")")
        print("\nTo manually download the catalog:")
        print("1. Visit https://irsa.ipac.caltech.edu/")
        print("2. Go to 'Catalogs' > 'Euclid'")
        print("3. Search around RA=267.73125, DEC=25.8675 with radius ~0.1 arcmin")
        print("4. Download the resulting catalog file to your 'catalogs/' directory")
        return 1
        
    parser = argparse.ArgumentParser(description='Download Euclid tiles catalog')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--target', '-t', type=str, 
                      help='Target name (e.g., "NGC 6505")')
    group.add_argument('--coords', '-c', nargs=2, type=float, metavar=('RA', 'DEC'),
                      help='RA and DEC coordinates in degrees')
    
    parser.add_argument('--radius', '-r', type=float, default=0.2,
                       help='Search radius in arcminutes (default: 0.2)')
    parser.add_argument('--output-dir', '-o', type=str, default='catalogs',
                       help='Output directory (default: catalogs)')
    
    args = parser.parse_args()
    
    try:
        # Get coordinates
        if args.target:
            coord = get_coordinates(target=args.target)
        else:
            coord = get_coordinates(ra=args.coords[0], dec=args.coords[1])
        
        # Query for catalogs
        results, method = query_euclid_catalogs(coord, args.radius)
        
        if results is None:
            print("No catalog data found for the specified target/coordinates.")
            print("You may need to:")
            print("1. Check if the target is in the Euclid survey area")
            print("2. Increase the search radius")
            print("3. Verify the target name or coordinates")
            return 1
        
        # Download the catalog
        output_path, catalog_table = download_catalog(results, method, coord, args.output_dir)
        
        if output_path:
            print(f"\nSuccess! Catalog downloaded to: {output_path}")
            if catalog_table is not None:
                print(f"Available columns: {catalog_table.colnames[:10]}...")  # Show first 10 columns
            
            # Show usage example
            print(f"\nTo use this catalog with your cutout:")
            print(f"cutout_out = Euclid.get_cutout(")
            print(f"    file_path='{output_path}',")
            if args.target:
                print(f"    coordinate='{args.target}',")
            else:
                print(f"    coordinate=SkyCoord({args.coords[0]}, {args.coords[1]}, unit='deg'),")
            print(f"    radius={args.radius} * u.arcmin,")
            print(f"    output_file='cutout.fits',")
            print(f"    instrument='None',")
            print(f"    id='None'")
            print(f")")
        else:
            print("Failed to download catalog")
            return 1
            
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())