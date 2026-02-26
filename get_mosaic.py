from astroquery.ipac.irsa import Irsa
from astropy.coordinates import SkyCoord
import astropy.units as u

# 1) choose a target
# coord = SkyCoord.from_name("NGC 253")  # may or may not be in Q1
coord = SkyCoord(58.6, -51.5, unit="deg")  # example near your current tile

search_radius = 5 * u.arcmin

# 2) query Euclid Q1 MER mosaics
tbl = Irsa.query_sia(pos=(coord, search_radius), collection="euclid_DpdMerBksMosaic")

# 3) keep science images; select VIS
science = tbl[tbl["dataproduct_subtype"] == "science"]
vis = science[science["energy_bandpassname"] == "VIS"]

print(vis["obs_id", "access_url", "access_estsize"][:5])

# 4) tile id is first 9 chars of obs_id (as in IRSA tutorial)
tile_id = vis["obs_id"][0][:9]
print("Tile:", tile_id)
print("VIS URL:", vis["access_url"][0])
