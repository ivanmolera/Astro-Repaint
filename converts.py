python - <<'PY'
from astropy.table import Table

TILE = 102018211

# Template defines the column names create_batches.py expects
tmpl = Table.read("subset_id_tiles.fits")
print("Template columns:", tmpl.colnames)

mer_path = "catalogs/EUC_MER_FINAL-CAT_TILE102018211-CC66F6_20241018T214045.289017Z_00.00.fits"
mer = Table.read(mer_path)
print("MER columns (first 50):", mer.colnames[:50])

def pick(cols, candidates):
    # Try exact matches first, then substring matches
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    for cand in candidates:
        for c in cols:
            if cand.lower() in c.lower():
                return c
    raise RuntimeError(f"Could not find any of {candidates} in MER columns")

obj = pick(mer.colnames, ["object_id","source_id","id"])
ra  = pick(mer.colnames, ["ra","alpha_j2000","alphaj2000"])
dec = pick(mer.colnames, ["dec","delta_j2000","deltaj2000"])

print("Using columns:", {"obj": obj, "ra": ra, "dec": dec})

out = Table()
out[tmpl.colnames[0]] = mer[obj]
out[tmpl.colnames[1]] = mer[ra]
out[tmpl.colnames[2]] = mer[dec]
out[tmpl.colnames[3]] = [TILE] * len(mer)

outname = f"catalogs/id_tiles_{TILE}.fits"
out.write(outname, overwrite=True)
print("Wrote", outname, "rows:", len(out))
PY
