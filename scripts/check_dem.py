"""Verify the terrain raster and save a preview map.

Usage:
    python scripts/check_dem.py [path/to/dem.tif]
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import rasterio

path = sys.argv[1] if len(sys.argv) > 1 else "data/dem/chimyon_srtm30.tif"

with rasterio.open(path) as ds:
    elev = ds.read(1).astype(float)
    if ds.nodata is not None:
        elev[elev == ds.nodata] = np.nan
    b = ds.bounds
    print(f"CRS      : {ds.crs}")
    print(f"Bounds   : lon {b.left:.4f}..{b.right:.4f}, lat {b.bottom:.4f}..{b.top:.4f}")
    print(f"Size     : {elev.shape[1]} x {elev.shape[0]} px")
    print(f"Elevation: {np.nanmin(elev):.0f} .. {np.nanmax(elev):.0f} m")
    print(f"No-data  : {int(np.isnan(elev).sum())} px")

plt.figure(figsize=(7, 6))
plt.imshow(elev, extent=[b.left, b.right, b.bottom, b.top], cmap="terrain")
plt.colorbar(label="Elevation (m)")
plt.xlabel("Longitude (°)")
plt.ylabel("Latitude (°)")
plt.title("Chimgan–Charvak terrain, SRTM GL1 30 m")
plt.savefig("figures/dem_preview.png", dpi=200, bbox_inches="tight")
print("Saved figures/dem_preview.png")
