# Data

Large files are **not tracked** in git. Download them into the folders below.

## 1. AERPAW Air-to-Air channel sounding dataset → `data/raw/`

- Source: Dryad, doi:[10.5061/dryad.z34tmpgws](https://doi.org/10.5061/dryad.z34tmpgws)
- File: `DATASET.tar.gz` (~2 GB) and `README.md`
- Content: air-to-air channel measurements between two UAVs, sub-6 GHz,
  AERPAW Lake Wheeler testbed (North Carolina, USA)
- Extract: `tar -xzf DATASET.tar.gz`
- Then run `python scripts/inspect_aerpaw.py > results/inspect.txt`

Processed output: `data/processed/a2a.csv` with columns
`time, tx_lat, tx_lon, tx_alt, rx_lat, rx_lon, rx_alt, d, prx_db (or snr_db), freq`.

## 2. Terrain → `data/dem/chimyon_srtm30.tif`

- Source: NASA SRTM GL1 (30 m), distributed by OpenTopography,
  doi:[10.5069/G9445JDF](https://doi.org/10.5069/G9445JDF)
- Area: Chimgan–Charvak, Tashkent region, Uzbekistan
  (lon 69.95–70.12, lat 41.48–41.62)
- Format: GeoTIFF, EPSG:4326, 612 × 504 px, elevation 812–3280 m
- Check: `python scripts/check_dem.py`

## Citations

See [`../references/data.bib`](../references/data.bib).
