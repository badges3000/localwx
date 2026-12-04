# localwx — Open-Data Weather & Meteorology Pipelines

Automated Python meteorological data processing, icosahedral GRIB2 regridding, and WebP map-rendering pipelines powering **[localwx.de](https://localwx.de)**.

`localwx` transforms raw public numerical weather prediction (NWP) and radar feeds from the German Weather Service (**DWD**) and **ECMWF** into lightweight, ready-to-render WebP map overlays and synoptic forecast charts via GitHub Actions.

---

## Pipelines & Workflows

| Pipeline | Script | Workflow & Schedule (UTC) | Description |
| :--- | :--- | :--- | :--- |
| **RADOLAN HD Radar & KONRAD3D** | `scripts/generate_radar.py` | `.github/workflows/update-radar.yml`<br>`4,19,34,49 * * * *` (every 15 min) | Downloads 5-minute DWD RADOLAN RV precipitation radar composites and KONRAD3D 3D thunderstorm cell tracking XML, reprojects and renders WebP radar loops. |
| **ICON-D2 Multi-Parameter Maps** | `scripts/generate_sigwx.py` | `.github/workflows/update-sigwx.yml`<br>`48 1,4,7,10,13,16,19,22 * * *` (every 3 h) | Decodes DWD Open Data `v1` native icosahedral GRIB2 (`CCSDS/AEC`) with `eccodes` and maps 542,040 cells directly to EPSG:3857 Web-Mercator lossless WebPs via `scipy.spatial.cKDTree` for 6 layers (`sigwx`, `precip_rate`, `wind`, `cape`, `rain`, `snow`), with automatic run fallback and upload protection. |
| **5-Day Europe Precipitation Trend** | `scripts/generate_europe_5d.py` | `.github/workflows/update-sigwx.yml` | Generates 120-hour (3 h step) European precipitation forecast overlays recolored to a high-contrast Turbo palette. |
| **15-Day Synoptic & Winter Charts** | `scripts/generate_synoptic.py` | `.github/workflows/update-synoptic.yml`<br>`45 3,9,15,21 * * *` (every 6 h) | Renders 1600×1000 WebP synoptic charts (`t850_gp`, `z500_mslp`, `jet300`, `t2m_wind`, `winter_overview`) up to `+360h` combining DWD ICON-EU `v1` (0.0625° via `cKDTree` regridding up to `+120h`) for Central Europe and global ECMWF IFS Open Data (0.25° up to `+360h`) for North Atlantic/Europe and extended Central Europe. |

---

## Repository Structure

```text
.
├── .github/
│   └── workflows/
│       ├── update-radar.yml       # 15-min RADOLAN HD & KONRAD3D pipeline
│       ├── update-sigwx.yml       # 3-hourly ICON-D2 + 5-day Europe trend pipeline
│       └── update-synoptic.yml    # 6-hourly 15-day synoptic charts pipeline
├── scripts/
│   ├── generate_radar.py          # RADOLAN HD radar & cell tracking renderer
│   ├── generate_sigwx.py          # ICON-D2 v1 icosahedral-to-Web-Mercator renderer
│   ├── generate_europe_5d.py      # 5-day Europe precipitation renderer
│   └── generate_synoptic.py       # Hybrid ECMWF IFS + DWD ICON-EU v1 synoptic renderer
├── requirements.txt               # Core Python dependencies
└── README.md
```

---

## Running Locally

### 1. System Libraries (Ubuntu / Debian)

DWD Open Data `v1` GRIB2 files use `CCSDS/AEC` packing (`DataRepresentationTemplate 42`), which requires `libaec0` alongside `libeccodes0`:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends libeccodes0 libaec0 libgeos-dev libproj-dev bzip2
```

### 2. Python Dependencies (Python 3.11+)

Install the base packages or the full set required across all scripts:

```bash
pip install -r requirements.txt
pip install scipy h5py matplotlib cartopy ecmwf-opendata
```

### 3. Execute Pipelines

When `FTP_SERVER`, `FTP_USERNAME`, and `FTP_PASSWORD` environment variables are not set, the scripts automatically skip the FTPS upload and write all generated `.webp` frames and `meta.json` / `manifest.json` files to `./dist/`:

```bash
# ICON-D2 single parameter (or --param all)
python scripts/generate_sigwx.py --param sigwx

# 5-day Europe precipitation trend
python scripts/generate_europe_5d.py

# RADOLAN HD radar & KONRAD3D storm cells
python scripts/generate_radar.py

# 15-day synoptic & winter overview charts
python scripts/generate_synoptic.py
```

---

## Data Sources & Attribution

- **Deutscher Wetterdienst (DWD) Open Data:** [opendata.dwd.de](https://opendata.dwd.de) — ICON-D2, ICON-EU (`v1` icosahedral GRIB2 feeds), RADOLAN RV, and KONRAD3D.
- **European Centre for Medium-Range Weather Forecasts (ECMWF):** Open Data IFS `0p25` via [`ecmwf-opendata`](https://github.com/ecmwf/ecmwf-opendata) (CC BY 4.0).

---

## License

Released under the **MIT License**. See the `LICENSE` file for details.
