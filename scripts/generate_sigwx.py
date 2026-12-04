#!/usr/bin/env python3
"""
DWD ICON-D2 Multi-Parameter Modellkarten Generator & Uploader (localwx PRO)
===========================================================================
Ultra-schneller paralleler Downloader & Vektorisierter Renderer für DWD ICON-D2
GRIB2-Vorhersagen mit automatischem FTPS-Upload zu netcup.

Unterstützte Parameter:
1. sigwx: 🌩️ Wetter-Phänomene (14 meteorologische Kategorien)
2. wind:  🌬️ 48h Spitzen-Windböen (km/h)
3. cape:  ⚡ Unwetter- & Gewitterpotenzial (J/kg)
4. rain:  🌧️ Akkumulierte 48h Regensummen (mm / l/m²)
5. snow:  ❄️ Neuschneemenge (cm)
"""

import os
import sys
import json
import time
import bz2
import argparse
import urllib.request
import urllib.error
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from PIL import Image
import ftplib
import ssl

try:
    import eccodes
    ECCODES_AVAILABLE = True
except ImportError:
    ECCODES_AVAILABLE = False

try:
    from scipy.spatial import cKDTree
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


# ==============================================================================
# PARAMETER- & FARBSKALEN-DEFINITIONEN
# ==============================================================================

# 1. Wetter-Phänomene Farbskala (14 Klassen)
SIGWX_COLOR_MAP = {
    'transparent': (0, 0, 0, 0),
    'fog': (234, 179, 8, 200),               # Bodennebel (#eab308)
    'fog_frost': (180, 83, 9, 215),           # Eisnebel / Reif (#b45309)
    'rain_light': (74, 222, 128, 210),        # Leichter Regen (#4ade80)
    'rain_medium': (22, 163, 74, 225),        # Mäßiger Regen (#16a34a)
    'rain_heavy': (6, 95, 70, 240),           # Starkregen (#065f46)
    'freezing_rain_light': (244, 63, 94, 225),# Glatteisregen (#f43f5e)
    'freezing_rain_heavy': (159, 18, 57, 240),# Schweres Glatteis (#9f1239)
    'sleet_light': (251, 146, 60, 215),       # Schneeregen (#fb923c)
    'sleet_heavy': (194, 65, 12, 230),        # Nassschnee (#c2410c)
    'snow_light': (56, 189, 248, 210),        # Leichter Schnee (#38bdf8)
    'snow_medium': (37, 99, 235, 225),        # Schneefall (#2563eb)
    'snow_heavy': (30, 27, 75, 245),          # Starker Schnee (#1e1b4b)
    'thunder_medium': (192, 132, 252, 230),   # Gewitter (#c084fc)
    'thunder_heavy': (126, 34, 206, 245),     # Unwetter / Hagel (#7e22ce)
}

PARAM_CONFIGS = {
    'sigwx': {
        'dwd_var': 'ww',
        'folder': 'sigwx',
        'title': 'Signifikantes Wetter',
        'unit': '14 Kategorien',
        'scale_type': 'sigwx'
    },
    'wind': {
        'dwd_var': 'vmax_10m',
        'folder': 'wind',
        'title': 'Spitzen-Windböen',
        'unit': 'km/h',
        'scale_type': 'wind'
    },
    'cape': {
        'dwd_var': 'cape_ml',
        'folder': 'cape',
        'title': 'Unwetter- & Gewitterpotenzial',
        'unit': 'J/kg',
        'scale_type': 'cape'
    },
    'precip_rate': {
        'dwd_var': 'tot_prec',
        'folder': 'precip_rate',
        'title': '48h Niederschlagsvorhersage (stündlich)',
        'unit': 'mm/h',
        'scale_type': 'precip_rate'
    },
    'rain': {
        'dwd_var': 'tot_prec',
        'folder': 'rain',
        'title': 'Akkumulierte Regensummen',
        'unit': 'mm',
        'scale_type': 'rain'
    },
    'snow': {
        'dwd_var': 'snow_gsp+snow_con',
        'folder': 'snow',
        'title': 'Neuschneemenge',
        'unit': 'cm',
        'scale_type': 'snow'
    }
}

DWD_BASE_URL = "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p"


def _build_dwd_v1_url(run_date, step, var="ww"):
    """
    Erzeugt die DWD Open Data v1 URL für ICON-D2 (natives Ikosaeder-Gitter, unkomprimiertes GRIB2).
    Beispiel: .../v1/m/icon-d2/p/WW/r/2026-12-04T09%3A00/s/PT001H00M.grib2
    """
    param_upper = var.upper()
    run_iso = run_date.strftime("%Y-%m-%dT%H%%3A00")
    return f"{DWD_BASE_URL}/{param_upper}/r/{run_iso}/s/PT{step:03d}H00M.grib2"


def _dwd_file_exists(run_date, step, var="ww", timeout=10):
    """
    Prüft per HTTP-HEAD, ob eine bestimmte DWD ICON-D2 v1 GRIB2-Datei auf dem Server existiert.
    """
    url = _build_dwd_v1_url(run_date, step, var)
    try:
        req = urllib.request.Request(
            url,
            method='HEAD',
            headers={'User-Agent': 'localwx-MultiModel-Generator/3.0'}
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def get_latest_model_run(probe_vars=None, max_lookback_runs=8):
    """
    Ermittelt den neuesten tatsächlich verfügbaren ICON-D2 Modell-Lauf auf dem DWD Open Data v1 Server.
    Prüft zuerst auf vollständige 48h-Läufe (CLAT/CLON + Step 001 & Step 048) und fällt bei Verzögerungen
    oder Ausfällen automatisch in 3h-Schritten (bis 24h zurück) auf den letzten verfügbaren Lauf zurück.
    """
    if not probe_vars:
        probe_vars = ['ww', 'tot_prec']

    now = datetime.now(timezone.utc)
    # Starte beim neuesten theoretisch möglichen Lauf (~45 Min nach Laufstart);
    # unvollständige Läufe werden durch die HEAD-Prüfung sicher übersprungen.
    check_time = now - timedelta(minutes=45)
    latest_run_hour = (check_time.hour // 3) * 3
    latest_run_date = check_time.replace(hour=latest_run_hour, minute=0, second=0, microsecond=0)

    candidates = []
    for i in range(max_lookback_runs):
        run_date = latest_run_date - timedelta(hours=3 * i)
        date_str = run_date.strftime("%Y%m%d")
        hour_str = f"{run_date.hour:02d}"
        candidates.append((date_str, hour_str, run_date))

    # Durchgang 1: Vollständiger 48h-Lauf inkl. Gitterkoordinaten (CLAT/CLON)
    for idx, (date_str, hour_str, run_date) in enumerate(candidates):
        if (
            _dwd_file_exists(run_date, 0, 'CLAT') and
            _dwd_file_exists(run_date, 0, 'CLON') and
            all(
                _dwd_file_exists(run_date, 1, v) and
                _dwd_file_exists(run_date, 48, v)
                for v in probe_vars
            )
        ):
            if idx > 0:
                print(f"⚠️ Erwarteter DWD-Lauf nicht verfügbar – nutze Fallback-Lauf: {date_str} {hour_str}:00 UTC")
            return date_str, hour_str, run_date
        print(f"ℹ️ DWD-Lauf {date_str} {hour_str}z nicht vollständig verfügbar (48h-Check), prüfe älteren Lauf...")

    # Durchgang 2: Teil-Lauf mit mindestens 24h Vorhersagehorizont
    for date_str, hour_str, run_date in candidates:
        if (
            _dwd_file_exists(run_date, 0, 'CLAT') and
            _dwd_file_exists(run_date, 0, 'CLON') and
            all(
                _dwd_file_exists(run_date, 1, v) and
                _dwd_file_exists(run_date, 24, v)
                for v in probe_vars
            )
        ):
            print(f"⚠️ Nur Teil-Lauf (≥24h) verfügbar – nutze Fallback-Lauf: {date_str} {hour_str}:00 UTC")
            return date_str, hour_str, run_date

    return None, None, None


def download_dwd_file(date_str, hour_str, step, var="ww", temp_dir="./tmp_grib", run_date=None):
    """
    Lädt eine einzelne DWD ICON-D2 v1 GRIB2-Datei direkt herunter (kein .bz2 mehr im v1-Schema).
    """
    os.makedirs(temp_dir, exist_ok=True)
    if run_date is None:
        run_date = datetime.strptime(f"{date_str}{hour_str}", "%Y%m%d%H").replace(tzinfo=timezone.utc)

    step_str = f"{step:03d}"
    file_name = f"icon-d2_{date_str}{hour_str}_{step_str}_{var.lower()}.grib2"
    grib_path = os.path.join(temp_dir, file_name)

    if os.path.exists(grib_path) and os.path.getsize(grib_path) > 1000:
        return grib_path

    url = _build_dwd_v1_url(run_date, step, var)

    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'localwx-MultiModel-Generator/3.0'})
            with urllib.request.urlopen(req, timeout=25) as response:
                raw_data = response.read()
            if url.endswith('.bz2'):
                raw_data = bz2.decompress(raw_data)
            with open(grib_path, 'wb') as out_file:
                out_file.write(raw_data)
            return grib_path
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == 0:
                time.sleep(0.5)
        except Exception:
            if attempt == 0:
                time.sleep(0.5)
    return None


# ==============================================================================
# VEKTORISIERTE FARB-TRANSFORMATIONEN (NUMPY ACCELERATED)
# ==============================================================================

def clean_grib_grid(grid_2d, max_valid=10000.0, min_valid=0.0):
    """
    Bereinigt das GRIB2-Gitter von DWD Missing-Values (z.B. 9999, 1e20), NaNs und Infs.
    Punkte außerhalb des Modell-Gebiets werden transparent (0).
    """
    arr = np.nan_to_num(grid_2d, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.where((arr > max_valid) | (arr < min_valid), 0.0, arr)
    return arr


def colorize_sigwx(grid_2d):
    """Färbt die diskreten DWD Wetterzustandscodes (0-99) ein."""
    clean_val = clean_grib_grid(grid_2d, max_valid=99.0, min_valid=0.0)
    h, w = clean_val.shape

    # Erzeuge Lookup-Array für Codes 0 bis 100
    lut = np.zeros((101, 4), dtype=np.uint8)
    
    for val in range(101):
        if val in [40, 41, 42, 43, 44, 45, 46, 47, 48]:
            lut[val] = SIGWX_COLOR_MAP['fog']
        elif val == 49:
            lut[val] = SIGWX_COLOR_MAP['fog_frost']
        elif val in [50, 51, 52, 53, 58, 60, 61, 80]:
            lut[val] = SIGWX_COLOR_MAP['rain_light']
        elif val in [54, 55, 62, 63, 81]:
            lut[val] = SIGWX_COLOR_MAP['rain_medium']
        elif val in [64, 65, 82]:
            lut[val] = SIGWX_COLOR_MAP['rain_heavy']
        elif val in [56, 66]:
            lut[val] = SIGWX_COLOR_MAP['freezing_rain_light']
        elif val in [57, 67]:
            lut[val] = SIGWX_COLOR_MAP['freezing_rain_heavy']
        elif val in [68, 83]:
            lut[val] = SIGWX_COLOR_MAP['sleet_light']
        elif val in [69, 84]:
            lut[val] = SIGWX_COLOR_MAP['sleet_heavy']
        elif val in [70, 71, 77, 85]:
            lut[val] = SIGWX_COLOR_MAP['snow_light']
        elif val in [72, 73]:
            lut[val] = SIGWX_COLOR_MAP['snow_medium']
        elif val in [74, 75, 76, 86]:
            lut[val] = SIGWX_COLOR_MAP['snow_heavy']
        elif val in [87, 88, 89, 90, 95]:
            lut[val] = SIGWX_COLOR_MAP['thunder_medium']
        elif val in [96, 97, 98, 99]:
            lut[val] = SIGWX_COLOR_MAP['thunder_heavy']

    clipped = np.clip(clean_val.astype(int), 0, 100)
    return lut[clipped]


def colorize_wind(grid_2d):
    """
    Spitzenwindböen: Umrechnung von m/s in km/h (* 3.6).
    Schwellenwerte von 30 km/h bis > 120 km/h.
    """
    # Filtere unphysikalische Werte und DWD Missing-Values (9999, 1e20) heraus
    clean_ms = clean_grib_grid(grid_2d, max_valid=120.0, min_valid=0.0) # max 120 m/s = 432 km/h
    kmh = clean_ms * 3.6
    h, w = kmh.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # < 30 km/h = Transparent
    # 30-45 km/h = Sanftes Türkisgrün
    mask = (kmh >= 30) & (kmh < 45)
    rgba[mask] = [52, 211, 153, 160]

    # 45-60 km/h = Gelb (starker Wind / Bft 6-7)
    mask = (kmh >= 45) & (kmh < 60)
    rgba[mask] = [250, 204, 21, 200]

    # 60-75 km/h = Orange (stürmische Böen / Bft 8)
    mask = (kmh >= 60) & (kmh < 75)
    rgba[mask] = [251, 146, 60, 220]

    # 75-90 km/h = Kräftiges Rot (Sturmböen / Bft 9-10)
    mask = (kmh >= 75) & (kmh < 90)
    rgba[mask] = [239, 68, 68, 235]

    # 90-105 km/h = Dunkelrot (schwere Sturmböen / Bft 10-11)
    mask = (kmh >= 90) & (kmh < 105)
    rgba[mask] = [185, 28, 28, 245]

    # 105-120 km/h = Magenta / Violett (orkanartige Böen / Bft 11-12)
    mask = (kmh >= 105) & (kmh < 120)
    rgba[mask] = [192, 38, 211, 250]

    # > 120 km/h = Pink/Weiß (Orkanböen / Bft 12+) mit Obergrenze
    mask = (kmh >= 120) & (kmh <= 450)
    rgba[mask] = [244, 114, 182, 255]

    return rgba


def colorize_cape(grid_2d):
    """
    Unwetter- & Gewitterenergie (CAPE in J/kg).
    """
    cape = clean_grib_grid(grid_2d, max_valid=8000.0, min_valid=0.0)
    h, w = cape.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # 100 - 350 J/kg = Zartes Gelbgrün (geringe Labilität)
    mask = (cape >= 100) & (cape < 350)
    rgba[mask] = [163, 230, 53, 160]

    # 350 - 800 J/kg = Gelb (mäßige Gewittergefahr)
    mask = (cape >= 350) & (cape < 800)
    rgba[mask] = [250, 204, 21, 200]

    # 800 - 1500 J/kg = Warmes Orange (erhöhte Unwettergefahr / Starkregen)
    mask = (cape >= 800) & (cape < 1500)
    rgba[mask] = [249, 115, 22, 225]

    # 1500 - 2500 J/kg = Kräftiges Rot (hohe Unwettergefahr / Hagel)
    mask = (cape >= 1500) & (cape < 2500)
    rgba[mask] = [220, 38, 38, 245]

    # > 2500 J/kg = Magenta / Violett (Extremes Schwergewitter-Potenzial) mit Obergrenze
    mask = (cape >= 2500) & (cape <= 8000)
    rgba[mask] = [147, 51, 234, 255]

    return rgba


def colorize_precip_rate(grid_2d):
    """
    Stündliche Niederschlagsrate in mm/h mit Google Turbo-Farbskala:
    0.1 - 0.5 mm/h: Saphirblau / Indigo
    0.5 - 2.5 mm/h: Cyan / Türkis
    2.5 - 5.0 mm/h: Frisches Lime-Grün
    5.0 - 10.0 mm/h: Vivid Gold / Gelb
    10.0 - 25.0 mm/h: Leuchtendes Orange-Rot
    > 25.0 mm/h: Magenta / Tiefviolett
    """
    precip = clean_grib_grid(grid_2d, max_valid=300.0, min_valid=0.0)
    h, w = precip.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # 0.1 - 0.5 mm/h = Saphirblau / Indigo
    mask = (precip >= 0.1) & (precip < 0.5)
    rgba[mask] = [59, 130, 246, 170]

    # 0.5 - 2.5 mm/h = Cyan / Türkis
    mask = (precip >= 0.5) & (precip < 2.5)
    rgba[mask] = [6, 182, 212, 210]

    # 2.5 - 5.0 mm/h = Frisches Lime-Grün
    mask = (precip >= 2.5) & (precip < 5.0)
    rgba[mask] = [34, 197, 94, 235]

    # 5.0 - 10.0 mm/h = Vivid Gold / Gelb
    mask = (precip >= 5.0) & (precip < 10.0)
    rgba[mask] = [234, 179, 8, 250]

    # 10.0 - 25.0 mm/h = Leuchtendes Orange-Rot
    mask = (precip >= 10.0) & (precip < 25.0)
    rgba[mask] = [249, 115, 22, 255]

    # > 25.0 mm/h = Magenta / Tiefviolett
    mask = (precip >= 25.0) & (precip <= 300.0)
    rgba[mask] = [217, 70, 239, 255]

    return rgba


def colorize_rain(grid_2d):
    """
    Akkumulierte 48h Niederschlagssumme (mm / l/m²).
    """
    rain = clean_grib_grid(grid_2d, max_valid=1000.0, min_valid=0.0)
    h, w = rain.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # 0.5 - 2 mm = Hauchzartes Hellblau
    mask = (rain >= 0.5) & (rain < 2.0)
    rgba[mask] = [186, 230, 253, 140]

    # 2 - 10 mm = Türkisgrün
    mask = (rain >= 2.0) & (rain < 10.0)
    rgba[mask] = [52, 211, 153, 180]

    # 10 - 20 mm = Saftiges Grün
    mask = (rain >= 10.0) & (rain < 20.0)
    rgba[mask] = [22, 163, 74, 210]

    # 20 - 35 mm = Bernstein / Gelb
    mask = (rain >= 20.0) & (rain < 35.0)
    rgba[mask] = [234, 179, 8, 230]

    # 35 - 50 mm = Orange
    mask = (rain >= 35.0) & (rain < 50.0)
    rgba[mask] = [234, 88, 12, 240]

    # 50 - 75 mm = Kräftiges Rot (Dauerregen / Überflutung)
    mask = (rain >= 50.0) & (rain < 75.0)
    rgba[mask] = [220, 38, 38, 245]

    # > 75 mm = Violett / Magenta (Extremer Starkregen) mit Obergrenze
    mask = (rain >= 75.0) & (rain <= 1000.0)
    rgba[mask] = [126, 34, 206, 255]

    return rgba


def colorize_snow(grid_2d):
    """
    Akkumulierter Neuschnee in cm.
    """
    snow = clean_grib_grid(grid_2d, max_valid=500.0, min_valid=0.0) # in kg/m² (~cm bei Dichte 100)
    h, w = snow.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # 0.5 - 2 cm = Zartes Cyan
    mask = (snow >= 0.5) & (snow < 2.0)
    rgba[mask] = [125, 211, 252, 170]

    # 2 - 5 cm = Hellblau
    mask = (snow >= 2.0) & (snow < 5.0)
    rgba[mask] = [56, 189, 248, 200]

    # 5 - 10 cm = Mittelblau
    mask = (snow >= 5.0) & (snow < 10.0)
    rgba[mask] = [37, 99, 235, 225]

    # 10 - 20 cm = Kräftiges Royalblau
    mask = (snow >= 10.0) & (snow < 20.0)
    rgba[mask] = [29, 78, 216, 240]

    # 20 - 35 cm = Dunkles Indigo
    mask = (snow >= 20.0) & (snow < 35.0)
    rgba[mask] = [30, 27, 75, 250]

    # > 35 cm = Schneeviolett / Pink mit Obergrenze
    mask = (snow >= 35.0) & (snow <= 500.0)
    rgba[mask] = [236, 72, 153, 255]

    return rgba


# ==============================================================================
# EXAKTE WEB-MERCATOR (EPSG:3857) ENTZERRUNG FÜR LEAFLET / OPENSTREETMAP
# ==============================================================================

_SIGWX_WARP_CACHE = {}
_ICOSAHEDRAL_MAPPER = None


def _latlon_to_unit_xyz(lat_deg, lon_deg):
    """Wandelt Lat/Lon in Grad in 3D-Einheitskugel-Koordinaten für exakte geodätische KDTree-Abstände um."""
    lat_r = np.radians(lat_deg)
    lon_r = np.radians(lon_deg)
    cos_lat = np.cos(lat_r)
    return np.column_stack((
        cos_lat * np.cos(lon_r),
        cos_lat * np.sin(lon_r),
        np.sin(lat_r),
    ))


def _read_raw_grib_values(grib_path):
    """Liest das 1D-Wertearray aus einer GRIB2-Datei (z. B. CLAT / CLON)."""
    with open(grib_path, 'rb') as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            return None
        try:
            return eccodes.codes_get_values(gid)
        finally:
            eccodes.codes_release(gid)


def init_icosahedral_mercator_mapper(date_str, hour_str, run_date, target_h=1400, target_w=1400):
    """
    Lädt CLAT/CLON des DWD ICON-D2 Ikosaeder-Gitters einmalig und erzeugt eine
    ultra-schnelle 1:1 Index-Lookup-Tabelle direkt ins Web-Mercator-Raster (EPSG:3857, 1400x1400).
    """
    global _ICOSAHEDRAL_MAPPER

    if not ECCODES_AVAILABLE or not SCIPY_AVAILABLE:
        print("❌ FEHLER: eccodes oder scipy nicht verfügbar – Ikosaeder-Mapping nicht möglich.")
        return False

    t0 = time.time()
    grid_dir = "./tmp_grid"
    clat_path = download_dwd_file(date_str, hour_str, 0, var='CLAT', temp_dir=grid_dir, run_date=run_date)
    clon_path = download_dwd_file(date_str, hour_str, 0, var='CLON', temp_dir=grid_dir, run_date=run_date)
    if not clat_path or not clon_path:
        print("❌ FEHLER: Konnte CLAT/CLON Gitterkoordinaten nicht vom DWD v1 Server laden.")
        return False

    try:
        clat = _read_raw_grib_values(clat_path)
        clon = _read_raw_grib_values(clon_path)
    finally:
        _cleanup_files(clat_path, clon_path)

    if clat is None or clon is None or len(clat) != len(clon) or len(clat) < 1000:
        print("❌ FEHLER: Ungültige CLAT/CLON Koordinaten-Dateien.")
        return False

    # Automatische Erkennung Radiant vs. Grad (ICON-NetCDF nutzt oft rad, GRIB2 meist Grad)
    if np.nanmax(np.abs(clat)) <= 2.0 and np.nanmax(np.abs(clon)) <= 6.5:
        clat = np.degrees(clat)
        clon = np.degrees(clon)

    # Längengrade auf [-180, 180] normalisieren
    clon = ((clon + 180.0) % 360.0) - 180.0

    finite_mask = np.isfinite(clat) & np.isfinite(clon) & (np.abs(clat) <= 90.0) & (np.abs(clon) <= 180.0)
    min_lat = round(float(np.min(clat[finite_mask])), 2)
    max_lat = round(float(np.max(clat[finite_mask])), 2)
    min_lon = round(float(np.min(clon[finite_mask])), 2)
    max_lon = round(float(np.max(clon[finite_mask])), 2)

    if not (40.0 <= min_lat <= 46.0 and 55.0 <= max_lat <= 60.0 and -6.0 <= min_lon <= 0.0 and 17.0 <= max_lon <= 24.0):
        min_lat, max_lat = 43.18, 58.08
        min_lon, max_lon = -3.94, 20.34

    # Exaktes Web-Mercator-Zielgitter (Nord = Zeile 0, Süd = Zeile target_h-1)
    y_merc_max = np.log(np.tan(np.pi / 4.0 + np.radians(max_lat) / 2.0))
    y_merc_min = np.log(np.tan(np.pi / 4.0 + np.radians(min_lat) / 2.0))
    y_merc_grid = np.linspace(y_merc_max, y_merc_min, target_h)
    target_lats = np.degrees(2.0 * np.arctan(np.exp(y_merc_grid)) - np.pi / 2.0)
    target_lons = np.linspace(min_lon, max_lon, target_w)
    lon_2d, lat_2d = np.meshgrid(target_lons, target_lats)

    src_xyz = _latlon_to_unit_xyz(clat, clon)
    dst_xyz = _latlon_to_unit_xyz(lat_2d.ravel(), lon_2d.ravel())

    tree = cKDTree(src_xyz)
    # ICON-D2 Zellabstand ~2.2 km -> 12 km Schwelle maskiert saubere Polygon-Ränder ohne Löcher
    max_chord = 12.0 / 6371.0
    dists, idx = tree.query(dst_xyz, distance_upper_bound=max_chord, workers=-1)

    n_points = len(clat)
    valid_mask = (idx < n_points) & np.isfinite(dists)
    safe_idx = np.where(valid_mask, idx, 0).astype(np.int32).reshape((target_h, target_w))
    valid_mask_2d = valid_mask.reshape((target_h, target_w))

    _ICOSAHEDRAL_MAPPER = {
        "n_points": n_points,
        "safe_idx": safe_idx,
        "valid_mask": valid_mask_2d,
        "bounds": [[min_lat, min_lon], [max_lat, max_lon]],
        "min_lat": min_lat,
        "max_lat": max_lat,
        "min_lon": min_lon,
        "max_lon": max_lon,
    }
    print(f"🗺️ ICON-D2 Ikosaeder-Mercator-Mapper initialisiert ({n_points:,} Zellen -> {target_w}x{target_h}, Bounds {min_lat}..{max_lat}°N / {min_lon}..{max_lon}°E in {time.time() - t0:.2f}s)")
    return True


def reproject_rgba_to_web_mercator(rgba_array, lat_min=43.18, lat_max=58.08, target_h=1400, target_w=1400):
    """
    Entzerrt das reguläre DWD Lat/Lon-Gitter (Plate Carrée / EPSG:4326) in das
    Web-Mercator-Format (EPSG:3857) für eine 100% deckungsgleiche Überlagerung in Leaflet/OpenStreetMap.
    Eliminiert den ca. 56 km Nord-Versatz in Mittel-/Nordeuropa vollständig.
    """
    key = (rgba_array.shape[0], rgba_array.shape[1], round(lat_min, 3), round(lat_max, 3), target_h, target_w)
    if key not in _SIGWX_WARP_CACHE:
        Nj, Ni = rgba_array.shape[0], rgba_array.shape[1]
        y_merc_max = np.log(np.tan(np.pi / 4.0 + np.radians(lat_max) / 2.0))
        y_merc_min = np.log(np.tan(np.pi / 4.0 + np.radians(lat_min) / 2.0))
        
        # Lineare Abtastung im Mercator-Y-Raum (von Nord/oben nach Süd/unten)
        y_merc_grid = np.linspace(y_merc_max, y_merc_min, target_h)
        target_lats = np.degrees(2.0 * np.arctan(np.exp(y_merc_grid)) - np.pi / 2.0)
        
        # Quell-Zeilen im Eingangs-Array (0 = lat_max, Nj-1 = lat_min)
        src_rows = (lat_max - target_lats) / (lat_max - lat_min) * (Nj - 1)
        src_row_idx = np.clip(np.round(src_rows).astype(np.int32), 0, Nj - 1)
        src_col_idx = np.clip(np.round(np.linspace(0, Ni - 1, target_w)).astype(np.int32), 0, Ni - 1)
        
        _SIGWX_WARP_CACHE[key] = (src_row_idx, src_col_idx)

    src_row_idx, src_col_idx = _SIGWX_WARP_CACHE[key]
    return rgba_array[src_row_idx[:, None], src_col_idx[None, :]]


COLORIZERS = {
    'sigwx': colorize_sigwx,
    'precip_rate': colorize_precip_rate,
    'wind': colorize_wind,
    'cape': colorize_cape,
    'rain': colorize_rain,
    'snow': colorize_snow,
}


def _read_grib_field(grib_path):
    """
    Liest Gitterwerte und Geometrie-Metadaten aus einer GRIB2-Datei.
    Unterstützt sowohl DWD v1 Ikosaeder-Gitter (GridDefTemplate 101 -> direktes Web-Mercator-Mapping)
    als auch reguläre Lat/Lon-Gitter.
    """
    with open(grib_path, 'rb') as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            return None
        try:
            # Exakte Gültigkeits-Uhrzeit aus dem GRIB-Header lesen
            exact_valid_iso = None
            try:
                valid_date = str(eccodes.codes_get(gid, 'validityDate'))
                valid_time_int = eccodes.codes_get(gid, 'validityTime')
                valid_time_str = f"{valid_time_int:04d}"
                valid_dt = datetime.strptime(f"{valid_date}{valid_time_str}", "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
                exact_valid_iso = valid_dt.isoformat()
            except Exception:
                pass

            try:
                grid_template = eccodes.codes_get(gid, 'gridDefinitionTemplateNumber')
            except Exception:
                grid_template = 0

            values = eccodes.codes_get_values(gid)

            # DWD v1 natives Ikosaeder-Gitter (Template 101)
            if grid_template == 101 or _ICOSAHEDRAL_MAPPER is not None and len(values) == _ICOSAHEDRAL_MAPPER["n_points"]:
                mapper = _ICOSAHEDRAL_MAPPER
                if mapper is None or len(values) != mapper["n_points"]:
                    return None
                grid_2d = np.where(mapper["valid_mask"], values[mapper["safe_idx"]], np.nan)
                meta = (
                    mapper["min_lat"],
                    mapper["min_lon"],
                    mapper["max_lat"],
                    mapper["max_lon"],
                    0,
                    exact_valid_iso,
                    True,  # bereits in EPSG:3857 Web-Mercator (Nord oben)
                )
                return grid_2d, meta

            # Fallback: Klassisches reguläres Lat/Lon-Gitter (Template 0)
            Ni = eccodes.codes_get(gid, 'Ni')
            Nj = eccodes.codes_get(gid, 'Nj')

            try:
                lat_first = eccodes.codes_get_double(gid, 'latitudeOfFirstGridPointInDegrees')
                lon_first = eccodes.codes_get_double(gid, 'longitudeOfFirstGridPointInDegrees')
                lat_last = eccodes.codes_get_double(gid, 'latitudeOfLastGridPointInDegrees')
                lon_last = eccodes.codes_get_double(gid, 'longitudeOfLastGridPointInDegrees')
            except Exception:
                lat_first = eccodes.codes_get(gid, 'latitudeOfFirstGridPoint') / 1e6
                lon_first = eccodes.codes_get(gid, 'longitudeOfFirstGridPoint') / 1e6
                lat_last = eccodes.codes_get(gid, 'latitudeOfLastGridPoint') / 1e6
                lon_last = eccodes.codes_get(gid, 'longitudeOfLastGridPoint') / 1e6

            # Längengrade normalisieren (z.B. 356.06° -> -3.94°)
            if lon_first > 180:
                lon_first -= 360
            if lon_last > 180:
                lon_last -= 360

            j_scans_pos = eccodes.codes_get(gid, 'jScansPositively')
            grid_2d = values.reshape((Nj, Ni))
            return grid_2d, (lat_first, lon_first, lat_last, lon_last, j_scans_pos, exact_valid_iso, False)
        finally:
            eccodes.codes_release(gid)


def _save_mercator_webp(rgba_array, meta, output_webp_path):
    """Entzerrt ein RGBA-Array (falls nötig) nach EPSG:3857 (Web-Mercator) und speichert es verlustfrei als WebP."""
    if len(meta) == 7:
        lat_first, lon_first, lat_last, lon_last, j_scans_pos, exact_valid_iso, is_mercator = meta
    else:
        lat_first, lon_first, lat_last, lon_last, j_scans_pos, exact_valid_iso = meta
        is_mercator = False

    min_lat = round(min(lat_first, lat_last), 2)
    max_lat = round(max(lat_first, lat_last), 2)
    min_lon = round(min(lon_first, lon_last), 2)
    max_lon = round(max(lon_first, lon_last), 2)

    # Plausibilitätsprüfung für DWD ICON-D2 Gebiet
    if not (40 <= min_lat <= 46 and 55 <= max_lat <= 60 and -6 <= min_lon <= 0 and 17 <= max_lon <= 24):
        min_lat, max_lat = 43.18, 58.08
        min_lon, max_lon = -3.94, 20.34

    if is_mercator:
        warped_rgba = rgba_array
    else:
        # Falls Scan von Süd nach Nord läuft, vertikal spiegeln (Nord oben)
        if j_scans_pos == 1:
            rgba_array = np.flipud(rgba_array)
        # Exakte Web-Mercator (EPSG:3857) Entzerrung für Leaflet
        warped_rgba = reproject_rgba_to_web_mercator(rgba_array, min_lat, max_lat, 1400, 1400)

    img = Image.fromarray(warped_rgba, mode='RGBA')
    # 100% verlustfreies WebP (Zero Artifacts) mit Alpha-Transparenz
    img.save(output_webp_path, 'WEBP', lossless=True, method=6)

    return [[min_lat, min_lon], [max_lat, max_lon]], exact_valid_iso


def render_grib_to_png(grib_path, output_png_path, scale_type='sigwx', target_size=(1024, 1024)):
    """
    Liest die GRIB2-Datei mit eccodes, wendet die Vektor-Colormap an und speichert das WebP.
    """
    if not os.path.exists(grib_path):
        return None

    try:
        field_res = _read_grib_field(grib_path)
        if field_res is None:
            return None
        grid_2d, meta = field_res
        colorize_fn = COLORIZERS.get(scale_type, colorize_sigwx)
        rgba_array = colorize_fn(grid_2d)
        return _save_mercator_webp(rgba_array, meta, output_png_path)
    except Exception as e:
        print(f"Fehler beim Rendern von {grib_path}: {e}")
        return None


def render_hourly_precip_diff(grib_curr_path, grib_prev_path, output_webp_path):
    """
    Berechnet die echte stündliche Niederschlagsdifferenz (tot_prec[t] - tot_prec[t-1]) in mm/h.
    """
    if not os.path.exists(grib_curr_path) or not os.path.exists(grib_prev_path):
        return None
    try:
        curr_res = _read_grib_field(grib_curr_path)
        prev_res = _read_grib_field(grib_prev_path)
        if not curr_res or not prev_res:
            return None

        vals_curr, meta = curr_res
        vals_prev, _ = prev_res

        # Bereinige Missing-Values (z.B. 9999) vor der Differenzbildung
        curr_clean = clean_grib_grid(vals_curr, max_valid=2000.0, min_valid=0.0)
        prev_clean = clean_grib_grid(vals_prev, max_valid=2000.0, min_valid=0.0)

        # Echte stündliche Niederschlagsrate:
        hourly_rain = np.maximum(0.0, curr_clean - prev_clean)
        rgba_array = colorize_precip_rate(hourly_rain)
        return _save_mercator_webp(rgba_array, meta, output_webp_path)
    except Exception as e:
        print(f"Fehler bei Niederschlagsdifferenz: {e}")
        return None


def render_combined_snow(grib_gsp_path, grib_con_path, output_webp_path):
    """
    Summiert akkumulierten großskaligen (snow_gsp) und konvektiven (snow_con) Schneefall in kg/m² (~cm).
    """
    if not grib_gsp_path or not os.path.exists(grib_gsp_path):
        return None
    try:
        gsp_res = _read_grib_field(grib_gsp_path)
        if not gsp_res:
            return None

        vals_gsp, meta = gsp_res
        total_snow = clean_grib_grid(vals_gsp, max_valid=500.0, min_valid=0.0)

        if grib_con_path and os.path.exists(grib_con_path):
            con_res = _read_grib_field(grib_con_path)
            if con_res and con_res[0].shape == total_snow.shape:
                total_snow = total_snow + clean_grib_grid(con_res[0], max_valid=500.0, min_valid=0.0)

        rgba_array = colorize_snow(total_snow)
        return _save_mercator_webp(rgba_array, meta, output_webp_path)
    except Exception as e:
        print(f"Fehler bei kombinierter Schneesumme: {e}")
        return None


def _cleanup_files(*paths):
    """Entfernt temporäre GRIB2-Dateien ohne Fehlerabbruch."""
    for path in paths:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass


def process_single_step(step, date_str, hour_str, run_date, param_key, output_dir, temp_dir):
    """
    Verarbeitet einen einzelnen Vorhersageschritt für einen bestimmten Parameter (WebP).
    """
    config = PARAM_CONFIGS[param_key]
    dwd_var = config['dwd_var']
    scale_type = config['scale_type']

    step_time = run_date + timedelta(hours=step)
    webp_name = f"frame_{step:02d}.webp"
    if param_key == 'sigwx':
        webp_name = f"sigwx_{step:02d}.webp"

    output_path = os.path.join(output_dir, webp_name)

    # Spezialfall: Stündliche Regenrate (Differenz zur Vorstunde)
    if param_key == 'precip_rate':
        if step == 0:
            # Stunde 0: Transparent
            empty = Image.new('RGBA', (1400, 1400), (0, 0, 0, 0))
            empty.save(output_path, 'WEBP', lossless=True)
            default_bounds = _ICOSAHEDRAL_MAPPER["bounds"] if _ICOSAHEDRAL_MAPPER else [[43.18, -3.94], [58.08, 20.34]]
            return step, webp_name, default_bounds, step_time.isoformat()

        # Isoliertes Step-Tempverzeichnis verhindert Race Conditions zwischen parallelen Threads bei step / step-1
        step_temp_dir = os.path.join(temp_dir, f"step_{step:02d}")
        grib_curr = download_dwd_file(date_str, hour_str, step, var='tot_prec', temp_dir=step_temp_dir, run_date=run_date)
        grib_prev = download_dwd_file(date_str, hour_str, step - 1, var='tot_prec', temp_dir=step_temp_dir, run_date=run_date)
        res = render_hourly_precip_diff(grib_curr, grib_prev, output_path) if (grib_curr and grib_prev) else None
        _cleanup_files(grib_curr, grib_prev)
        try:
            os.rmdir(step_temp_dir)
        except Exception:
            pass
        if res:
            bounds, exact_iso = res
            return step, webp_name, bounds, exact_iso or step_time.isoformat()
        return step, None, None, None

    # Spezialfall: Neuschneemenge = großskaliger (snow_gsp) + konvektiver (snow_con) Schneefall
    if param_key == 'snow':
        grib_gsp = download_dwd_file(date_str, hour_str, step, var='snow_gsp', temp_dir=temp_dir, run_date=run_date)
        grib_con = download_dwd_file(date_str, hour_str, step, var='snow_con', temp_dir=temp_dir, run_date=run_date)
        res = render_combined_snow(grib_gsp, grib_con, output_path) if grib_gsp else None
        _cleanup_files(grib_gsp, grib_con)
        if res:
            bounds, exact_iso = res
            return step, webp_name, bounds, exact_iso or step_time.isoformat()
        return step, None, None, None

    grib_file = download_dwd_file(date_str, hour_str, step, var=dwd_var, temp_dir=temp_dir, run_date=run_date)
    if not grib_file:
        return step, None, None, None

    res = render_grib_to_png(grib_file, output_path, scale_type=scale_type)
    _cleanup_files(grib_file)

    if res:
        bounds, exact_iso = res
        valid_iso = exact_iso or step_time.isoformat()
        return step, webp_name, bounds, valid_iso
    return step, None, None, None


def upload_directory_to_ftp(local_dir, remote_folder, files_to_upload=None):
    """
    Lädt alle generierten Dateien (.webp, .png, .json) per FTPS in das Verzeichnis data/{remote_folder}/
    sowie in das Netcup Domain-Wurzelverzeichnis localwx/data/{remote_folder}/ hoch.
    Bilddateien werden stets vor meta.json hochgeladen, damit Clients nie inkonsistente Metadaten lesen.
    """
    server = os.environ.get('FTP_SERVER')
    user = os.environ.get('FTP_USERNAME')
    password = os.environ.get('FTP_PASSWORD')

    if not server or not user or not password:
        print(f"ℹ️ Keine FTP-Zugangsdaten. Überspringe Upload für {remote_folder}.")
        return

    if files_to_upload is not None:
        files = [f for f in files_to_upload if os.path.exists(os.path.join(local_dir, f))]
    else:
        files = [f for f in os.listdir(local_dir) if f.endswith('.webp') or f.endswith('.png') or f.endswith('.json')]

    image_files = sorted(f for f in files if f.endswith('.webp') or f.endswith('.png'))
    json_files = sorted(f for f in files if f.endswith('.json'))

    if not image_files:
        print(f"⚠️ Keine Bilddateien für '{remote_folder}' vorhanden – überspringe FTP-Upload, um bestehende Serverdaten zu schützen.")
        return

    ordered_files = image_files + json_files

    print(f"\n📡 Verbinde mit FTP-Server für '{remote_folder}'...")

    ftp = None
    try:
        ftp = ftplib.FTP_TLS()
        ftp.connect(server, 21, timeout=30)
        ftp.login(user, password)
        ftp.prot_p()
    except Exception:
        try:
            ftp = ftplib.FTP()
            ftp.connect(server, 21, timeout=30)
            ftp.login(user, password)
        except Exception as e:
            print(f"❌ FTP-Verbindung fehlgeschlagen: {e}")
            return

    # Prüfe verfügbare Verzeichnisse im FTP-Root
    try:
        ftp.cwd('/')
        root_items = ftp.nlst()
    except Exception:
        root_items = []

    # Bestimme Zielpfade: Wenn 'localwx' im FTP-Root existiert (Netcup Domainordner),
    # lade prioritär nach localwx/data/{remote_folder} und parallel nach data/{remote_folder}
    target_paths = []
    if 'localwx' in root_items or any('localwx' in x for x in root_items):
        target_paths.append(['localwx', 'data', remote_folder])
    target_paths.append(['data', remote_folder])

    print(f"📤 Lade {len(ordered_files)} Dateien für '{remote_folder}' hoch (Bilder zuerst, meta.json zuletzt)...")

    for path_segments in target_paths:
        try:
            ftp.cwd('/')
            for folder in path_segments:
                try:
                    ftp.cwd(folder)
                except ftplib.error_perm:
                    try:
                        ftp.mkd(folder)
                        ftp.cwd(folder)
                    except Exception as e:
                        print(f"Hinweis beim Ordnererstellen ({folder}): {e}")
            
            target_str = "/".join(path_segments)
            uploaded_count = 0
            for filename in ordered_files:
                local_path = os.path.join(local_dir, filename)
                with open(local_path, 'rb') as f_in:
                    ftp.storbinary(f"STOR {filename}", f_in)
                    uploaded_count += 1

            print(f"✅ {uploaded_count} Dateien erfolgreich nach /{target_str}/ hochgeladen!")
        except Exception as e:
            print(f"⚠️ Fehler beim Upload nach /{'/'.join(path_segments)}: {e}")

    try:
        ftp.quit()
    except Exception:
        pass


def process_parameter(param_key, date_str, hour_str, run_date, max_steps=48):
    """
    Verarbeitet alle 48 Zeitschritte eines Parameters parallel.
    """
    config = PARAM_CONFIGS[param_key]
    folder = config['folder']
    title = config['title']

    print(f"\n=======================================================")
    print(f"🔄 Starte Generierung für: {title} ({param_key})")
    print(f"=======================================================")

    output_dir = f"./dist/{folder}"
    temp_dir = f"./tmp_{param_key}"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)

    metadata = {
        "model": "DWD ICON-D2",
        "parameter": param_key,
        "title": title,
        "unit": config['unit'],
        "model_run": f"{date_str}{hour_str}z",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bounds": [[43.18, -3.94], [58.08, 20.34]],
        "frames": []
    }

    detected_bounds = None
    results = {}

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(process_single_step, step, date_str, hour_str, run_date, param_key, output_dir, temp_dir): step
            for step in range(max_steps + 1)
        }

        completed = 0
        for future in as_completed(futures):
            step = futures[future]
            try:
                step_idx, png_name, bounds, valid_iso = future.result()
                if png_name and valid_iso:
                    results[step_idx] = {
                        "step": step_idx,
                        "valid_time": valid_iso,
                        "file": png_name
                    }
                    if bounds and detected_bounds is None:
                        detected_bounds = bounds
                        metadata["bounds"] = detected_bounds
                completed += 1
                if completed % 12 == 0 or completed == (max_steps + 1):
                    print(f"   ↳ [{param_key}] {completed}/{max_steps+1} Stunden fertig...")
            except Exception as e:
                print(f"⚠️ Fehler bei [{param_key}] Schritt {step}: {e}")

    # Frames sortieren & Mindestanzahl echter DWD-Frames prüfen (Schutz gegen leeres Überschreiben)
    metadata["frames"] = [results[s] for s in sorted(results.keys())]

    real_frames_count = sum(
        1 for f in metadata["frames"]
        if not (param_key == 'precip_rate' and f["step"] == 0)
    )
    min_required_frames = min(12, max(1, max_steps // 2))

    if real_frames_count < min_required_frames:
        print(
            f"❌ ABBRUCH für '{param_key}': Nur {real_frames_count} echte Frames gerendert "
            f"(Minimum: {min_required_frames}). Bestehende meta.json & Bilder auf dem Server werden NICHT überschrieben!"
        )
        return False

    meta_path = os.path.join(output_dir, "meta.json")
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"✨ Parameter '{param_key}' abgeschlossen ({len(metadata['frames'])} Frames).")

    # Upload (nur tatsächlich erzeugte Frames + meta.json am Ende)
    files_to_upload = [f["file"] for f in metadata["frames"]] + ["meta.json"]
    upload_directory_to_ftp(output_dir, folder, files_to_upload=files_to_upload)
    return True


def main():
    parser = argparse.ArgumentParser(description="DWD ICON-D2 Multi-Model Map Generator")
    parser.add_argument(
        '--param',
        choices=['all', 'precip_rate', 'sigwx', 'wind', 'cape', 'rain', 'snow'],
        default='all',
        help="Welcher Parameter generiert werden soll (Standard: all)"
    )
    args = parser.parse_args()

    start_time = time.time()
    print("🚀 Starte DWD ICON-D2 Multi-Parameter Generator (localwx PRO)...")

    if args.param == 'all':
        active_params = ['precip_rate', 'sigwx', 'wind', 'cape', 'rain', 'snow']
        probe_vars = ['ww', 'tot_prec']
    else:
        active_params = [args.param]
        probe_vars = [PARAM_CONFIGS[args.param]['dwd_var'].split('+')[0]]

    date_str, hour_str, run_date = get_latest_model_run(probe_vars=probe_vars)
    if not date_str:
        print("❌ FEHLER: Kein verfügbarer DWD ICON-D2 Modell-Lauf in den letzten 24 Stunden gefunden.")
        print("🛡️ Bestehende Daten auf dem Server bleiben unverändert.")
        sys.exit(1)

    print(f"📅 DWD Modell-Lauf: {date_str} {hour_str}:00 UTC")

    if not init_icosahedral_mercator_mapper(date_str, hour_str, run_date):
        print("❌ FEHLER: Konnte ICON-D2 Ikosaeder-Gitter nicht initialisieren. Serverdaten bleiben unverändert.")
        sys.exit(1)

    succeeded = []
    failed = []
    for p in active_params:
        ok = process_parameter(p, date_str, hour_str, run_date)
        if ok:
            succeeded.append(p)
        else:
            failed.append(p)

    duration = round(time.time() - start_time, 1)
    if not succeeded:
        print(f"\n❌ FEHLGESCHLAGEN: Kein einziger Parameter konnte nach {duration} Sekunden erzeugt werden ({', '.join(failed)}).")
        sys.exit(1)

    if failed:
        print(f"\n⚠️ TEIL-ERFOLG nach {duration} Sekunden: OK={', '.join(succeeded)} | Übersprungen={', '.join(failed)}")
    else:
        print(f"\n🎉 GESAMT-ERFOLG: Alle {len(succeeded)} Modell-Karten in {duration} Sekunden verarbeitet!")


if __name__ == "__main__":
    main()
