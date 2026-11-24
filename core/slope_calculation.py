"""Spectral slope calculation logic based on the CalcSlope notebook."""

import io
import re

import geopandas as gpd
import numpy as np


def read_file_gpd(filepath, engine="fiona", **kwargs):
    try:
        return gpd.read_file(filepath, engine=engine, **kwargs)
    except Exception:
        with open(filepath, "rb") as file_obj:
            file_buffer = io.BytesIO(file_obj.read())
        return gpd.read_file(file_buffer, engine=engine, **kwargs)


def nirs3_wavelengths():
    n = np.arange(128) + 1
    return (1230.33 + 18.5651 * n - 0.00492138 * n**2) / 1e3


def idx_of_the_nearest(data, wl_c):
    idx = np.argmin(np.abs(np.array(data) - wl_c))
    return idx


def get_band_indices_in_range(data, wl_range):
    idx_start = idx_of_the_nearest(data, wl_range[0])
    idx_end = idx_of_the_nearest(data, wl_range[1])
    return list(range(idx_start, idx_end + 1))


def calc_slope(
    gpkg_path,
    w1_start,
    w1_end,
    w2_start=None,
    w2_end=None,
    normalize=True,
    normalize_wl=2.0,
    field_to_wl=None,
    canceled=None,
):
    vector = read_file_gpd(gpkg_path)
    wl = nirs3_wavelengths()
    wl_fields = _resolve_wavelength_fields(vector, field_to_wl)
    sp = vector[wl_fields].values

    if normalize:
        norm_idx = idx_of_the_nearest(wl, normalize_wl)
        sp = sp.astype(float)
        sp = (sp.T / sp[:, norm_idx]).T

    fitting_idx = get_band_indices_in_range(wl, (w1_start, w1_end))
    if w2_start is not None and w2_end is not None:
        fitting_idx += get_band_indices_in_range(wl, (w2_start, w2_end))
    fitting_idx = sorted(set(fitting_idx))

    xx = wl[fitting_idx]
    slopes = []
    for spectrum in sp:
        if canceled and canceled():
            return None
        yy = spectrum[fitting_idx]
        fit = np.polyfit(xx, yy, 1)
        slopes.append(fit[0])
    return np.array(slopes)


def _resolve_wavelength_fields(gdf, field_to_wl=None):
    numbered_fields = {}
    for col in gdf.columns:
        match = re.fullmatch(r"wl(\d+)", str(col))
        if match:
            idx = int(match.group(1))
            if 1 <= idx <= 128:
                numbered_fields[idx] = col
    if len(numbered_fields) == 128:
        return [numbered_fields[i] for i in range(1, 129)]

    if field_to_wl:
        pairs = [(col, field_to_wl[col]) for col in gdf.columns if col in field_to_wl]
        pairs.sort(key=lambda item: item[1])
        if len(pairs) >= 128:
            return [field_name for field_name, _wavelength in pairs[:128]]

    if len(gdf.columns) >= 129:
        return list(gdf.iloc[:, -129:-1].columns)

    raise ValueError("Could not resolve 128 wavelength fields from input data.")
