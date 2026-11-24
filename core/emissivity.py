"""Emissivity correction logic based on the sample notebook."""

import os
import numpy as np
from astropy.io import fits as pyfits
import geopandas as gpd
import pandas as pd


DEFAULT_NODATA = -9


class EmissivityCanceled(Exception):
    """Raised when the user cancels emissivity conversion."""


def check_canceled(canceled):
    if canceled is not None and canceled():
        raise EmissivityCanceled("Processing was cancelled.")


def compute_temperature(radiance, rad_table, temp_table, emissivity):
    rad_table_e = rad_table * emissivity
    index = np.searchsorted(rad_table_e, radiance, side="right")
    index = np.clip(index, 1, len(rad_table_e) - 1)

    temp = (
        (temp_table[index] - temp_table[index - 1])
        / (rad_table_e[index] - rad_table_e[index - 1])
        * (radiance - rad_table_e[index - 1])
        + temp_table[index - 1]
    )
    return temp


def detect_input_type(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".fits", ".fit"):
        return "fits"
    if ext == ".csv":
        return "csv"
    if ext == ".gpkg":
        return "gpkg"
    return None


def collect_input_files(folder_path):
    input_files = []
    for name in sorted(os.listdir(folder_path)):
        path = os.path.join(folder_path, name)
        if os.path.isfile(path) and detect_input_type(path):
            input_files.append(path)
    return input_files


def load_conversion_table(table_path):
    try:
        table = pd.read_csv(table_path, header=None).to_numpy()
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as e:
        raise ValueError(
            "Invalid conversion table CSV. Please provide a CSV without a header, "
            "with temperature in the first column and radiance in the second column."
        ) from e
    except OSError as e:
        raise ValueError(
            "Could not read the conversion table CSV. Please check the file path and access permissions."
        ) from e
    if table.shape[1] < 2:
        raise ValueError(
            "The conversion table CSV requires at least two columns: temperature and radiance."
        )
    if table.shape[0] < 2:
        raise ValueError("The conversion table CSV requires at least two data rows.")
    temp_table = table[:, 0]
    rad_table = table[:, 1]
    if not np.issubdtype(table.dtype, np.number):
        raise ValueError(
            "The conversion table CSV must contain numeric temperature and radiance values without a header."
        )
    if not np.all(np.isfinite(temp_table)) or not np.all(np.isfinite(rad_table)):
        raise ValueError("The conversion table CSV contains missing or infinite temperature or radiance values.")
    if np.any(temp_table[1:] <= temp_table[:-1]) or np.any(rad_table[1:] <= rad_table[:-1]):
        raise ValueError(
            "Temperature and radiance in the conversion table CSV must each be strictly increasing, "
            "with no duplicate values."
        )
    return temp_table, rad_table


def apply_correction(spc, temp_table, rad_table, eps_1, eps_2, nodata=DEFAULT_NODATA):
    spc = np.asarray(spc, dtype=np.float64)
    index = np.searchsorted(temp_table, spc, side="right")
    index = np.clip(index, 1, len(temp_table) - 1)

    mask_bg = spc == 150  # Preserve background values as 150 without conversion.
    mask_valid = (spc != nodata) & (~mask_bg)

    radiance = np.full_like(spc, np.nan, dtype=np.float64)
    index_valid = index[mask_valid]
    spc_valid = spc[mask_valid]
    radiance[mask_valid] = (
        (rad_table[index_valid] - rad_table[index_valid - 1])
        / (temp_table[index_valid] - temp_table[index_valid - 1])
        * (spc_valid - temp_table[index_valid - 1])
        + rad_table[index_valid - 1]
    )

    temp1 = np.full_like(spc, np.nan, dtype=np.float64)
    temp2 = np.full_like(spc, np.nan, dtype=np.float64)
    temp1[mask_valid] = compute_temperature(radiance[mask_valid], rad_table, temp_table, eps_1)
    temp2[mask_valid] = compute_temperature(radiance[mask_valid], rad_table, temp_table, eps_2)

    temp1 = np.nan_to_num(temp1, nan=nodata)
    temp2 = np.nan_to_num(temp2, nan=nodata)
    temp1[mask_bg] = 150  # Restore background values to 150.
    temp2[mask_bg] = 150  # Restore background values to 150.
    return temp1, temp2


def process_fits(input_path, table_path, output_path, eps_1, eps_2, canceled=None):
    check_canceled(canceled)
    temp_table, rad_table = load_conversion_table(table_path)
    check_canceled(canceled)
    with pyfits.open(input_path) as hdul:
        container = hdul[0].data.copy()
        header = hdul[0].header
        data = container.astype(np.float64)
    check_canceled(canceled)
    if data.ndim != 2:
        raise ValueError("FITS input must be a 2D temperature image.")

    temp1, temp2 = apply_correction(data, temp_table, rad_table, eps_1, eps_2)
    check_canceled(canceled)
    out_path_1 = save_output(temp1, eps_1, input_path, container, header, output_path)
    check_canceled(canceled)
    out_path_2 = save_output(temp2, eps_2, input_path, container, header, output_path)
    check_canceled(canceled)
    return [out_path_1, out_path_2], temp1, temp2


def preview_fits(input_path, table_path, eps_1, eps_2):
    temp_table, rad_table = load_conversion_table(table_path)
    with pyfits.open(input_path) as hdul:
        data = hdul[0].data.astype(np.float64)
    if data.ndim != 2:
        raise ValueError("FITS input must be a 2D temperature image.")

    return apply_correction(data, temp_table, rad_table, eps_1, eps_2)


def process_csv(input_path, table_path, output_path, eps_1, eps_2, canceled=None):
    check_canceled(canceled)
    temp_table, rad_table = load_conversion_table(table_path)
    check_canceled(canceled)
    df = pd.read_csv(input_path, index_col=0)
    check_canceled(canceled)
    if "brightness_temperature" not in df.columns:
        raise ValueError("The input CSV does not contain the required column 'brightness_temperature'.")
    container = df.copy()
    spc = df["brightness_temperature"].to_numpy(dtype=np.float32)
    temp1, temp2 = apply_correction(spc, temp_table, rad_table, eps_1, eps_2)

    check_canceled(canceled)
    out_path_1 = save_output(temp1, eps_1, input_path, container.copy(), None, output_path)
    check_canceled(canceled)
    out_path_2 = save_output(temp2, eps_2, input_path, container.copy(), None, output_path)
    check_canceled(canceled)
    return [out_path_1, out_path_2]


def process_gpkg(input_path, table_path, output_path, eps_1, eps_2, canceled=None):
    check_canceled(canceled)
    temp_table, rad_table = load_conversion_table(table_path)
    check_canceled(canceled)
    gdf = gpd.read_file(input_path)
    check_canceled(canceled)
    exclude_cols = {"geometry"} | {c for c in gdf.columns if "id" in c.lower()}
    temp_cols = [c for c in gdf.columns if c not in exclude_cols]

    gdf_e1 = gdf[["geometry"]].copy()
    gdf_e2 = gdf[["geometry"]].copy()
    for col in temp_cols:
        check_canceled(canceled)
        spc = gdf[col].to_numpy(dtype=np.float32)
        t1, t2 = apply_correction(spc, temp_table, rad_table, eps_1, eps_2)
        gdf_e1[col] = t1
        gdf_e2[col] = t2

    check_canceled(canceled)
    out_path_1 = save_output(None, eps_1, input_path, gdf_e1, None, output_path)
    check_canceled(canceled)
    out_path_2 = save_output(None, eps_2, input_path, gdf_e2, None, output_path)
    check_canceled(canceled)
    return [out_path_1, out_path_2]


def save_output(temp_array, emissivity, input_path, container, header=None, output_path=None):
    emiss_str = str(emissivity).replace(".", "p")
    _, ext = os.path.splitext(input_path)
    outname = build_output_path(input_path, output_path, emiss_str)

    if ext in [".fit", ".fits"]:
        from astropy.io import fits

        hdu = fits.PrimaryHDU(temp_array.astype(np.float32), header=header)
        hdu.writeto(outname, overwrite=True)
    elif ext == ".csv":
        container["brightness_temperature"] = temp_array
        container.to_csv(outname)
    elif ext == ".gpkg":
        container.to_file(outname, driver="GPKG")
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    return outname


def build_output_path(input_path, output_path, emiss_str):
    input_base = os.path.splitext(os.path.basename(input_path))[0]
    _, input_ext = os.path.splitext(input_path)
    if output_path and os.path.isdir(output_path):
        base = os.path.join(output_path, input_base)
        return f"{base}_emissivity{emiss_str}{input_ext}"
    if output_path:
        output_base, _ = os.path.splitext(output_path)
        return f"{output_base}_emissivity{emiss_str}{input_ext}"
    input_base_path, input_ext = os.path.splitext(input_path)
    return f"{input_base_path}_emissivity{emiss_str}{input_ext}"
