"""Spectral characteristic calculations based on the sample notebooks."""

import io
import os

import geopandas as gpd
import numpy as np
import pandas as pd

try:
    from astropy.io import fits
    ASTROPY_AVAILABLE = True
except ImportError:
    ASTROPY_AVAILABLE = False


class SpectralCalculationCanceled(Exception):
    """Raised at a safe boundary when spectral processing is canceled."""


def check_spectral_canceled(canceled):
    if canceled and canceled():
        raise SpectralCalculationCanceled()


def read_file_gpd(filepath, engine="fiona", **kwargs):
    suffix = os.path.splitext(filepath)[1].lower()
    if suffix == ".csv":
        return pd.read_csv(filepath)
    if suffix in {".fits", ".fit"}:
        return _read_fits_table(filepath)

    try:
        return gpd.read_file(filepath, engine=engine, **kwargs)
    except Exception:
        with open(filepath, "rb") as file_obj:
            file_buffer = io.BytesIO(file_obj.read())
        return gpd.read_file(file_buffer, engine=engine, **kwargs)


def _read_fits_table(filepath):
    if not ASTROPY_AVAILABLE:
        raise ImportError("astropy is required to read FITS input files.")

    with fits.open(filepath) as hdul:
        for hdu in hdul:
            data = getattr(hdu, "data", None)
            dtype_names = getattr(getattr(data, "dtype", None), "names", None)
            if data is None or not dtype_names:
                continue

            row_count = len(data)
            columns = {}
            for name in dtype_names:
                values = np.asarray(data[name])
                if values.ndim == 1:
                    columns[name] = _normalize_fits_array(values)
                    continue

                reshaped = values.reshape(row_count, -1)
                if reshaped.shape[1] == 1:
                    columns[name] = _normalize_fits_array(reshaped[:, 0])
                else:
                    for index in range(reshaped.shape[1]):
                        columns[f"{name}_{index + 1}"] = _normalize_fits_array(reshaped[:, index])
            if columns:
                return pd.DataFrame(columns)

        for hdu in hdul:
            data = getattr(hdu, "data", None)
            if data is None:
                continue

            values = np.asarray(data)
            if values.size == 0:
                continue
            if values.ndim == 1:
                values = values.reshape(1, -1)
            else:
                values = values.reshape(-1, values.shape[-1])

            columns = [f"wl{index + 1}" for index in range(values.shape[1])]
            return pd.DataFrame(values, columns=columns)

    raise ValueError("No readable table or image data found in FITS file.")


def _normalize_fits_array(values):
    if values.dtype.kind == "S":
        return values.astype(str)
    return values


def fitting(x, y, dim):
    fit = np.polyfit(x, y, dim)[::-1]
    return fit


def baseline(x, *params):
    return sum(p * x**i for i, p in enumerate(params))


def calculate_absorption(row, baseline_wl, columns_baseline_list, dim, abs_list, field_wavelengths):
    y = np.array(row[columns_baseline_list].values, dtype=np.float64)
    popt = fitting(baseline_wl, y, dim)

    min_column = row[abs_list].idxmin()
    wl_base = field_wavelengths[min_column] * 1000  # nm for baseline evaluation

    min_value = row[abs_list].min()
    base = baseline(wl_base, *popt)
    absorption = min_value

    return (1 - absorption / base), popt


def calculate_absorption_features(
    gpkg_path,
    baseline1_from,
    baseline1_to,
    baseline2_from,
    baseline2_to,
    target_from,
    target_to,
    use_fixed_position,
    polynomial_degree,
    use_mask,
    mask_wavelength,
    mask_threshold,
    do_normalize,
    reference_band,
    field_to_wl,
    canceled=None,
    input_data=None,
):
    check_spectral_canceled(canceled)
    gdf = input_data if input_data is not None else read_file_gpd(gpkg_path)
    valid_pairs = _valid_wavelength_pairs(gdf, field_to_wl)

    abs_list = _field_names_in_range(valid_pairs, target_from, target_from if use_fixed_position else target_to)
    baseline_list = _field_names_in_range(valid_pairs, baseline1_from, baseline1_to)
    if baseline2_from is not None and baseline2_to is not None:
        baseline_list += _field_names_in_range(valid_pairs, baseline2_from, baseline2_to)
    baseline_list = list(dict.fromkeys(baseline_list))

    field_wavelengths = {field_name: float(wavelength) for field_name, wavelength in valid_pairs}
    baseline_wl = [field_wavelengths[field_name] * 1000 for field_name in baseline_list]  # nm for baseline fit
    out_gdf = gdf.copy()

    if use_mask:
        mask_field = _nearest_field_name(valid_pairs, mask_wavelength)
        mask_valid = out_gdf[mask_field] >= float(mask_threshold)
    else:
        mask_valid = pd.Series(True, index=out_gdf.index)

    out_gdf["valid"] = mask_valid.astype(int)

    wl_cols = [field_name for field_name, _wavelength in valid_pairs]
    if do_normalize:
        normalize_field = _nearest_field_name(valid_pairs, reference_band)
        mean_value = out_gdf.loc[mask_valid, normalize_field].mean()
        nc = mean_value / out_gdf.loc[mask_valid, normalize_field]
        out_gdf.loc[mask_valid, wl_cols] = out_gdf.loc[mask_valid, wl_cols].multiply(nc, axis=0)

    check_spectral_canceled(canceled)

    def calculate_row(row, **kwargs):
        check_spectral_canceled(canceled)
        return calculate_absorption(row, **kwargs)

    result = out_gdf[mask_valid].apply(
        calculate_row,
        axis=1,
        baseline_wl=baseline_wl,
        columns_baseline_list=baseline_list,
        dim=polynomial_degree,
        abs_list=abs_list,
        field_wavelengths=field_wavelengths,
    )

    absorption_values = result.apply(lambda x: x[0])
    popt_values = result.apply(lambda x: x[1])

    popt_df = pd.DataFrame(
        popt_values.tolist(),
        index=out_gdf[mask_valid].index,
        columns=[f"p{i}" for i in range(polynomial_degree + 1)],
    )

    absorption = np.full(len(out_gdf), np.nan, dtype=float)
    absorption[out_gdf.index.get_indexer(absorption_values.index)] = absorption_values.to_numpy(dtype=float)

    absorption_min_wl = np.empty(len(out_gdf), dtype=object)
    absorption_min_wl[:] = None
    min_columns = out_gdf.loc[mask_valid, abs_list].idxmin(axis=1)
    for idx, value in min_columns.items():
        absorption_min_wl[out_gdf.index.get_loc(idx)] = value

    properties = [
        {"name": "valid", "values": out_gdf["valid"].to_numpy(dtype=int)},
        {"name": "absorption", "values": absorption},
        {"name": "absorption_min_wl", "values": absorption_min_wl},
    ]
    properties.extend(
        _build_absorption_attr_properties(
            valid_pairs,
            len(out_gdf),
            target_from,
            target_from if use_fixed_position else target_to,
            baseline1_from,
            baseline1_to,
            baseline2_from,
            baseline2_to,
        )
    )
    for column in popt_df.columns:
        values = np.full(len(out_gdf), np.nan, dtype=float)
        values[out_gdf.index.get_indexer(popt_df.index)] = popt_df[column].to_numpy(dtype=float)
        properties.append({"name": column, "values": values})
    check_spectral_canceled(canceled)
    return properties


def calculate_kink_positions(
    gpkg_path,
    range1_lower_field,
    range1_upper_field,
    range2_lower_field,
    range2_upper_field,
    do_normalize,
    reference_band,
    field_to_wl,
    canceled=None,
    return_attr_properties=False,
    input_data=None,
):
    check_spectral_canceled(canceled)
    gdf = input_data if input_data is not None else read_file_gpd(gpkg_path)
    valid_pairs = _valid_wavelength_pairs(gdf, field_to_wl)
    range1_pairs = _pairs_in_open_range(valid_pairs, range1_lower_field, range1_upper_field)
    range2_pairs = _pairs_in_open_range(valid_pairs, range2_lower_field, range2_upper_field)
    range1_fields, range1_wl = _fields_and_wavelengths_from_pairs(range1_pairs)
    range2_fields, range2_wl = _fields_and_wavelengths_from_pairs(range2_pairs)

    sp = gdf[[field_name for field_name, _wavelength in valid_pairs]].copy()
    if do_normalize:
        normalize_field = _nearest_field_name(valid_pairs, reference_band)
        sp = (sp.T / sp[normalize_field]).T

    range1_values = sp[range1_fields]
    range2_values = sp[range2_fields]
    kink_positions = []
    for (_idx1, row1), (_idx2, row2) in zip(range1_values.iterrows(), range2_values.iterrows()):
        check_spectral_canceled(canceled)
        fit1 = np.polyfit(range1_wl, row1.to_numpy(dtype=float), 1)
        fit2 = np.polyfit(range2_wl, row2.to_numpy(dtype=float), 1)
        kink_positions.append(intersection(fit1, fit2))
    kink_positions = pd.Series(kink_positions, index=sp.index)
    attr_properties = []
    if return_attr_properties:
        attr_properties = _build_kink_attr_properties(
            valid_pairs,
            len(gdf),
            kink_positions,
            range1_lower_field,
            range1_upper_field,
            range2_lower_field,
            range2_upper_field,
        )
    check_spectral_canceled(canceled)
    if return_attr_properties:
        return kink_positions, attr_properties
    return kink_positions


def calculate_slope_polyfit(
    gpkg_path,
    lower_field,
    upper_field,
    range2_lower_field,
    range2_upper_field,
    do_normalize,
    reference_band,
    field_to_wl,
    canceled=None,
    return_attr_properties=False,
    input_data=None,
):
    check_spectral_canceled(canceled)
    gdf = input_data if input_data is not None else read_file_gpd(gpkg_path)
    valid_pairs = _valid_wavelength_pairs(gdf, field_to_wl)

    spectrum_fields, spectrum_wl = _fields_and_wavelengths_from_pairs(valid_pairs)
    fitting_indices = _resolve_slope_fitting_indices(
        spectrum_wl,
        lower_field,
        upper_field,
        range2_lower_field,
        range2_upper_field,
    )

    band_fields = [spectrum_fields[index] for index in fitting_indices]
    xx = np.array([spectrum_wl[index] for index in fitting_indices], dtype=float)
    sp = gdf[spectrum_fields].astype(float)
    if do_normalize:
        normalize_index = _nearest_wavelength_index(spectrum_wl, reference_band)
        normalize_field = spectrum_fields[normalize_index]
        sp = (sp.T / sp[normalize_field]).T

    slopes = []
    for _idx, row in sp.iterrows():
        check_spectral_canceled(canceled)
        yy = row[band_fields].to_numpy(dtype=float)
        fit = np.polyfit(xx, yy, 1)
        slopes.append(fit[0])
    slopes = np.array(slopes)
    attr_properties = []
    if return_attr_properties:
        attr_properties = _build_slope_attr_properties(
            valid_pairs,
            len(gdf),
            lower_field,
            upper_field,
            range2_lower_field,
            range2_upper_field,
        )
    check_spectral_canceled(canceled)
    if return_attr_properties:
        return slopes, attr_properties
    return slopes


def intersection(p1, p2):
    a1, b1 = p1[:2]
    a2, b2 = p2[:2]
    if a1 == a2:
        return np.nan
    return (b2 - b1) / (a1 - a2)


def _valid_wavelength_pairs(gdf, field_to_wl):
    pairs = [(col, field_to_wl[col]) for col in gdf.columns if col in field_to_wl]
    pairs.sort(key=lambda item: item[1])
    if not pairs:
        raise ValueError("No wavelength fields found in input data.")
    return pairs


def _nearest_field_name(valid_pairs, wavelength):
    if not valid_pairs:
        raise ValueError("No wavelength fields found in input data.")
    target = float(wavelength)
    wavelengths = [float(_wavelength) for _field_name, _wavelength in valid_pairs]
    min_wavelength = min(wavelengths)
    max_wavelength = max(wavelengths)
    if target < min_wavelength - 0.1 or target > max_wavelength + 0.1:
        raise ValueError(f"Wavelength {target} is outside the available wavelength range: {min_wavelength}-{max_wavelength}.")
    field_name, _ = min(valid_pairs, key=lambda item: abs(item[1] - target))
    return field_name

def _nearest_wavelength(valid_pairs, wavelength):
    if not valid_pairs:
        raise ValueError("No wavelength fields found in input data.")
    target = float(wavelength)
    wavelengths = [float(_wavelength) for _field_name, _wavelength in valid_pairs]
    min_wavelength = min(wavelengths)
    max_wavelength = max(wavelengths)
    if target < min_wavelength - 0.1 or target > max_wavelength + 0.1:
        raise ValueError(f"Wavelength {target} is outside the available wavelength range: {min_wavelength}-{max_wavelength}.")
    _, nearest_wavelength = min(valid_pairs, key=lambda item: abs(item[1] - target))
    return nearest_wavelength


def _nearest_wavelength_index(wavelengths, wavelength):
    if len(wavelengths) == 0:
        raise ValueError("No wavelength fields found in input data.")
    target = float(wavelength)
    wavelengths = np.array(wavelengths, dtype=float)
    min_wavelength = float(np.min(wavelengths))
    max_wavelength = float(np.max(wavelengths))
    if target < min_wavelength - 0.1 or target > max_wavelength + 0.1:
        raise ValueError(f"Wavelength {target} is outside the available wavelength range: {min_wavelength}-{max_wavelength}.")
    return int(np.argmin(np.abs(wavelengths - target)))

def _field_names_in_range(valid_pairs, start_wavelength, end_wavelength):
    return [field_name for field_name, _wavelength in _pairs_in_closed_range(valid_pairs, start_wavelength, end_wavelength)]


def _build_absorption_attr_properties(
    valid_pairs,
    row_count,
    target_from,
    target_to,
    baseline1_from,
    baseline1_to,
    baseline2_from,
    baseline2_to,
):
    return [
        _constant_string_property("abs_range_start", _nearest_field_name(valid_pairs, target_from), row_count),
        _constant_string_property("abs_range_end", _nearest_field_name(valid_pairs, target_to), row_count),
        _constant_string_property("baseline1_start", _nearest_field_name(valid_pairs, baseline1_from), row_count),
        _constant_string_property("baseline1_end", _nearest_field_name(valid_pairs, baseline1_to), row_count),
        _constant_string_property(
            "baseline2_start",
            _optional_nearest_field_name(valid_pairs, baseline2_from),
            row_count,
        ),
        _constant_string_property(
            "baseline2_end",
            _optional_nearest_field_name(valid_pairs, baseline2_to),
            row_count,
        ),
    ]


def _build_kink_attr_properties(
    valid_pairs,
    row_count,
    kink_positions,
    range1_lower_field,
    range1_upper_field,
    range2_lower_field,
    range2_upper_field,
):
    return [
        {"name": "kink_attr", "values": _nearest_field_name_values(valid_pairs, kink_positions)},
        _constant_string_property("range1_start", _nearest_field_name(valid_pairs, range1_lower_field), row_count),
        _constant_string_property("range1_end", _nearest_field_name(valid_pairs, range1_upper_field), row_count),
        _constant_string_property("range2_start", _nearest_field_name(valid_pairs, range2_lower_field), row_count),
        _constant_string_property("range2_end", _nearest_field_name(valid_pairs, range2_upper_field), row_count),
    ]


def _build_slope_attr_properties(
    valid_pairs,
    row_count,
    range1_lower_field,
    range1_upper_field,
    range2_lower_field,
    range2_upper_field,
):
    return [
        _constant_string_property("w1_start_attr", _nearest_field_name(valid_pairs, range1_lower_field), row_count),
        _constant_string_property("w1_end_attr", _nearest_field_name(valid_pairs, range1_upper_field), row_count),
        _constant_string_property(
            "w2_start_attr",
            _optional_nearest_field_name(valid_pairs, range2_lower_field),
            row_count,
        ),
        _constant_string_property(
            "w2_end_attr",
            _optional_nearest_field_name(valid_pairs, range2_upper_field),
            row_count,
        ),
    ]


def _constant_string_property(name, value, row_count):
    values = np.empty(row_count, dtype=object)
    values[:] = value
    return {"name": name, "values": values}


def _optional_nearest_field_name(valid_pairs, wavelength):
    if wavelength is None:
        return None
    return _nearest_field_name(valid_pairs, wavelength)


def _nearest_field_name_values(valid_pairs, wavelengths):
    values = np.empty(len(wavelengths), dtype=object)
    for index, wavelength in enumerate(wavelengths):
        if pd.isna(wavelength):
            values[index] = None
        else:
            values[index] = _nearest_field_name_unchecked(valid_pairs, wavelength)
    return values


def _nearest_field_name_unchecked(valid_pairs, wavelength):
    if not valid_pairs:
        raise ValueError("No wavelength fields found in input data.")
    target = float(wavelength)
    field_name, _ = min(valid_pairs, key=lambda item: abs(item[1] - target))
    return field_name


def _resolve_slope_fitting_indices(
    wavelengths,
    lower_field,
    upper_field,
    range2_lower_field,
    range2_upper_field,
):
    indices = _indices_in_closed_nearest_range(wavelengths, lower_field, upper_field)
    if range2_lower_field is not None and range2_upper_field is not None:
        indices += _indices_in_closed_nearest_range(wavelengths, range2_lower_field, range2_upper_field)
    return sorted(set(indices))


def _indices_in_closed_nearest_range(wavelengths, start_wavelength, end_wavelength):
    start_index = _nearest_wavelength_index(wavelengths, start_wavelength)
    end_index = _nearest_wavelength_index(wavelengths, end_wavelength)
    lower_index, upper_index = sorted((start_index, end_index))
    return list(range(lower_index, upper_index + 1))

def _pairs_in_closed_range(valid_pairs, start_wavelength, end_wavelength):
    lower, upper = sorted((_nearest_wavelength(valid_pairs, float(start_wavelength)), _nearest_wavelength(valid_pairs, float(end_wavelength))))
    pairs = [(field_name, wavelength) for field_name, wavelength in valid_pairs if lower <= wavelength <= upper]
    if not pairs:
        raise ValueError(f"No wavelength fields found in the selected range: {lower}-{upper}")
    return pairs


def _pairs_in_open_range(valid_pairs, start_wavelength, end_wavelength):
    lower, upper = sorted((float(start_wavelength), float(end_wavelength)))
    pairs = [(field_name, wavelength) for field_name, wavelength in valid_pairs if lower < wavelength < upper]
    if len(pairs) < 2:
        raise ValueError("Selected range does not contain enough wavelength fields.")
    return pairs


def _fields_and_wavelengths_from_pairs(pairs):
    fields = [field_name for field_name, _wavelength in pairs]
    wavelengths = np.array([wavelength for _field_name, wavelength in pairs], dtype=float)
    return fields, wavelengths
