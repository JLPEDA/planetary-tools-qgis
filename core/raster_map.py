"""Raster map creation logic based on the rasterize sample notebook."""

from collections import defaultdict

import numpy as np


def stat_function(stat):
    functions = {
        "median": np.nanmedian,
        "max": np.nanmax,
        "min": np.nanmin,
        "mean": np.nanmean,
    }
    key = stat.lower()
    if key not in functions:
        raise ValueError(f"Unsupported rasterize statistic: {stat}")
    return functions[key]


def poly_to_raster_pixelwise_stat(
    shapes,
    values,
    out_shape,
    transform,
    stat="median",
    batch_size=100,
    progress_callback=None,
    canceled=None,
):
    from rasterio import features

    stat_func = stat_function(stat)
    merged_map = defaultdict(list)
    overlap_mask = np.zeros(out_shape, dtype=np.uint16)
    total = max(len(shapes), 1)

    for start in range(0, len(shapes), batch_size):
        if canceled and canceled():
            return None, None

        batch_shapes = shapes[start : start + batch_size]
        batch_values = values[start : start + batch_size]

        for geom, val in zip(batch_shapes, batch_values):
            if geom is None or val is None:
                continue
            try:
                if np.isnan(val):
                    continue
            except TypeError:
                pass

            mask = features.rasterize(
                [(geom, 1)],
                out_shape=out_shape,
                transform=transform,
                fill=0,
                all_touched=True,
                dtype=np.uint8,
            )
            overlap_mask += mask
            ys, xs = np.where(mask == 1)
            for y, x in zip(ys, xs):
                merged_map[(y, x)].append(val)

        if progress_callback:
            progress_callback(int(((start + len(batch_shapes)) / total) * 100))

    result = np.full(out_shape, np.nan, dtype=np.float32)
    for (y, x), val_list in merged_map.items():
        vals = np.array(val_list, dtype=np.float64)
        result[y, x] = stat_func(vals)

    return result, overlap_mask


def poly_to_raster_weighted(shapes, values, out_shape, transform, progress_callback=None, canceled=None):
    from rasterio import features

    result = np.full(out_shape, np.nan, dtype=np.float32)
    weighted_sum = np.zeros(out_shape, dtype=np.float64)
    weight_sum = np.zeros(out_shape, dtype=np.float64)
    overlap_mask = np.zeros(out_shape, dtype=np.uint16)
    total = max(len(shapes), 1)

    for idx, (geom, val) in enumerate(zip(shapes, values), start=1):
        if canceled and canceled():
            return None, None
        if geom is None or val is None:
            continue
        try:
            if np.isnan(val):
                continue
        except TypeError:
            pass

        mask = features.rasterize(
            [(geom, 1)],
            out_shape=out_shape,
            transform=transform,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        )
        ys, xs = np.where(mask == 1)
        if len(ys) == 0:
            continue

        centroid = geom.centroid
        for y, x in zip(ys, xs):
            px = transform.c + (x + 0.5) * transform.a
            py = transform.f + (y + 0.5) * transform.e
            dist = np.hypot(px - centroid.x, py - centroid.y)
            weight = 1.0 / (dist + 1e-9)
            weighted_sum[y, x] += float(val) * weight
            weight_sum[y, x] += weight
            overlap_mask[y, x] += 1

        if progress_callback:
            progress_callback(int((idx / total) * 100))

    valid = weight_sum > 0
    result[valid] = weighted_sum[valid] / weight_sum[valid]
    return result, overlap_mask


def rasterize_attributes(
    vector_gdf,
    selected_attributes,
    out_shape,
    transform,
    algorithm="Median",
    batch_size=1000,
    progress_callback=None,
    canceled=None,
):
    shapes = list(vector_gdf.geometry)
    count = len(selected_attributes)
    output = (
        np.full(out_shape, np.nan, dtype=np.float32)
        if count == 1
        else np.full((count, out_shape[0], out_shape[1]), np.nan, dtype=np.float32)
    )
    overlap_mask = np.zeros(out_shape, dtype=np.uint16)

    algorithm_key = algorithm.lower()
    stat = {
        "median": "median",
        "min": "min",
        "max": "max",
        "mean": "mean",
    }.get(algorithm_key)

    for idx, attr in enumerate(selected_attributes):
        if canceled and canceled():
            return None, None
        values = vector_gdf[attr].values

        def attr_progress(value, attr_index=idx):
            if progress_callback:
                base = attr_index / max(count, 1)
                progress_callback(int((base + value / 100 / max(count, 1)) * 100))

        if algorithm_key == "weighted":
            band, overlap = poly_to_raster_weighted(
                shapes,
                values,
                out_shape,
                transform,
                progress_callback=attr_progress,
                canceled=canceled,
            )
        else:
            band, overlap = poly_to_raster_pixelwise_stat(
                shapes,
                values,
                out_shape,
                transform,
                stat=stat or "median",
                batch_size=batch_size,
                progress_callback=attr_progress,
                canceled=canceled,
            )

        if band is None:
            return None, None
        if count == 1:
            output[:, :] = band
        else:
            output[idx, :, :] = band
        overlap_mask = overlap

    return output, overlap_mask


def write_raster(output_path, data, shape, crs, transform, count, dtype, nodata):
    import rasterio

    write_data = np.asarray(data)
    if np.issubdtype(write_data.dtype, np.floating):
        write_data = np.where(np.isnan(write_data), nodata, write_data)
    write_data = write_data.astype(dtype)

    with rasterio.open(
        output_path,
        "w",
        driver="COG",
        height=shape[0],
        width=shape[1],
        count=count,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        if count == 1:
            dst.write(write_data, 1)
        else:
            dst.write(write_data)
