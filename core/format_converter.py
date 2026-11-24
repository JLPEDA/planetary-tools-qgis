import ast
import os

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize as rio_rasterize
from rasterio.transform import from_bounds
from shapely.affinity import translate
from shapely.geometry import Polygon, box

from ..utils.aigis_geometry import (
    adjusted_coordinates,
    create_polygon,
    line,
    read_obj_file,
    split_polygon_at_line,
    xyz_to_lon_lat,
)


custom_crs = """
GEOGCRS["162173 Ryugu (JAXA2024) - Sphere",
DATUM["162173 Ryugu (JAXA2024) - Sphere",
        ELLIPSOID["162173 Ryugu (JAXA2024) - Sphere", 448, 0,
            LENGTHUNIT["metre", 1]]],
    PRIMEM["Prime", 0,
        ANGLEUNIT["degree", 0.0174532925199433]],
CS[ellipsoidal,2],
    AXIS["Planetocentric latitude", north,ORDER[1],
    ANGLEUNIT["degree", 0.0174532925199433]],
    AXIS["Planetocentric longitude", east,ORDER[2],
    ANGLEUNIT["degree", 0.0174532925199433]]]
"""


def _wavelengths_for_fields(field_names, wavelengths=None, field_wavelengths=None):
    wl_all = (1230.33 + 18.5651 * (np.arange(128) + 1) - 0.00492138 * (np.arange(128) + 1) ** 2) / 1000.0
    if wavelengths is not None:
        wl_all = list(wavelengths)
    field_wavelengths = field_wavelengths or {}
    wavelengths = []
    for position, field_name in enumerate(field_names, start=1):
        if field_name in field_wavelengths:
            wavelengths.append(float(field_wavelengths[field_name]))
            continue
        digits = "".join(char for char in field_name if char.isdigit())
        if digits:
            index = int(digits) - 1
            if 0 <= index < len(wl_all):
                wavelengths.append(wl_all[index])
                continue
        wavelengths.append(float(position))
    return wavelengths


def load_aigis(path):
    """
    Read an AiGIS text file and return (label, unit, DataFrame).
    DataFrame columns: plate_id (int), <label> (float).
    """
    with open(path, "r") as f:
        _ = f.readline()
        label = f.readline().strip()
        unit = f.readline().strip()
        _ = f.readline()

    data = np.loadtxt(path, skiprows=4)
    col_name = f"{label} [{unit}]" if unit else label
    df = pd.DataFrame({
        "plate_id": data[:, 0].astype(int),
        col_name: data[:, 1],
    })
    return label, unit, df


def split_at_0deg(coords):
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]

    crossing = any(abs(lons[(i + 1) % 3] - lons[i]) > 180 for i in range(3))
    if not crossing:
        return [Polygon(coords)]

    unwrapped = [lons[0]]
    for i in range(1, 3):
        d = lons[i] - lons[i - 1]
        if d > 180:
            d -= 360
        elif d < -180:
            d += 360
        unwrapped.append(unwrapped[-1] + d)

    poly = Polygon(zip(unwrapped, lats))
    if not poly.is_valid:
        poly = poly.buffer(0)

    min_u, max_u = min(unwrapped), max(unwrapped)
    parts = []

    if max_u > 360:
        over = poly.intersection(box(360, -91, max_u + 1, 91))
        under = poly.intersection(box(min_u - 1, -91, 360, 91))
        if not over.is_empty:
            parts.append(translate(over, xoff=-360))
        if not under.is_empty:
            parts.append(under)
    elif min_u < 0:
        under = poly.intersection(box(min_u - 1, -91, 0, 91))
        over = poly.intersection(box(0, -91, max_u + 1, 91))
        if not under.is_empty:
            parts.append(translate(under, xoff=360))
        if not over.is_empty:
            parts.append(over)

    return parts if parts else [Polygon(coords)]


def _build_aigis_gdf(shape, aigis_files):
    import spiceypy as spice

    ext = os.path.splitext(shape)[1].lower()

    if ext == ".bds":
        handle = spice.dasopr(shape)
        dladsc = spice.dlabfs(handle)
        nv, np_count = spice.dskz02(handle, dladsc)
        vertices_xyz = spice.dskv02(handle, dladsc, 1, nv)
        plates = spice.dskp02(handle, dladsc, 1, np_count)
        spice.dascls(handle)
    elif ext == ".obj":
        verts, faces = [], []
        with open(shape) as f:
            for line_text in f:
                tok = line_text.split()
                if not tok:
                    continue
                if tok[0] == "v":
                    verts.append([float(tok[1]), float(tok[2]), float(tok[3])])
                elif tok[0] == "f":
                    faces.append([int(t.split("/")[0]) for t in tok[1:4]])
        vertices_xyz = np.array(verts)
        plates = np.array(faces)
        nv, np_count = len(verts), len(faces)
    else:
        raise ValueError(f"Unsupported format: {ext}. Please specify a .bds or .obj file.")

    latlons = np.zeros((nv, 2))
    for i, xyz in enumerate(vertices_xyz):
        _r, lon_rad, lat_rad = spice.reclat(xyz)
        latlons[i, 0] = np.degrees(lat_rad)
        latlons[i, 1] = np.degrees(lon_rad) % 360

    plate_ids = []
    polygons = []

    for pid in range(np_count):
        v_indices = plates[pid]
        coords = [(latlons[vid - 1, 1], latlons[vid - 1, 0]) for vid in v_indices]
        for poly in split_at_0deg(coords):
            plate_ids.append(pid + 1)
            polygons.append(poly)

    gdf = gpd.GeoDataFrame({"plate_id": plate_ids}, geometry=polygons, crs=custom_crs)

    for path in aigis_files:
        _label, _unit, df_aigis = load_aigis(path)
        gdf = gdf.merge(df_aigis, on="plate_id", how="left")

    return gdf


def convert_AiGIS_to_raster(potentialfile, shape, output, resolution=0.1):
    import rasterio

    gdf = _build_aigis_gdf(shape, [potentialfile])
    lon_min, lat_min, lon_max, lat_max = 0.0, -90.0, 360.0, 90.0
    width = int((lon_max - lon_min) / resolution)
    height = int((lat_max - lat_min) / resolution)
    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, width, height)

    cols = [c for c in gdf.columns if c not in ("geometry", "plate_id")]
    for col in cols:
        shapes = ((geom, float(val)) for geom, val in zip(gdf.geometry, gdf[col]))
        arr = rio_rasterize(shapes, out_shape=(height, width), transform=transform, fill=np.nan, dtype="float32")
        with rasterio.open(
            output,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="float32",
            crs=custom_crs,
            transform=transform,
            nodata=np.nan,
        ) as dst:
            dst.write(arr, 1)


def convert_AiGIS_to_vector(potentialfile, shape, output, layer="plates"):
    gdf = _build_aigis_gdf(shape, [potentialfile])
    gdf.to_file(output, driver="GPKG", layer=layer)


def convert_raster_to_AiGIS_multiwavelength(
    in_raster,
    file_path,
    out_path,
    out_path_cnt,
    header="test",
    wl=None,
    bands=None,
):
    import rasterio

    if wl is None:
        wl = [0.40, 0.48, 0.55, 0.59, 0.70, 0.86, 0.95]

    vertices, faces = read_obj_file(file_path)

    raster = rasterio.open(in_raster)
    raster.read()

    ulx, uly = raster.xy(0, 0)
    rows, cols = raster.shape
    px = raster.transform[0]
    py = raster.transform[4] * (-1)

    ulx = ulx - px / 2
    uly = uly + py / 2

    lrx = ulx + cols * px
    lry = uly - rows * py

    lon, lat = xyz_to_lon_lat(vertices)

    face_coordinates = []
    count_result = []

    for face in faces:
        coordinates = []
        for idx in face:
            lon_val = lon[idx]
            lat_val = lat[idx]

            coordinates.append((lon_val, lat_val))

        face_coordinates.append(adjusted_coordinates(coordinates))
        count_result.append(1)

    face_coordinates_np = np.array(face_coordinates, dtype=object)
    x_coords_np = np.array([[coord[0] for coord in coords] for coords in face_coordinates_np])
    y_coords_np = np.array([[coord[1] for coord in coords] for coords in face_coordinates_np])

    gx = np.mean(x_coords_np, axis=1)
    gx = np.where(gx < 0, gx + 360, gx)
    gy = np.mean(y_coords_np, axis=1)

    img_x = np.floor(gx / px).astype(int)
    img_y = np.floor((uly - gy) / py).astype(int)

    valid_indices = (
        (x_coords_np.shape[1] == 3)
        & (y_coords_np.shape[1] == 3)
        & (img_x >= 0)
        & (img_y >= 0)
        & (img_x < raster.shape[1])
        & (img_y < raster.shape[0])
    )


    invalid_indices = ~valid_indices
    img_x[invalid_indices] = 0
    img_y[invalid_indices] = 0

    if bands is None:
        bands = list(range(1, raster.count + 1))
    else:
        bands = list(bands)
    ras_v = []

    for band in bands:
        band_data = raster.read(band)
        values = band_data[img_y, img_x]
        ras_v.append(values)

    ras_v = np.array(ras_v).T

    ras_v[invalid_indices] = 0.0
    count_result = np.zeros_like(valid_indices, dtype=int)
    count_result[valid_indices] = 1

    valid_indices2 = ras_v != -1.0
    ras_v[~valid_indices2] = 0.0
    count_result[~valid_indices2[:, 0]] = 0

    with open(out_path, "w") as f:
        f.write(f"{header}\n")
        f.write("reflectance[-]\n")
        f.write("wavelength[nm]\n")
        f.write(f"{len(count_result)}\n")
        f.write("_ ")
        wl_values = [wl[band - 1] if band - 1 < len(wl) else float(band) for band in bands]
        wl_ = " ".join([f"{value:.6f}" for value in wl_values])
        f.write(wl_ + "\n")

        for idx, row in enumerate(ras_v, start=1):
            line_text = f"{idx}\t" + "\t".join([f"{value:.6f}" for value in row]) + "\n"
            f.write(line_text)

    ii = 1
    with open(out_path_cnt, "w") as f:
        f.write(f"{header}\n")
        f.write("-\n")
        f.write(f"{len(count_result)}\n")

        for i in count_result:
            f.write(f"{ii} {i:.6f}\n")
            ii = ii + 1



def convert_raster_to_AiGIS_single(in_raster, file_path, out_path, band=2):
    import rasterio

    vertices, faces = read_obj_file(file_path)

    raster = rasterio.open(in_raster)
    raster.read()

    ulx, uly = raster.xy(0, 0)
    rows, cols = raster.shape
    px = raster.transform[0]
    py = raster.transform[4] * (-1)

    ulx = ulx - px / 2
    uly = uly + py / 2

    lrx = ulx + cols * px
    lry = uly - rows * py

    vertices = vertices
    lon, lat = xyz_to_lon_lat(vertices)

    face_coordinates = []
    count_result = []

    for face in faces:
        coordinates = []
        for idx in face:
            lon_val = lon[idx]
            lat_val = lat[idx]

            coordinates.append((lon_val, lat_val))

        face_coordinates.append(adjusted_coordinates(coordinates))
        count_result.append(1)

    face_coordinates_np = np.array(face_coordinates, dtype=object)
    x_coords_np = np.array([[coord[0] for coord in coords] for coords in face_coordinates_np])
    y_coords_np = np.array([[coord[1] for coord in coords] for coords in face_coordinates_np])

    gx = np.mean(x_coords_np, axis=1)
    gx = np.where(gx < 0, gx + 360, gx)
    gy = np.mean(y_coords_np, axis=1)

    img_x = np.floor(gx / px).astype(int)
    img_y = np.floor((uly - gy) / py).astype(int)

    valid_indices = (
        (x_coords_np.shape[1] == 3)
        & (y_coords_np.shape[1] == 3)
        & (img_x >= 0)
        & (img_y >= 0)
        & (img_x < raster.shape[1])
        & (img_y < raster.shape[0])
    )


    invalid_indices = ~valid_indices
    img_x[invalid_indices] = 0
    img_y[invalid_indices] = 0

    ras_v = []

    band_data = raster.read(band)
    values = band_data[img_y, img_x]
    ras_v.append(values)

    ras_v = np.array(ras_v).T

    ras_v[invalid_indices] = 0.0
    count_result = np.zeros_like(valid_indices, dtype=int)
    count_result[valid_indices] = 1

    valid_indices2 = ras_v != -1.0
    ras_v[~valid_indices2] = 0.0
    count_result[~valid_indices2[:, 0]] = 0

    with open(out_path, "w") as f:
        f.write("ONC_reflectance\n")
        f.write("nm\n")
        f.write(f"{len(count_result)}\n")

        for idx, row in enumerate(ras_v, start=1):
            line_text = f"{idx}\t" + "\t".join([f"{value:.6f}" for value in row]) + "\n"
            f.write(line_text)



def convert_vector_to_AiGIS_multiwavelength(
    vector_path,
    file_path,
    out_path1,
    out_path2,
    header="test",
    field_names=None,
    wl=None,
    field_wavelengths=None,
):
    vertices, faces = read_obj_file(file_path)

    gdf = gpd.read_file(vector_path)

    lon, lat = xyz_to_lon_lat(vertices)

    face_coordinates = []
    average_result = []
    count_result = []

    f = 0
    for face in faces:
        coordinates = []
        for idx in face:
            lon_val = lon[idx]
            lat_val = lat[idx]

            coordinates.append((lon_val, lat_val))
        face_coordinates.append(coordinates)

        if coordinates:
            coordinates.append(coordinates[0])

        poly = create_polygon(coordinates)
        try:
            split_polygons = split_polygon_at_line(poly, line)
        except Exception as e:
            print(f"Error splitting feature {f}: {e}")
            continue

        if not split_polygons:
            overlap = gdf[gdf.geometry.intersects(poly)]
        else:
            tmp1 = gdf[gdf.geometry.intersects(split_polygons[0])]
            tmp2 = gdf[gdf.geometry.intersects(split_polygons[1])]
            con = pd.concat([tmp1, tmp2])
            overlap = con.drop_duplicates().reset_index(drop=True)

        if field_names is None:
            columns_to_keep = [col for col in overlap.columns if "wl" in col]
        else:
            columns_to_keep = list(field_names)

        if columns_to_keep:
            if field_names is None:
                ave_value = overlap[columns_to_keep].select_dtypes(include="number").mean(axis=0)
            else:
                ave_value = overlap[columns_to_keep].apply(pd.to_numeric, errors="coerce").mean(axis=0)
            count = len(overlap)

        else:
            ave_value = None
            count = None

        if isinstance(ave_value, pd.Series):
            ave_value_dict = ave_value.to_dict()
        elif isinstance(ave_value, str):
            ave_value_dict = ast.literal_eval(ave_value)
        else:
            ave_value_dict = {}

        values = list(ave_value_dict.values())

        average_result.append(values)
        count_result.append(count)

        face_coordinates.append(coordinates)

        f = f + 1

    n = np.arange(128) + 1
    wl_all = (1230.33 + 18.5651 * n - 0.00492138 * n**2) / 1000.0

    if field_names is None:
        selected_wavelengths = wl_all[30:103]
    else:
        selected_wavelengths = _wavelengths_for_fields(field_names, wl, field_wavelengths)

    with open(out_path1, "w") as f:
        f.write(f"{header}\n")
        f.write("reflectance[-]\n")
        f.write("wavelength[μm]\n")
        f.write(f"{len(average_result)}\n")
        f.write("_ ")
        wl = " ".join([f"{value:.6f}" for value in selected_wavelengths])
        f.write(wl + "\n")

        ii = 1
        for i in average_result:
            if field_names is None:
                min_wl = wl_all[30]
                max_wl = wl_all[103]
                indices = [k for k, wl in enumerate(wl_all) if min_wl <= wl <= max_wl]
                selected_reflectance = [i[k] for k in indices]
            else:
                selected_reflectance = i

            formatted_reflectance = " ".join(
                "0.0" if str(r).strip().lower() == "nan" else f"{float(r):.6f}"
                for r in selected_reflectance
            )

            f.write(f"{ii} {formatted_reflectance}\n")
            ii = ii + 1

    ii = 1
    with open(out_path2, "w") as f:
        f.write(f"{header}\n")
        f.write("-\n")
        f.write(f"{len(average_result)}\n")
        for i in count_result:
            f.write(f"{ii} {i:.6f}\n")
            ii = ii + 1



def convert_vector_to_AiGIS_single(vector_path, file_path, out_path1, out_path2, header="test", field_name=None):
    vertices, faces = read_obj_file(file_path)
    gdf = gpd.read_file(vector_path)
    lon, lat = xyz_to_lon_lat(vertices)

    if field_name is None:
        wl_columns = [column for column in gdf.columns if "wl" in column]
        if not wl_columns:
            raise ValueError("No 'wl' columns were found in the vector input.")
        if "wl70" in wl_columns:
            field_name = "wl70"
        else:
            field_name = sorted(wl_columns)[0]
    if field_name not in gdf.columns:
        raise ValueError(f"Field '{field_name}' was not found in the vector input.")

    map_values = []
    count_result = []

    for face in faces:
        coordinates = []
        for idx in face:
            coordinates.append((lon[idx], lat[idx]))
        if coordinates:
            coordinates.append(coordinates[0])

        poly = create_polygon(coordinates)
        try:
            split_polygons = split_polygon_at_line(poly, line)
        except Exception as e:
            print(f"Error splitting feature: {e}")
            continue

        if not split_polygons:
            overlap = gdf[gdf.geometry.intersects(poly)]
        else:
            tmp1 = gdf[gdf.geometry.intersects(split_polygons[0])]
            tmp2 = gdf[gdf.geometry.intersects(split_polygons[1])]
            overlap = pd.concat([tmp1, tmp2]).drop_duplicates().reset_index(drop=True)

        if overlap.empty:
            map_values.append(0.0)
            count_result.append(0)
            continue

        mean_value = pd.to_numeric(overlap[field_name], errors="coerce").mean()
        if pd.isna(mean_value):
            mean_value = 0.0
        map_values.append(float(mean_value))
        count_result.append(len(overlap))

    with open(out_path1, "w") as file_obj:
        file_obj.write(f"{header}\n")
        file_obj.write("reflectance[-]\n")
        file_obj.write("wavelength[μm]\n")
        file_obj.write(f"{len(map_values)}\n")
        for idx, value in enumerate(map_values, start=1):
            file_obj.write(f"{idx} {value:.6f}\n")

    with open(out_path2, "w") as file_obj:
        file_obj.write(f"{header}\n")
        file_obj.write("-\n")
        file_obj.write(f"{len(count_result)}\n")
        for idx, count in enumerate(count_result, start=1):
            file_obj.write(f"{idx} {count:.6f}\n")



def count_output_path(output_path, suffix):
    base, ext = os.path.splitext(output_path)
    return f"{base}{suffix}{ext or '.txt'}"
