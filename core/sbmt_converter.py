import os

import geopandas as gpd
from shapely.geometry import GeometryCollection, LineString, MultiLineString, MultiPolygon, Polygon
from shapely.ops import split


line = LineString([(0, -90), (0, 90)])
custom_crs = None


def convert_sbmt(
    inputpath,
    crs,
    output_geometry_type="polygon",
    convert_longitude=True,
    input_lon_min=None,
    input_lon_max=None,
):
    global custom_crs
    custom_crs = crs

    gdf = gpd.read_file(inputpath)
    gdf = gdf.set_crs(custom_crs, allow_override=True)

    if "CraterID" not in gdf.columns:
        ids = range(1, len(gdf) + 1)
        gdf.insert(0, "CraterID", ids)

    do_convert_longitude = should_convert_longitude(convert_longitude)
    if do_convert_longitude:
        if input_lon_min is not None and input_lon_max is not None:
            in_range = gdf["geometry"].apply(
                lambda geometry: geometry_within_lon_range(geometry, input_lon_min, input_lon_max)
            )
            gdf = gdf[in_range].reset_index(drop=True)
            if gdf.empty:
                raise ValueError("No geometry remains within the specified longitude range.")
        gdf["geometry"] = gdf["geometry"].apply(filter_and_adjust_lines)
        gdf = gdf.dropna(subset=["geometry"]).reset_index(drop=True)

    if output_geometry_type == "line":
        if do_convert_longitude:
            return transform_line_lon(gdf)
        return gdf

    convex_hull_gdf = multilinestring_to_convex_hull_polygon(gdf)
    if do_convert_longitude:
        transformed_gdf = transform_polygon_lon(convex_hull_gdf)
    else:
        transformed_gdf = convex_hull_gdf
    return to_multipolygon_by_id(transformed_gdf)


def should_convert_longitude(convert_longitude):
    return bool(convert_longitude)


def geometry_within_lon_range(geometry, lon_min, lon_max):
    lons = collect_longitudes(geometry)
    return bool(lons) and all(lon_min <= lon <= lon_max for lon in lons)


def collect_longitudes(geometry):
    if geometry is None or geometry.is_empty:
        return []

    if isinstance(geometry, LineString):
        return [coord[0] for coord in geometry.coords]

    if isinstance(geometry, Polygon):
        lons = [coord[0] for coord in geometry.exterior.coords]
        for ring in geometry.interiors:
            lons.extend(coord[0] for coord in ring.coords)
        return lons

    if isinstance(geometry, (MultiLineString, MultiPolygon, GeometryCollection)):
        lons = []
        for part in geometry.geoms:
            lons.extend(collect_longitudes(part))
        return lons

    if hasattr(geometry, "coords"):
        return [coord[0] for coord in geometry.coords]

    return []


def to_multipolygon_by_id(gdf, id_field="CraterID"):
    if gdf.empty:
        return gdf
    if id_field not in gdf.columns:
        return gdf

    rows = []
    for crater_id, group in gdf.groupby(id_field, sort=False):
        polygons = []
        for geom in group.geometry:
            if geom is None or geom.is_empty:
                continue
            if isinstance(geom, Polygon):
                polygons.append(geom)
            elif isinstance(geom, MultiPolygon):
                polygons.extend(list(geom.geoms))

        if not polygons:
            continue

        row = group.iloc[0].copy()
        row.geometry = MultiPolygon(polygons)
        rows.append(row)

    if not rows:
        return gpd.GeoDataFrame(columns=gdf.columns, crs=gdf.crs)
    return gpd.GeoDataFrame(rows, columns=gdf.columns, crs=gdf.crs).reset_index(drop=True)


def multilinestring_to_convex_hull_polygon(gdf):
    """Convert a MultiLineString to a polygon using its convex hull."""

    convex_hull_geometries = []
    for geometry in gdf.geometry:
        if geometry.geom_type == "MultiLineString":
            all_coords = []
            for line in geometry.geoms:
                all_coords.extend(list(line.coords))

            if len(all_coords) > 2:
                convex_hull = Polygon(all_coords).convex_hull
                convex_hull_geometries.append(convex_hull)
            else:
                convex_hull_geometries.append(None)
        else:
            convex_hull_geometries.append(None)

    return gpd.GeoDataFrame(gdf.drop("geometry", axis=1), geometry=convex_hull_geometries, crs=gdf.crs)


def split_polygon_at_line(polygon, line):
    result = []
    try:
        if polygon.intersects(line):
            split_result = split(polygon, line)
            if isinstance(split_result, GeometryCollection):
                for part in split_result.geoms:
                    if not part.is_empty:
                        result.append(part)
            else:
                if not split_result.is_empty:
                    result.append(split_result)
    except Exception as e:
        print(f"Error in split_polygon_at_line: {e}")
    return result


def split_line_at_line(linestring, line):
    result = []
    try:
        if not linestring.intersects(line):
            return [linestring]

        split_result = split(linestring, line)
        if isinstance(split_result, GeometryCollection):
            parts = split_result.geoms
        else:
            parts = [split_result]

        for part in parts:
            if isinstance(part, LineString) and not part.is_empty:
                result.append(part)
    except Exception as e:
        print(f"Error in split_line_at_line: {e}")
        return [linestring]
    return result if result else [linestring]


def contains_negative_longitude(polygon):
    """Check whether a polygon contains longitudes at or below zero degrees."""
    if not isinstance(polygon, Polygon):
        raise ValueError("Input must be a shapely Polygon.")
    for lon, lat in polygon.exterior.coords:
        if lon < 0:
            return True
    return False


def adjust_polygon_coordinates(polygon):
    """Convert polygon longitudes from -180..180 degrees to 0..360 degrees."""
    exterior_coords = list(polygon.exterior.coords)
    holes = list(polygon.interiors)

    if contains_negative_longitude(polygon):
        exterior_coords = [(lon + 360, lat) for lon, lat in polygon.exterior.coords]
        holes = []
        for interior in polygon.interiors:
            interior_coords = [(lon + 360, lat) for lon, lat in interior.coords]
            holes.append(Polygon(interior_coords).exterior)
    return Polygon(exterior_coords, holes)


def contains_negative_longitude_line(linestring):
    for coord in linestring.coords:
        if coord[0] < 0:
            return True
    return False


def adjust_line_coordinates(linestring):
    if not contains_negative_longitude_line(linestring):
        return linestring

    adjusted_coords = []
    for coord in linestring.coords:
        lon = coord[0]
        if lon < 0:
            lon += 360
        elif lon == 0:
            lon = 360
        adjusted_coords.append((lon, coord[1], *coord[2:]))
    return LineString(adjusted_coords)


def transform_polygon_lon(gdf):
    new_gdf_list = []
    for index, row in gdf.iterrows():
        geom = row.geometry
        try:
            split_polygons = split_polygon_at_line(geom, line)
        except Exception as e:
            print(f"Error splitting feature {index}: {e}")
            continue
        if not split_polygons:
            if isinstance(geom, Polygon):
                geom = adjust_polygon_coordinates(geom)
            new_row = row.copy()
            new_row.geometry = geom
            new_gdf_list.append(new_row)
        else:
            for poly in split_polygons:
                if not poly.is_empty:
                    if isinstance(poly, Polygon):
                        poly = adjust_polygon_coordinates(poly)
                    new_row = row.copy()
                    new_row.geometry = poly
                    new_gdf_list.append(new_row)
    return gpd.GeoDataFrame(new_gdf_list, crs=custom_crs).reset_index(drop=True)


def transform_line_lon(gdf):
    new_gdf_list = []
    for index, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        lines = list(geom.geoms) if isinstance(geom, MultiLineString) else [geom]
        transformed_lines = []
        for linestring in lines:
            if not isinstance(linestring, LineString) or linestring.is_empty:
                continue

            try:
                split_lines = split_line_at_line(linestring, line)
            except Exception as e:
                print(f"Error splitting line feature {index}: {e}")
                continue

            for split_line in split_lines:
                if not split_line.is_empty:
                    transformed_lines.append(adjust_line_coordinates(split_line))

        if transformed_lines:
            new_row = row.copy()
            new_row.geometry = MultiLineString(transformed_lines)
            new_gdf_list.append(new_row)
    return gpd.GeoDataFrame(new_gdf_list, crs=custom_crs).reset_index(drop=True)


def filter_and_adjust_lines(geometry):
    lines = []
    if isinstance(geometry, LineString):
        lines = [geometry]
    elif isinstance(geometry, MultiLineString):
        lines = list(geometry.geoms)
    lines = [line for line in lines if not line.is_empty and len(line.coords) >= 2]
    if not lines:
        return None

    all_lons = []
    for line in lines:
        lons = [coord[0] for coord in line.coords]
        all_lons.extend(lons)
    global_min_lon = min(all_lons)
    global_max_lon = max(all_lons)
    if global_max_lon - global_min_lon < 355:
        return MultiLineString(lines)
    else:
        filtered_lines = []
        for line in lines:
            lons = [coord[0] for coord in line.coords]
            if max(lons) - min(lons) < 355:
                adjusted_coords = [(lon + 360 if lon < 0 else lon, lat) for lon, lat in line.coords]
                filtered_lines.append(LineString(adjusted_coords))
            else:
                continue
        return MultiLineString(filtered_lines) if filtered_lines else None


def save_gdf(gdf, outputpath):
    ext = os.path.splitext(outputpath)[1].lower()
    if ext == ".shp":
        driver = "ESRI Shapefile"
    else:
        driver = "GPKG"
    gdf.to_file(outputpath, driver=driver)
