"""Batch measurement calculation logic."""

from qgis.core import QgsWkbTypes
from shapely.geometry import LineString, Polygon
from pyproj import Geod, Transformer, CRS

from .mesh_projector import (
    area_3d_tin_from_lonlat_polygon,
    convex_hull_axes_3d,
    convex_hull_axes_ellipsoid,
    ellipsoid_axes_from_crs,
    surface_length_from_lonlat_line,
    straight_length_from_lonlat_line,
)


def batch_field_names_for_geometry(geom_type, mode):
    """Return batch result attribute names for the input layer geometry type."""
    if mode == 'area' and geom_type == QgsWkbTypes.PolygonGeometry:
        return (
            "fid",                      # Feature ID.
            "Total_Area_Ellipsoidal",   # Total area on the ellipsoid of revolution.
            "Total_Area_3D_Model",      # Total area on the 3D model.
            "Perimeter_Ellipsoidal",    # Perimeter on the ellipsoid of revolution.
            "Perimeter_3D_Model",       # Perimeter on the 3D model.
            "Major_Axis_Ellipsoidal",   # Major axis of each polygon's convex hull on the ellipsoid.
            "Major_Axis_3D_Model",      # Major axis of each polygon's convex hull on the 3D model.
            "Minor_Axis_Ellipsoidal",   # Minor axis of each polygon's convex hull on the ellipsoid.
            "Minor_Axis_3D_Model",      # Minor axis of each polygon's convex hull on the 3D model.
        )
    if mode in ("length_surface", "length_straight") and geom_type in (
        QgsWkbTypes.LineGeometry,
        QgsWkbTypes.PolygonGeometry,
    ):
        return ("fid", "Total_Length_Ellipsoidal", "Total_Length_3D_Model")
    return ()


def measure_batch_feature(fid, geom, geom_type, layer_crs, mesh, face_index, mode, length_divisor=1.0, area_divisor=1.0):
    if geom is None or geom.isEmpty():
        raise ValueError("empty geometry")
    if QgsWkbTypes.isMultiType(geom.wkbType()):
        raise ValueError("multipart geometry is not supported")

    if mode == 'area' and geom_type == QgsWkbTypes.PolygonGeometry:
        if not geom.isGeosValid():
            raise ValueError("invalid polygon geometry")

        polygons = [geom]

        ellipsoid_context = build_ellipsoid_context(layer_crs)
        area_ellip, perimeter_ellip = polygon_area_on_ellipsoid(polygons, ellipsoid_context)
        major_axis_ellip, minor_axis_ellip = polygon_axes_on_ellipsoid(polygons, ellipsoid_context)

        area_3d = None
        perimeter_3d = None
        major_axis_3d = None
        minor_axis_3d = None
        if mesh is not None and face_index is not None:
            area_3d = polygon_area_on_mesh(polygons, mesh, face_index, ellipsoid_context)
            perimeter_3d = polygon_perimeter_on_mesh(polygons, mesh, face_index, ellipsoid_context)
            major_axis_3d, minor_axis_3d = polygon_axes_on_mesh(polygons, mesh, face_index, ellipsoid_context)

        return {
            "fid": fid,
            "Total_Area_Ellipsoidal": convert_area_value(area_ellip, area_divisor),
            "Total_Area_3D_Model": convert_area_value(area_3d, area_divisor),
            "Perimeter_Ellipsoidal": convert_length_value(perimeter_ellip, length_divisor),
            "Perimeter_3D_Model": convert_length_value(perimeter_3d, length_divisor),
            "Major_Axis_Ellipsoidal": convert_length_value(major_axis_ellip, length_divisor),
            "Major_Axis_3D_Model": convert_length_value(major_axis_3d, length_divisor),
            "Minor_Axis_Ellipsoidal": convert_length_value(minor_axis_ellip, length_divisor),
            "Minor_Axis_3D_Model": convert_length_value(minor_axis_3d, length_divisor),
        }
    if mode in ("length_surface", "length_straight"):
        if geom_type == QgsWkbTypes.LineGeometry:
            lines = [geom]
            if not lines:
                raise ValueError("line geometry expected")
            ellipsoid_context = build_ellipsoid_context(layer_crs)
            length_ellip = sum(length_on_ellipsoid(line_geom, ellipsoid_context) for line_geom in lines)
            length_3d = None
            if mesh is not None:
                length_3d = sum(length_for_line_geom(line_geom, mesh, face_index, mode, ellipsoid_context) for line_geom in lines)
            return {
                "fid": fid,
                "Total_Length_Ellipsoidal": convert_length_value(length_ellip, length_divisor),
                "Total_Length_3D_Model": convert_length_value(length_3d, length_divisor),
            }
        
        if geom_type == QgsWkbTypes.PolygonGeometry:
            polygons = [geom]

            ellipsoid_context = build_ellipsoid_context(layer_crs)
            _, perimeter_ellip = polygon_area_on_ellipsoid(polygons, ellipsoid_context)

            perimeter_3d = None
            if mesh is not None:
                perimeter_3d = polygon_perimeter_on_mesh(polygons, mesh, face_index, ellipsoid_context)
            return {
                "fid": fid,
                "Total_Length_Ellipsoidal": convert_length_value(perimeter_ellip, length_divisor),
                "Total_Length_3D_Model": convert_length_value(perimeter_3d, length_divisor),
            }

    raise ValueError("unsupported geometry type")


def convert_length_value(value, length_divisor):
    if value is None:
        return None
    return float(value) / length_divisor


def convert_area_value(value, area_divisor):
    if value is None:
        return None
    return float(value) / area_divisor


def polygon_area_on_mesh(polygons, mesh, face_index, ellipsoid_context):
    """Calculate area on the mesh."""
    total_area = 0.0
    for poly_geom in polygons:
        poly = qgs_polygon_to_shapely(poly_geom)
        if poly is None:
            continue
        poly = transform_polygon_to_lonlat(poly, ellipsoid_context)
        area_mesh, _ = area_3d_tin_from_lonlat_polygon(
            mesh, poly, max_step_deg=0.1, build_mesh=False, _face_index=face_index,
        )
        total_area += float(area_mesh)
    return total_area


def polygon_perimeter_on_mesh(polygons, mesh, face_index, ellipsoid_context):
    """Calculate perimeter on the mesh."""
    total_length = 0.0
    for poly_geom in polygons:
        rings = poly_geom.asPolygon()
        if not rings or len(rings[0]) < 2:
            continue
        ring = rings[0] # Calculate the perimeter of the exterior ring only.
        coords = transform_ring_to_lonlat(ring, ellipsoid_context)
        total_length += surface_length_from_coords(coords, mesh, face_index, closed=True)
    return total_length


def polygon_axes_on_mesh(polygons, mesh, face_index, ellipsoid_context):
    """Calculate the major and minor axes of the convex hull on the mesh."""
    major_lengths = []
    minor_lengths = []
    for poly_geom in polygons:
        poly = qgs_polygon_to_shapely(poly_geom)
        if poly is None:
            continue
        poly = transform_polygon_to_lonlat(poly, ellipsoid_context)
        axes = convex_hull_axes_3d(mesh, poly, max_step_deg=0.1, _face_index=face_index)
        major_lengths.append(float(axes["major_axis_length"]))
        minor_lengths.append(float(axes["minor_axis_length"]))
    if not major_lengths:
        return None, None
    return sum(major_lengths), sum(minor_lengths)


def polygon_area_on_ellipsoid(polygons, ellipsoid_context):
    """Calculate area on the ellipsoid."""
    total_area = 0.0
    total_length = 0.0
    for poly_geom in polygons:
        rings = poly_geom.asPolygon() # rings[0] is the exterior; subsequent rings are holes.
        if not rings or len(rings[0]) < 3:
            continue
        
        # Calculate the area and perimeter of the polygon's exterior ring.
        exterior = transform_ring_to_lonlat(rings[0], ellipsoid_context) # Get exterior ring coordinates.
        exterior_area, exterior_length = ellipsoid_context["geod"].polygon_area_perimeter(
            [pt[0] for pt in exterior],
            [pt[1] for pt in exterior],
        )
        hole_area = 0.0
        # Calculate the area of the polygon's holes.
        for ring in rings[1:]:
            if len(ring) < 3:
                continue
            hole = transform_ring_to_lonlat(ring, ellipsoid_context) # Get interior ring coordinates.
            area, _ = ellipsoid_context["geod"].polygon_area_perimeter(
                [pt[0] for pt in hole],
                [pt[1] for pt in hole],
            )
            hole_area += abs(float(area))
        total_area += max(abs(float(exterior_area)) - hole_area, 0.0)
        total_length += float(exterior_length)
    return total_area, total_length


def polygon_axes_on_ellipsoid(polygons, ellipsoid_context):
    """Calculate the major and minor axes of the convex hull."""
    a, b, c = ellipsoid_context["ellipsoid_axes"]
    major_lengths = []
    minor_lengths = []
    for poly_geom in polygons:
        poly = qgs_polygon_to_shapely(poly_geom)
        if poly is None:
            continue
        poly_lonlat = transform_polygon_to_lonlat(poly, ellipsoid_context)
        axes = convex_hull_axes_ellipsoid(poly_lonlat, a, b, c, max_step_deg=0.1)
        major_lengths.append(float(axes["major_axis_length"]))
        minor_lengths.append(float(axes["minor_axis_length"]))
    if not major_lengths:
        return 0.0, 0.0
    return sum(major_lengths), sum(minor_lengths)


def length_on_ellipsoid(line_geom, ellipsoid_context):
    """Calculate distance on the ellipsoid."""
    points = line_geom.asPolyline()
    if len(points) < 2:
        return 0.0
    return ring_length_on_ellipsoid(points, ellipsoid_context, closed=False)


def ring_length_on_ellipsoid(points, ellipsoid_context, closed=False):
    coords = transform_ring_to_lonlat(points, ellipsoid_context)
    if closed and coords and coords[0] != coords[-1]:
        coords.append(coords[0])
    if len(coords) < 2:
        return 0.0
    return float(ellipsoid_context["geod"].line_length(
        [pt[0] for pt in coords],
        [pt[1] for pt in coords],
    ))


def build_ellipsoid_context(layer_crs):
    """Build the CRS transformer and ellipsoid radii for distance and area calculations."""
    pyproj_crs = to_pyproj_crs(layer_crs)
    geographic_crs = pyproj_crs.geodetic_crs or pyproj_crs
    transformer = None
    if pyproj_crs != geographic_crs:
        transformer = Transformer.from_crs(pyproj_crs, geographic_crs, always_xy=True)

    ell_a, _, ell_c = ellipsoid_axes_from_crs(pyproj_crs, mesh_unit_in_metres=1.0)
    return {
        "geod": Geod(a=ell_a, b=ell_c),
        "transformer": transformer,
        "ellipsoid_axes": (ell_a, ell_a, ell_c),
    }


def transform_ring_to_lonlat(points, ellipsoid_context):
    """Convert ring coordinates to longitude and latitude for area calculations."""
    coords = [(pt.x(), pt.y()) for pt in points]
    transformer = ellipsoid_context["transformer"]
    if transformer is None:
        return coords
    xs = [coord[0] for coord in coords]
    ys = [coord[1] for coord in coords]
    lons, lats = transformer.transform(xs, ys)
    return list(zip(lons, lats))


def transform_polygon_to_lonlat(poly, ellipsoid_context):
    """Convert a Shapely polygon to a longitude/latitude polygon."""
    transformer = ellipsoid_context["transformer"]
    if transformer is None:
        return poly

    def transform_coords(coords):
        xs = [coord[0] for coord in coords]
        ys = [coord[1] for coord in coords]
        lons, lats = transformer.transform(xs, ys)
        return list(zip(lons, lats))

    shell = transform_coords(poly.exterior.coords)
    holes = [transform_coords(ring.coords) for ring in poly.interiors]
    return Polygon(shell, holes)


def to_pyproj_crs(qgs_crs):
    if qgs_crs is not None and qgs_crs.isValid():
        authid = qgs_crs.authid()
        if authid:
            try:
                return CRS.from_user_input(authid)
            except Exception:  # nosec B110
                pass
        wkt = qgs_crs.toWkt()
        if wkt:
            return CRS.from_wkt(wkt)
    return CRS.from_epsg(4326)


def qgs_polygon_to_shapely(poly_geom):
    rings = poly_geom.asPolygon()
    if not rings or len(rings[0]) < 3:
        return None
    shell = [(pt.x(), pt.y()) for pt in rings[0]]
    holes = []
    for ring in rings[1:]:
        if len(ring) >= 3:
            holes.append([(pt.x(), pt.y()) for pt in ring])
    return Polygon(shell, holes)


def length_for_line_geom(line_geom, mesh, face_index, mode, ellipsoid_context):
    points = line_geom.asPolyline()
    if len(points) < 2:
        return 0.0
    coords = transform_ring_to_lonlat(points, ellipsoid_context)

    if  mode == 'length_surface':
        return surface_length_from_coords(coords, mesh, face_index, closed=False)
    elif mode == 'length_straight':
        return straight_length_from_coords(coords, mesh, face_index, closed=False)
    raise ValueError(f"Unsupported length mode: {mode}")


def surface_length_from_coords(coords, mesh, face_index, closed=False):
    """Calculate distance along the 3D model surface."""
    if len(coords) < 2:
        return 0.0

    line_coords = list(coords)
    if closed and line_coords[0] != line_coords[-1]:
        line_coords.append(line_coords[0])

    seg_mesh, _ = surface_length_from_lonlat_line(
        mesh,
        LineString(line_coords),
        points_per_degree=10,
        _face_index=face_index
    )
    return seg_mesh

def straight_length_from_coords(coords, mesh, face_index,  closed=False):
    """Calculate distance between two points using 3D coordinates."""
    if len(coords) < 2:
        return 0.0
    
    line_coords = list(coords)
    if closed and line_coords[0] != line_coords[-1]:
        line_coords.append(line_coords[0])

    seg_mesh, _ = straight_length_from_lonlat_line(
        mesh,
        LineString(line_coords),
        _face_index=face_index
    )
    return seg_mesh