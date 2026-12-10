from shapely.geometry import LineString, Polygon, MultiLineString
from shapely.ops import triangulate
from .crs_utils import sph2cart, unwrap_ring_lons, unwrap_lons
import numpy as np
import pyvista as pv 
import pandas as pd
import geopandas as gpd
from shapely.prepared import prep
from scipy.spatial import ConvexHull
from scipy.spatial import cKDTree
import shapely

def build_face_index(mesh: pv.PolyData):
    """Index mesh faces with a KD-tree and bounding boxes, handling 360-degree crossings."""
    vertices  = mesh.points
    faces_raw = mesh.faces.reshape(-1, 4)
    faces     = faces_raw[faces_raw[:, 0] == 3][:, 1:]
    N = len(faces)

    r_all      = np.linalg.norm(vertices, axis=1)
    lon_np     = np.degrees(np.arctan2(vertices[:, 1], vertices[:, 0])) % 360
    lat_np     = np.degrees(np.arcsin(np.clip(vertices[:, 2] / r_all, -1, 1)))
    tri_lon    = lon_np[faces]
    tri_lat    = lat_np[faces]
    lon_centers = np.median(tri_lon, axis=1)
    tri_lon_u  = ((tri_lon - lon_centers[:, None] + 180) % 360) - 180 + lon_centers[:, None]
    centroids  = np.column_stack([lon_centers, tri_lat.mean(axis=1)])

    bbox = np.column_stack([
      tri_lon_u.min(axis=1), tri_lat.min(axis=1),
      tri_lon_u.max(axis=1), tri_lat.max(axis=1),
    ])

    # Handle 360-degree crossings with a tripled KD-tree including centroids shifted by +/-360.
    centroids_ext = np.vstack([centroids, centroids + [360, 0], centroids - [360, 0]])
    kdtree_map    = np.tile(np.arange(N), 3)
    kdtree        = cKDTree(centroids_ext)

    face_data = {
        'N':          N,
        'tri_lon_u':  tri_lon_u,
        'tri_lat':    tri_lat,
        'lon_center': lon_centers,
        'verts3d':    vertices[faces],
        'centroids':  centroids,
        'kdtree':     kdtree,
        'kdtree_map': kdtree_map,
        'bbox': bbox,
    }
    return face_data

def _extract_lonlat(gdf, lon_field=None, lat_field=None):
    if lon_field and lat_field:
        return (np.asarray(gdf[lon_field].to_numpy(), dtype=float),
                np.asarray(gdf[lat_field].to_numpy(), dtype=float))
    if not gdf.geom_type.isin(['Point']).all():
        raise ValueError("If lon/lat columns are not specified, the geometry must be Point.")
    return gdf.geometry.x.to_numpy(dtype=float), gdf.geometry.y.to_numpy(dtype=float)

def _point_z_safe(pt):
    """Safely get Z from a Shapely Point, returning np.nan if unavailable."""
    try:
        return pt.z  # Available for a Shapely 3D Point.
    except Exception:
        try:
            c = pt.coords[0]
            return c[2] if len(c) >= 3 else np.nan
        except Exception:
            return np.nan
        
def _surface_points_batch(lons_deg, lats_deg, face_data, k=8):
    """
    Convert arrays of (lon, lat) to 3D mesh surface coordinates in a batch.
    Fully replaces ray_trace and handles 360-degree crossings.
    """
    lons_arr = np.asarray(lons_deg, dtype=float)
    lats_arr = np.asarray(lats_deg, dtype=float)
    n        = len(lons_arr)

    pts = np.column_stack([lons_arr % 360, lats_arr])
    _, idx_ext = face_data['kdtree'].query(pts, k=k)
    indices    = face_data['kdtree_map'][idx_ext]          # (n, k) original face indices.

    tri_lon_u  = face_data['tri_lon_u']
    tri_lat    = face_data['tri_lat']
    lon_center = face_data['lon_center']

    pt_to_face = indices[:, 0].copy()
    pt_found   = np.zeros(n, dtype=bool)

    for ki in range(k):
        if pt_found.all():
            break
        fi     = indices[:, ki]
        lc     = lon_center[fi]
        lons_u = ((lons_arr % 360 - lc + 180) % 360) - 180 + lc
        A  = np.column_stack([tri_lon_u[fi, 0], tri_lat[fi, 0]])
        B  = np.column_stack([tri_lon_u[fi, 1], tri_lat[fi, 1]])
        C  = np.column_stack([tri_lon_u[fi, 2], tri_lat[fi, 2]])
        P  = np.column_stack([lons_u, lats_arr])
        v0 = B - A;  v1 = C - A;  v2 = P - A
        denom     = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        safe      = np.abs(denom) > 1e-15
        d         = np.where(safe, denom, 1.0)
        vs        = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / d
        ws        = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / d
        inside    = safe & (1.0 - vs - ws >= -1e-10) & (vs >= -1e-10) & (ws >= -1e-10)
        new_found = inside & ~pt_found
        pt_to_face = np.where(new_found, fi, pt_to_face)
        pt_found  |= new_found

    fi     = pt_to_face
    all_V  = face_data['verts3d'][fi]
    lu_f   = tri_lon_u[fi];  la_f = tri_lat[fi];  lc_f = lon_center[fi]
    lons_u = ((lons_arr % 360 - lc_f + 180) % 360) - 180 + lc_f
    A  = np.column_stack([lu_f[:, 0], la_f[:, 0]])
    B  = np.column_stack([lu_f[:, 1], la_f[:, 1]])
    C  = np.column_stack([lu_f[:, 2], la_f[:, 2]])
    P  = np.column_stack([lons_u, lats_arr])
    v0 = B - A;  v1 = C - A;  v2 = P - A
    denom = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    denom = np.where(np.abs(denom) > 1e-15, denom, 1.0)
    vs = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / denom
    ws = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / denom
    us = 1.0 - vs - ws
    return us[:, None] * all_V[:, 0] + vs[:, None] * all_V[:, 1] + ws[:, None] * all_V[:, 2]
        
def create_point_cloud_on_mesh(
    points_wkts,
    mesh: pv.PolyData,
    display_polygon=None,
    lon_field=None,
    lat_field=None,
    z_field=None,         # E.g., 'radius' (absolute radius) or 'height' (surface offset).
    prefer="auto",        # "auto" | "z" | "sph" | "raycast"
    z_mode="absolute",    # "absolute" or "offset" when prefer='z'.
    z_source="geometry",     # "field" | "geometry"
    z_scale=1.0,          # Unit conversion factor (default 1.0 means no conversion).
    r_for_sph=None,       # Radius for prefer='sph'; infer from the mesh if None.
    attach_attrs=True,     # Attach attributes to the point cloud's point data.
    _face_index=None,
):
    """
    Place GeoDataFrame points in 3D and return pv.PolyData.

    prefer:
      'auto'    : use 'z' if Z information is available, otherwise 'surface'.
      'surface' : project onto the mesh (faster than legacy 'raycast'; no ray_trace).
      'sph'     : use a spherical approximation (fastest, less accurate).
      'z'       : position using z_field/geometry Z values interpreted by z_mode.
    """

    # Convert WKT to a GeoDataFrame.
    d = {'wkt': points_wkts}
    df = pd.DataFrame(d)
    gs = gpd.GeoSeries.from_wkt(df["wkt"].to_numpy())
    gdf_points = gpd.GeoDataFrame(df, geometry=gs)

    # Accept 'raycast' for backward compatibility.
    if prefer == 'raycast':
        prefer = 'surface'

    if display_polygon is not None:
        inside_flags = gdf_points.within(display_polygon)

        # Keep only points inside the polygon.
        gdf_points = gdf_points[inside_flags].copy()
        lons, lats = _extract_lonlat(gdf_points, lon_field, lat_field)
    else:
        # Keep all points if the extent polygon is missing or invalid.
        lons, lats = _extract_lonlat(gdf_points, lon_field, lat_field)

    # Check for Z values: has_z.
    if prefer == 'auto':
        if z_source == 'field':
            has_z = (
                z_field
                and z_field in gdf_points.columns
                and pd.to_numeric(gdf_points[z_field], errors='coerce').notna().any()
            )
        elif z_source == 'geometry':
            has_z = (
                gdf_points.geom_type.isin(['Point']).all()
                and gdf_points.geometry.has_z.all()
            )
        else:
            has_z = False
        prefer = 'z' if has_z else 'surface'
    
    # Modes requiring a face_index.
    face_data = None
    if prefer in ('surface',) or (prefer == 'z' and z_mode == 'offset'):
        face_data = _face_index if _face_index is not None else build_face_index(mesh)
    
    if prefer == 'sph':
        if r_for_sph is None:
            r_for_sph = float(np.median(np.linalg.norm(mesh.points, axis=1)))
        xyz = sph2cart(lons, lats, r_for_sph)

    elif prefer == 'surface':
        xyz = _surface_points_batch(lons, lats, face_data)

    elif prefer == 'z':
        if z_source == 'field':
            zs = pd.to_numeric(gdf_points[z_field], errors='coerce').to_numpy(dtype=float)
        else:
            zs = np.array([_point_z_safe(pt) for pt in gdf_points.geometry], dtype=float)
        zs = zs * float(z_scale)

        if z_mode == 'absolute':
            # XYZ = sph2cart(lon, lat, 1.0) * z, interpreting z as the radius.
            xyz = sph2cart(lons, lats, 1.0) * zs[:, None]
        else:  # offset: surface radius + Z offset.
            surf_pts = _surface_points_batch(lons, lats, face_data)
            r_surf   = np.linalg.norm(surf_pts, axis=1)
            xyz      = sph2cart(lons, lats, 1.0) * (r_surf + zs)[:, None]
    else:
        raise ValueError("prefer must be one of 'auto', 'surface', 'sph', or 'z'")

    cloud = pv.PolyData(xyz)
    if attach_attrs:
        for col in gdf_points.columns:
            if col == gdf_points.geometry.name:
                continue
            vals = gdf_points[col].to_numpy()
            if len(vals) == xyz.shape[0]:
                try:
                    cloud[col] = np.asarray(vals)
                except Exception:  # nosec B110
                    pass
    return cloud


def interpolate_line_by_length(line: LineString, points_per_degree=5):
    """Interpolate by each segment's angular distance; return [(lon, lat), ...]."""
    coords = list(line.coords)
    coords_interp = []
    for i in range(len(coords) - 1):
        lon1, lat1 = coords[i]
        lon2, lat2 = coords[i + 1]
        dist_deg = np.sqrt((lon2 - lon1)**2 + (lat2 - lat1)**2)
        n_div = max(2, int(np.ceil(dist_deg * points_per_degree)))
        ts = np.linspace(0, 1, n_div, endpoint=(i == len(coords) - 2))
        coords_interp.extend(
            (lon1 + (lon2 - lon1) * t, lat1 + (lat2 - lat1) * t) for t in ts
        )
    return coords_interp


def _densify_ring(coords_lonlat, max_step_deg=0.2):
    """Densify a (lon, lat) ring using a maximum angular step and return a closed loop."""
    lons = [c[0] for c in coords_lonlat]
    lats = [c[1] for c in coords_lonlat]
    lons_u = unwrap_ring_lons(lons)

    out_lon, out_lat = [], []
    for i in range(len(lons_u) - 1):
        lon0, lat0 = lons_u[i],   lats[i]
        lon1, lat1 = lons_u[i+1], lats[i+1]
        steps = int(np.ceil(max(abs(lon1-lon0), abs(lat1-lat0)) / max_step_deg)) + 1
        ts = np.linspace(0, 1, steps, endpoint=False)  # Leave the endpoint to the next segment.
        out_lon.extend(lon0 + (lon1-lon0) * ts)
        out_lat.extend(lat0 + (lat1-lat0) * ts)
    # Close the ring.
    out_lon.append(lons_u[-1])
    out_lat.append(lats[-1])
    return np.asarray(out_lon), np.asarray(out_lat)


def _minimum_bounding_rectangle(points_2d):
    """
    Apply rotating calipers to a 2D point cloud's convex hull to find its minimum-area bounding rectangle.

    Returns
    -------
    center   : ndarray (2,)  Rectangle center in the input coordinate system.
    major    : float          Major axis length.
    minor    : float          Minor axis length.
    major_angle : float       Major axis angle [rad], counterclockwise from the x-axis.
    """
        
    hull = ConvexHull(points_2d)
    hull_pts = points_2d[hull.vertices]
    n = len(hull_pts)

    min_area = np.inf
    best = None

    for i in range(n):
        edge = hull_pts[(i + 1) % n] - hull_pts[i]
        angle = np.arctan2(edge[1], edge[0])
        c, s = np.cos(-angle), np.sin(-angle)
        R = np.array([[c, -s], [s, c]])
        rotated = hull_pts @ R.T

        min_x, max_x = rotated[:, 0].min(), rotated[:, 0].max()
        min_y, max_y = rotated[:, 1].min(), rotated[:, 1].max()
        w, h = max_x - min_x, max_y - min_y
        area = w * h

        if area < min_area:
            min_area = area
            best = (angle, min_x, max_x, min_y, max_y, w, h)

    angle, min_x, max_x, min_y, max_y, w, h = best
    c, s = np.cos(angle), np.sin(angle)
    R_inv = np.array([[c, -s], [s, c]])

    cx2d = (min_x + max_x) / 2
    cy2d = (min_y + max_y) / 2
    center = np.array([cx2d, cy2d]) @ R_inv.T

    if w >= h:
        major, minor, major_angle = w, h, angle
    else:
        major, minor, major_angle = h, w, angle + np.pi / 2

    return center, major, minor, major_angle


def convex_hull_axes_3d(mesh: pv.PolyData, 
                        poly_lonlat: Polygon, 
                        max_step_deg: float = 0.2,
                        _face_index=None) -> dict:
    """
    Project a lon/lat polygon boundary onto a 3D mesh and find its convex hull's major and minor axes.

    Steps
    ----
    1. Densify the boundary ring.
    2. Convert vertices to 3D points by batch projection using face_index.
    3. Use PCA to project onto the best-fit plane and obtain 2D coordinates.
    4. Compute the minimum bounding rectangle with a 2D convex hull and rotating calipers.
    5. Return major/minor axis lengths and 3D direction vectors.

    Returns
    -------
    dict with keys:
        major_axis_length : float           Major axis length in mesh units.
        minor_axis_length : float           Minor axis length in mesh units.
        major_axis_dir_3d : ndarray (3,)    Major axis unit vector in 3D.
        minor_axis_dir_3d : ndarray (3,)    Minor axis unit vector in 3D.
        center_3d         : ndarray (3,)    Rectangle center in 3D.
        hull_pts_3d       : ndarray (N, 3)  Convex hull vertices in 3D.
        pts_3d            : ndarray (M, 3)  All boundary points in 3D.
    """

    # 1. Densify the boundary.
    ext = np.array(poly_lonlat.exterior.coords)
    out_lon, out_lat = _densify_ring(ext, max_step_deg=max_step_deg)
    ext_dense = np.column_stack([out_lon, out_lat])

    # Convert vertices to 3D points by batch projection using face_index.
    face_data = _face_index if _face_index is not None else build_face_index(mesh)
    pts3d = _surface_points_batch(ext_dense[:, 0], ext_dense[:, 1], face_data)

    if len(pts3d) < 3:
        raise ValueError("Cannot compute the convex hull with fewer than three 3D points.")

    # 3. Find the best-fit plane using PCA and project to 2D.
    centroid = pts3d.mean(axis=0)
    _, _, Vt = np.linalg.svd(pts3d - centroid, full_matrices=False)
    e1, e2 = Vt[0], Vt[1]
    pts2d = (pts3d - centroid) @ np.column_stack([e1, e2])

    # 4. Compute the 2D convex hull and minimum bounding rectangle.
    hull2d = ConvexHull(pts2d)
    hull_pts_2d = pts2d[hull2d.vertices]
    center2d, major_len, minor_len, major_angle = _minimum_bounding_rectangle(hull_pts_2d)

    # 5. Convert 2D axis directions to 3D vectors.
    cos_a, sin_a = np.cos(major_angle), np.sin(major_angle)
    major_dir_3d = cos_a * e1 + sin_a * e2
    minor_dir_3d = -sin_a * e1 + cos_a * e2
    major_dir_3d /= np.linalg.norm(major_dir_3d)
    minor_dir_3d /= np.linalg.norm(minor_dir_3d)

    center_3d = centroid + center2d[0] * e1 + center2d[1] * e2
    hull_pts_3d = pts3d[hull2d.vertices]

    return {
        "major_axis_length": major_len,
        "minor_axis_length": minor_len,
        "major_axis_dir_3d": major_dir_3d,
        "minor_axis_dir_3d": minor_dir_3d,
        "center_3d": center_3d,
        "hull_pts_3d": hull_pts_3d,
        "pts_3d": pts3d,
    }


def lonlat_to_ellipsoid(lon_deg: float, lat_deg: float, a: float, b: float, c: float) -> np.ndarray:
    """
    Convert planetocentric lon/lat in degrees to 3D Cartesian coordinates on a triaxial ellipsoid.

    Parameters
    ----------
    a, b, c : Ellipsoid radii along x, y, z in the same units as the mesh.
    """
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    x = a * np.cos(lat) * np.cos(lon)
    y = b * np.cos(lat) * np.sin(lon)
    z = c * np.sin(lat)
    return np.array([x, y, z], dtype=float)


# ========================
# Major and minor axes of the convex hull on an ellipsoid.
# ========================
def ellipsoid_axes_from_crs(crs, mesh_unit_in_metres: float = 1000.0):
    """
    Return radii (a, b, c) in mesh units from the ellipsoid definition in a pyproj CRS.

    For an ellipsoid of revolution: a = b = equatorial radius, c = polar radius.
    For a sphere (inverse_flattening == 0): a = b = c = sphere radius.

    Parameters
    ----------
    crs : pyproj.CRS
        For example, gdf.crs. Uses the ellipsoid's semi_major_metre and
        inverse_flattening properties.
    mesh_unit_in_metres : float
        Meters per mesh unit (1000.0 for a mesh in kilometers).

    Returns
    -------
    a, b, c : float  Ellipsoid radii along x, y, z in mesh units.
    """
    ell = crs.ellipsoid
    a_m = float(ell.semi_major_metre)       # Equatorial radius [m].
    inv_f = float(ell.inverse_flattening)   # 0.0 indicates a sphere.

    if inv_f == 0.0:                        # Sphere (e.g., Ryugu).
        c_m = a_m
    else:                                   # Ellipsoid of revolution: c = a(1 - 1/f).
        c_m = a_m * (1.0 - 1.0 / inv_f)

    s = mesh_unit_in_metres
    return a_m / s, a_m / s, c_m / s        # (a, b, c); a == b for an ellipsoid of revolution.


def convex_hull_axes_ellipsoid(poly_lonlat: Polygon, a: float, b: float, c: float, max_step_deg: float = 0.2) -> dict:
    """
    Find the major and minor axes of a lon/lat polygon's convex hull on a triaxial ellipsoid.

    Steps
    ----
    1. Densify the boundary ring.
    2. Convert lon/lat to 3D ellipsoid points (a*cos(phi)*cos(lambda), b*cos(phi)*sin(lambda), c*sin(phi)).
    3. Use PCA to project onto the best-fit plane and obtain 2D coordinates.
    4. Compute the minimum bounding rectangle with a 2D convex hull and rotating calipers.
    5. Return major/minor axis lengths and 3D direction vectors.

    Parameters
    ----------
    poly_lonlat : Shapely Polygon with (lon, lat) vertices in degrees.
    a, b, c     : Ellipsoid radii along x, y, z in the same units as the mesh.
                  Can be derived from the CRS with ellipsoid_axes_from_crs().
    max_step_deg: Boundary densification step [deg].

    Returns
    -------
    dict with keys:
        major_axis_length : float           Major axis length in mesh units.
        minor_axis_length : float           Minor axis length in mesh units.
        major_axis_dir_3d : ndarray (3,)    Major axis unit vector in 3D.
        minor_axis_dir_3d : ndarray (3,)    Minor axis unit vector in 3D.
        center_3d         : ndarray (3,)    Rectangle center in 3D.
        hull_pts_3d       : ndarray (N, 3)  Convex hull vertices in 3D.
        pts_3d            : ndarray (M, 3)  All boundary points in 3D.
    """
    # 1. Densify the boundary.
    ext = np.array(poly_lonlat.exterior.coords)
    out_lon, out_lat = _densify_ring(ext, max_step_deg=max_step_deg)
    ext_dense = np.column_stack([out_lon, out_lat])

    # 2. Convert lon/lat to 3D points on the ellipsoid.
    pts3d = np.array([lonlat_to_ellipsoid(lon, lat, a, b, c) for lon, lat in ext_dense], dtype=float)
    
    if len(pts3d) < 3:
        raise ValueError("Cannot compute the convex hull with fewer than three 3D points.")

    # 3. Find the best-fit plane using PCA and project to 2D.
    centroid = pts3d.mean(axis=0)
    _, _, Vt = np.linalg.svd(pts3d - centroid, full_matrices=False)
    e1, e2 = Vt[0], Vt[1]
    pts2d = (pts3d - centroid) @ np.column_stack([e1, e2])

    # 4. Compute the 2D convex hull and minimum bounding rectangle.
    hull2d = ConvexHull(pts2d)
    hull_pts_2d = pts2d[hull2d.vertices]
    center2d, major_len, minor_len, major_angle = _minimum_bounding_rectangle(hull_pts_2d)

    # 5. Convert 2D axis directions to 3D vectors.
    cos_a, sin_a = np.cos(major_angle), np.sin(major_angle)
    major_dir_3d = cos_a * e1 + sin_a * e2
    minor_dir_3d = -sin_a * e1 + cos_a * e2
    major_dir_3d /= np.linalg.norm(major_dir_3d)
    minor_dir_3d /= np.linalg.norm(minor_dir_3d)

    center_3d = centroid + center2d[0] * e1 + center2d[1] * e2
    hull_pts_3d = pts3d[hull2d.vertices]

    return {
        "major_axis_length": major_len,
        "minor_axis_length": minor_len,
        "major_axis_dir_3d": major_dir_3d,
        "minor_axis_dir_3d": minor_dir_3d,
        "center_3d": center_3d,
        "hull_pts_3d": hull_pts_3d,
        "pts_3d": pts3d,
    }


def area_3d_tin_from_lonlat_polygon(mesh: pv.PolyData,
                                    poly_lonlat: Polygon,
                                    max_step_deg=0.2,
                                    build_mesh=False,
                                    _face_index=None):
    """
    Densify the lon/lat polygon, triangulate in 2D, batch-project all vertices
    onto the mesh surface, and sum the 3D TIN areas without using ray_trace.

    Returns: (area_3d, tin_mesh or None).
    """
    face_data = _face_index if _face_index is not None else build_face_index(mesh)

    # Densify the exterior ring and holes.
    ext_lon, ext_lat = _densify_ring(np.array(poly_lonlat.exterior.coords), max_step_deg)
    ext_dense = np.column_stack([ext_lon, ext_lat])
    
    holes_dense = []
    for r in poly_lonlat.interiors:
        hole_lon, hole_lat = _densify_ring(np.array(r.coords), max_step_deg)
        holes_dense.append(np.column_stack([hole_lon, hole_lat]))

    poly2d = Polygon(ext_dense, holes_dense if holes_dense else None)
    if not poly2d.is_valid:
        poly2d = poly2d.buffer(0)

    # Triangulate in 2D, excluding exterior triangles.
    tris2 = [t for t in triangulate(poly2d) if t.centroid.within(poly2d)]
    if not tris2:
        return 0.0, None

    # Collect and deduplicate all triangle vertices in a batch, replacing the quantize_xy + dict loop.
    all_pts = np.vstack([np.asarray(t.exterior.coords)[:-1] for t in tris2])  # (3*M, 2)
    verts2, inv = np.unique(all_pts, axis=0, return_inverse=True)
    tri_idx = inv.reshape(-1, 3)  # (M, 3): vertex indices for each triangle.

    # Batch-project all unique vertices onto the mesh surface without ray_trace.
    P = _surface_points_batch(verts2[:, 0], verts2[:, 1], face_data)

    # Compute 3D TIN areas in a batch using NumPy cross products instead of a Python loop.
    P0 = P[tri_idx[:, 0]]  # (M, 3)
    P1 = P[tri_idx[:, 1]]  # (M, 3)
    P2 = P[tri_idx[:, 2]]  # (M, 3)
    cross  = np.cross(P1 - P0, P2 - P0)        # (M, 3)
    areas  = 0.5 * np.linalg.norm(cross, axis=1)  # (M,)
    area   = float(np.sum(areas[areas > 1e-14]))

    tin_mesh = None
    if build_mesh:
        valid = areas > 1e-14
        if valid.any():
            n_tri    = int(valid.sum())
            face_arr = np.column_stack([
                np.full(n_tri, 3, dtype=np.int64),
                tri_idx[valid],
            ]).ravel()
            tin_mesh = pv.PolyData(P, faces=face_arr)
    return area, tin_mesh

    
def surface_length_from_lonlat_line(mesh, line, points_per_degree=10, _face_index=None):
    coords_interp = interpolate_line_by_length(line, points_per_degree=points_per_degree)

    lons = np.array([c[0] for c in coords_interp])
    lats = np.array([c[1] for c in coords_interp])

    face_data = _face_index if _face_index is not None else build_face_index(mesh)
    points_on_surface = _surface_points_batch(lons, lats, face_data)

    if len(points_on_surface) < 2:
        return 0.0, None
    
    segment_lengths = np.linalg.norm(np.diff(points_on_surface, axis=0), axis=1)
    total_length    = float(segment_lengths.sum())

    return total_length, points_on_surface[-1]

def straight_length_from_lonlat_line(mesh, line, _face_index=None):
    coords_lonlat = extract_lonlat_sequence(line)

    # Batch-project all vertices onto the mesh surface, replacing the ray_trace loop.
    lons = np.array([c[0] for c in coords_lonlat])
    lats = np.array([c[1] for c in coords_lonlat])

    face_data = _face_index if _face_index is not None else build_face_index(mesh)
    points_on_surface = _surface_points_batch(lons, lats, face_data)

    if len(points_on_surface) < 2:
        return 0.0, None

    seglens = np.linalg.norm(np.diff(points_on_surface, axis=0), axis=1)
    total   = float(seglens.sum())

    return total, points_on_surface[-1]

def surface_points_from_lonlat(mesh, lons_deg, lats_deg, _face_index=None):
    face_data = _face_index if _face_index is not None else build_face_index(mesh)
    return _surface_points_batch(lons_deg, lats_deg, face_data)


def extract_lonlat_sequence(geom):
    """Return (lon, lat) coordinates from a LineString/MultiLineString without consecutive duplicates."""
    coords = []
    if isinstance(geom, LineString):
        coords = list(geom.coords)
    elif isinstance(geom, MultiLineString):
        for ls in geom.geoms:
            coords.extend(list(ls.coords))
    else:
        raise ValueError("Geometry must be LineString or MultiLineString")
    out = [coords[0]]
    for p in coords[1:]:
        if p[0] != out[-1][0] or p[1] != out[-1][1]:
            out.append(p)
    return out

def _barycentric_batch(pts2d, A, B, C):
    v0 = B - A;  v1 = C - A;  v2 = pts2d - A
    denom = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(denom) < 1e-15:
        return np.full((len(pts2d), 3), 1 / 3)
    vs = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / denom
    ws = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / denom
    return np.column_stack([1.0 - vs - ws, vs, ws])

# ============================================================
# Helpers for 360-degree crossings.
# ============================================================

def _normalize_polygon_lon(poly):
    """
    Align polygon longitudes with the face index coordinate system.
    Handle [-180, 180] notation and 360-degree crossings (e.g., 350 to 370).

    Returns
    -------
    poly_n   : Normalized Polygon.
    clon     : Polygon centroid longitude in [0, 360), used to shift face bounding boxes.
    """
    raw = np.array([c[0] for c in poly.exterior.coords])
    # Normalize to [0, 360), unwrap, and then compute the centroid.
    clon = float(np.median(unwrap_ring_lons(raw % 360))) % 360

    def _shift(coords):
        pts = np.array(list(coords), dtype=float)
        pts[:, 0] = ((pts[:, 0] % 360 - clon + 180) % 360) - 180 + clon
        return list(map(tuple, pts))

    return Polygon(_shift(poly.exterior.coords),
                   [_shift(r.coords) for r in poly.interiors]), clon

# ============================================================
# Patch generation helpers with 360-degree crossing support.
# ============================================================

def _bbox_candidates(poly_n, clon, face_data):
    """
    Return faces overlapping the bounding box of the normalized polygon poly_n.
    Use clon to align face bounding boxes with the coordinate system of poly_n.
    """
    mn_lon, mn_lat, mx_lon, mx_lat = poly_n.bounds
    b  = face_data['bbox']          # (N, 4) in per-face coordinates.
    fc = face_data['centroids'][:, 0]  # (N,) ∈ [0,360)

    # Shift required to normalize face centroids around clon.
    fc_shift = ((fc - clon + 180) % 360) - 180 + clon - fc  # (N,)

    mask = ((b[:, 0] + fc_shift <= mx_lon) & (b[:, 2] + fc_shift >= mn_lon) &
            (b[:, 1]            <= mx_lat) & (b[:, 3]            >= mn_lat))
    return np.where(mask)[0]

def _make_face_polys(indices, face_data, clon):
    """
    Create Shapely Polygons for the specified faces in a batch.
    Shift longitudes around clon to match the polygon's coordinate system.
    """
    n = len(indices)
    if n == 0:
        return np.empty(0, dtype=object)
    lu = face_data['tri_lon_u'][indices].copy()  # (n, 3) unwrapped per-face longitudes.
    la = face_data['tri_lat'][indices]           # (n, 3)
    fc = face_data['centroids'][indices, 0]      # (n,)
    fc_shift = ((fc - clon + 180) % 360) - 180 + clon - fc  # (n,)
    lu_n = lu + fc_shift[:, None]                # Same coordinate system as poly_n.
    xy = np.stack([lu_n, la], axis=2)
    cl = np.concatenate([xy, xy[:, :1]], axis=1)
    rf = np.arange(0, n*4+1, 4, dtype=np.int32)
    pf = np.arange(0, n+1,   1, dtype=np.int32)
    return shapely.from_ragged_array(3, cl.reshape(-1, 2), (rf, pf))

# ============================================================
# Outlines: SciPy KD-tree and vectorized point-in-triangle tests with 360-degree crossing support.
# ============================================================

def _outline_points_batch(lons_deg, lats_deg, face_data, k=8):
    lons_arr = np.asarray(lons_deg, dtype=float)
    lats_arr = np.asarray(lats_deg, dtype=float)
    n = len(lons_arr)

    # Normalize to [0, 360) before querying; the tripled KD-tree handles boundary crossings.
    pts = np.column_stack([lons_arr % 360, lats_arr])
    _, idx_ext = face_data['kdtree'].query(pts, k=k)          # (n, k) extended indices.
    indices    = face_data['kdtree_map'][idx_ext]              # (n, k) original face indices.

    tri_lon_u  = face_data['tri_lon_u']
    tri_lat    = face_data['tri_lat']
    lon_center = face_data['lon_center']

    pt_to_face = indices[:, 0].copy()
    pt_found   = np.zeros(n, dtype=bool)

    for ki in range(k):
        if pt_found.all():
            break
        fi     = indices[:, ki]
        lc     = lon_center[fi]
        lons_u = ((lons_arr % 360 - lc + 180) % 360) - 180 + lc   # Normalize with % 360.
        A  = np.column_stack([tri_lon_u[fi, 0], tri_lat[fi, 0]])
        B  = np.column_stack([tri_lon_u[fi, 1], tri_lat[fi, 1]])
        C  = np.column_stack([tri_lon_u[fi, 2], tri_lat[fi, 2]])
        P  = np.column_stack([lons_u, lats_arr])
        v0 = B - A;  v1 = C - A;  v2 = P - A
        denom = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        safe  = np.abs(denom) > 1e-15
        d     = np.where(safe, denom, 1.0)
        vs = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / d
        ws = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / d
        inside    = safe & (1.0 - vs - ws >= -1e-10) & (vs >= -1e-10) & (ws >= -1e-10)
        new_found = inside & ~pt_found
        pt_to_face = np.where(new_found, fi, pt_to_face)
        pt_found  |= new_found

    fi    = pt_to_face
    all_V = face_data['verts3d'][fi]
    lu_f  = face_data['tri_lon_u'][fi]
    la_f  = face_data['tri_lat'][fi]
    lc_f  = face_data['lon_center'][fi]
    lons_u = ((lons_arr % 360 - lc_f + 180) % 360) - 180 + lc_f  # % 360

    A  = np.column_stack([lu_f[:, 0], la_f[:, 0]])
    B  = np.column_stack([lu_f[:, 1], la_f[:, 1]])
    C  = np.column_stack([lu_f[:, 2], la_f[:, 2]])
    P  = np.column_stack([lons_u, lats_arr])
    v0 = B - A;  v1 = C - A;  v2 = P - A
    denom = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    denom = np.where(np.abs(denom) > 1e-15, denom, 1.0)
    vs = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / denom
    ws = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / denom
    us = 1.0 - vs - ws
    return us[:, None] * all_V[:, 0] + vs[:, None] * all_V[:, 1] + ws[:, None] * all_V[:, 2]

# ============================================================
# Project polygons onto the 3D mesh surface.
# ============================================================

def create_mesh_from_polygon_overlap(polygons, mesh, poly_offset, add_outlines=True, outline_step=0.2,
                                     _face_index=None):
    face_data = _face_index if _face_index is not None else build_face_index(mesh)

    polys_all = []
    if hasattr(polygons, "geometry"):
        geometries = polygons.geometry
    elif isinstance(polygons, Polygon):
        geometries = [polygons]
    else:
        geometries = polygons

    for geom in geometries:
        if geom.is_empty:
            continue
        polys_all.extend([geom] if isinstance(geom, Polygon) else list(geom.geoms))

    tri_verts_list = []

    for pi, poly in enumerate(polys_all):
        # Handle 360-degree crossings by normalizing polygon longitudes to face coordinates.
        poly_n, clon = _normalize_polygon_lon(poly)

        cands = _bbox_candidates(poly_n, clon, face_data)
        if len(cands) == 0:
            continue
        face_polys_c = _make_face_polys(cands, face_data, clon)

        _SHAPELY2 = int(shapely.__version__.split('.')[0]) >= 2

        if _SHAPELY2:
            covers_mask = shapely.covers(poly_n, face_polys_c)
            inters_mask = shapely.intersects(poly_n, face_polys_c) & ~covers_mask
        else:
            prepared = prep(poly_n)
            covers_mask = np.array([prepared.covers(fp) for fp in face_polys_c])
            inters_mask = np.array([prepared.intersects(fp) for fp in face_polys_c]) & ~covers_mask

        for idx in cands[covers_mask]:
            tri_verts_list.append(face_data['verts3d'][idx])

        for pos in np.where(inters_mask)[0]:
            idx        = cands[pos]
            V          = face_data['verts3d'][idx]
            tri_lon_u  = face_data['tri_lon_u'][idx]
            tri_lat    = face_data['tri_lat'][idx]
            lon_center = float(face_data['lon_center'][idx])
            face_poly  = face_polys_c[pos]  # Face polygon in clon coordinates.
            inter = poly_n.intersection(face_poly)
            if inter.is_empty: continue
            pieces = [inter] if isinstance(inter, Polygon) else list(inter.geoms)
            A = np.array([tri_lon_u[0], tri_lat[0]])
            B = np.array([tri_lon_u[1], tri_lat[1]])
            C = np.array([tri_lon_u[2], tri_lat[2]])
            # Reverse shift from clon coordinates to per-face coordinates.
            fc = float(face_data['centroids'][idx, 0])
            fc_shift = ((fc - clon + 180) % 360) - 180 + clon - fc
            for piece in pieces:
                for t2 in triangulate(piece):
                    coords = np.asarray(t2.exterior.coords)[:-1]
                    if len(coords) != 3: continue
                    # Shift intersection coordinates back from clon to per-face coordinates.
                    c_lon = unwrap_lons(coords[:, 0] - fc_shift, lon_center)
                    uvw   = _barycentric_batch(np.column_stack([c_lon, coords[:, 1]]), A, B, C)
                    tri_verts_list.append(
                        uvw[:, 0:1]*V[0] + uvw[:, 1:2]*V[1] + uvw[:, 2:3]*V[2])

    combined_patch = None
    if tri_verts_list:
        n     = len(tri_verts_list)
        all_v = np.vstack(tri_verts_list)
        idx0  = np.arange(n, dtype=np.int32) * 3
        combined_patch = pv.PolyData(
            all_v,
            np.column_stack([np.full(n, 3, np.int32), idx0, idx0+1, idx0+2]).ravel()
        )
        center = np.asarray(mesh.center)
        vectors = combined_patch.points - center
        norms = np.linalg.norm(vectors, axis=1)
        norms = np.where(norms > 0, norms, 1.0)
        outward = vectors / norms[:, None]
        inflated_points = combined_patch.points + poly_offset * outward
        combined_patch = pv.PolyData(inflated_points, faces=combined_patch.faces)

    outlines = []
    if add_outlines:
        all_lons, all_lats, ring_slices = [], [], []
        for poly in polys_all:
            for ring in [poly.exterior] + list(poly.interiors):
                lons, lats = _densify_ring(list(ring.coords), max_step_deg=outline_step)
                s = len(all_lons)
                all_lons.extend(lons);  all_lats.extend(lats)
                ring_slices.append((s, len(all_lons)))
        if all_lons:
            all_lons = np.asarray(all_lons);  all_lats = np.asarray(all_lats)
            pts3d_all = _outline_points_batch(all_lons, all_lats, face_data)
            for s, e in ring_slices:
                if e - s >= 2:
                    outlines.append(pv.lines_from_points(pts3d_all[s:e], close=True))

    all_objs = ([combined_patch] if combined_patch else []) + outlines
    return combined_patch, outlines, pv.MultiBlock(all_objs) if all_objs else pv.MultiBlock()

# ============================================================
# Project polylines onto the 3D mesh surface.
# ============================================================
def create_lines_from_polyline(lines, mesh, step=0.2, _face_index=None):
    """
    Project polylines onto the 3D mesh surface and return a list of pv.PolyData.
    Reuse the polygon outline generation method, differing only in close=False.
    """
    face_data = _face_index if _face_index is not None else build_face_index(mesh)

    if hasattr(lines, "geometry"):
        geometries = lines.geometry
    else:
        geometries = lines

    all_lons, all_lats, line_slices = [], [], []
    for geom in geometries:
        if geom.is_empty: continue
        lines_geom = [geom] if isinstance(geom, LineString) else list(geom.geoms)
        for line in lines_geom:
            lons, lats = _densify_ring(list(line.coords), max_step_deg=step)
            s = len(all_lons)
            all_lons.extend(lons);  all_lats.extend(lats)
            line_slices.append((s, len(all_lons)))

    if not all_lons:
        return [], pv.MultiBlock()

    all_lons = np.asarray(all_lons)
    all_lats = np.asarray(all_lats)

    pts3d_all = _outline_points_batch(all_lons, all_lats, face_data)

    lines_out = [
        pv.lines_from_points(pts3d_all[s:e], close=False)
        for s, e in line_slices if e - s >= 2
    ]
    return lines_out, pv.MultiBlock(lines_out) if lines_out else pv.MultiBlock()