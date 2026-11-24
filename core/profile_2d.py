"""2D profile calculations based on the view_profile notebooks."""

import re

import numpy as np
from qgis.core import Qgis, QgsMessageLog
from shapely.geometry import Point
from shapely.ops import nearest_points
import trimesh

LOG_TAG = "JAXA QGIS Plugin"


def latlon_to_unitvec(lat_deg, lon_deg):
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    return np.array([x, y, z], dtype=float)


def sample_linestring_by_degree_step(line_geom, step_deg):
    coords = np.array(line_geom.coords)
    sampled = [coords[0]]

    for i in range(len(coords) - 1):
        p0 = coords[i]
        p1 = coords[i + 1]
        dlon = p1[0] - p0[0]
        dlat = p1[1] - p0[1]
        n = int(np.ceil(max(abs(dlon), abs(dlat)) / step_deg))
        n = max(n, 1)

        for t in np.linspace(0, 1, n + 1)[1:]:
            sampled.append(p0 + t * (p1 - p0))

    return np.array(sampled)


def intersect_rays_along_latlon(mesh, sampled_lonlat, margin=1.2):
    bounds = mesh.bounds
    mesh_radius = np.max(np.linalg.norm(bounds, axis=1))
    r_out = mesh_radius * margin

    unitvecs = np.array([latlon_to_unitvec(lat, lon) for lon, lat in sampled_lonlat])
    ray_origins = unitvecs * r_out
    ray_directions = -unitvecs

    locations, index_ray, _index_tri = mesh.ray.intersects_location(
        ray_origins=ray_origins,
        ray_directions=ray_directions,
    )

    profile_points = np.full((len(sampled_lonlat), 3), np.nan)
    for ray_idx in range(len(sampled_lonlat)):
        hit_idx = np.where(index_ray == ray_idx)[0]
        if len(hit_idx) == 0:
            continue
        dists = np.linalg.norm(locations[hit_idx] - ray_origins[ray_idx], axis=1)
        closest = hit_idx[np.argmin(dists)]
        profile_points[ray_idx] = locations[closest]

    return profile_points


def cumulative_distance_3d(points):
    dist = np.full(len(points), np.nan)
    valid = ~np.isnan(points).any(axis=1)
    valid_idx = np.where(valid)[0]

    if len(valid_idx) == 0:
        return dist

    dist[valid_idx[0]] = 0.0
    cum = 0.0
    for i_prev, i_cur in zip(valid_idx[:-1], valid_idx[1:]):
        seg = np.linalg.norm(points[i_cur] - points[i_prev])
        cum += seg
        dist[i_cur] = cum

    return dist


def project_point_to_3d_polyline(point3d, polyline, cum_dist):
    best_dist = np.inf
    best_along = np.nan
    best_foot = None

    valid = ~np.isnan(polyline).any(axis=1) & ~np.isnan(cum_dist)
    valid_idx = np.where(valid)[0]

    for i0, i1 in zip(valid_idx[:-1], valid_idx[1:]):
        p0, p1 = polyline[i0], polyline[i1]
        seg = p1 - p0
        seg_len2 = seg @ seg
        if seg_len2 == 0:
            continue
        t = np.clip((point3d - p0) @ seg / seg_len2, 0.0, 1.0)
        foot = p0 + t * seg
        d = np.linalg.norm(point3d - foot)
        if d < best_dist:
            best_dist = d
            best_along = cum_dist[i0] + t * (cum_dist[i1] - cum_dist[i0])
            best_foot = foot

    return best_along, best_dist, best_foot


def radial_profile(points):
    radius = np.full(len(points), np.nan)
    valid = ~np.isnan(points).any(axis=1)
    radius[valid] = np.linalg.norm(points[valid], axis=1)
    return radius


def load_obj_mesh_for_profile(obj_path):
    """Load an OBJ mesh and configure Embree ray casting when available."""
    mesh = trimesh.load(obj_path, process=True)
    if (
        not isinstance(mesh, trimesh.Trimesh)
        or mesh.is_empty
        or len(mesh.faces) == 0
        or mesh.bounds is None
        or not np.isfinite(mesh.bounds).all()
    ):
        message = "The selected OBJ file does not contain a valid surface mesh."
        QgsMessageLog.logMessage(message, LOG_TAG, Qgis.Warning)
        raise ValueError(message)
    try:
        from trimesh.ray.ray_pyembree import RayMeshIntersector as _FastRayMeshIntersector
        mesh.ray = _FastRayMeshIntersector(mesh)
        QgsMessageLog.logMessage(
            "embreex detected. Using Embree ray casting.",
            LOG_TAG,
            Qgis.Info,
        )
    except ImportError:
        QgsMessageLog.logMessage(
            "embreex is not available. Ray casting may be slow for large OBJ files.",
            LOG_TAG,
            Qgis.Warning,
        )

    return mesh


def sample_obj_profile(obj_path, line_geom, step_deg=0.01, margin=1.5,
                       mesh=None, output_scale=1000.0):
    """Compute a 2D profile by projecting a lon/lat line onto an OBJ mesh.

    Pass `mesh` from `load_obj_mesh_for_profile` to skip the per-call mesh load.
    """

    if mesh is None:
        mesh = load_obj_mesh_for_profile(obj_path)

    sampled_lonlat = sample_linestring_by_degree_step(line_geom, step_deg=step_deg)
    profile_points = intersect_rays_along_latlon(mesh, sampled_lonlat, margin)

    x_profile = cumulative_distance_3d(profile_points) * output_scale
    y_profile = radial_profile(profile_points) * output_scale
    return x_profile.tolist(), y_profile.tolist(), sampled_lonlat


def get_ellipsoid_from_crs_wkt(wkt):
    a_match = re.search(r'(SPHEROID|ELLIPSOID)\["[^"]+",(\d+(?:\.\d+)?)', wkt)
    rf_match = re.search(r'(SPHEROID|ELLIPSOID)\["[^"]+",\d+(?:\.\d+)?,(\d+(?:\.\d+)?)', wkt)
    if not a_match or not rf_match:
        raise ValueError("Could not read ellipsoid parameters from CRS WKT.")
    return float(a_match.group(2)), float(rf_match.group(2))


def geod_from_crs_wkt(wkt):
    from pyproj import Geod

    a, rf = get_ellipsoid_from_crs_wkt(wkt)
    if rf == 0:
        return Geod(a=a, b=a), a
    return Geod(a=a, rf=rf), a


def m_to_deg_safe(meters, line, radius):
    lats = [coord[1] for coord in line.coords]
    max_lat = max(abs(lat) for lat in lats)
    meters_per_deg = np.pi / 180 * radius * np.cos(np.deg2rad(max_lat))
    return meters / meters_per_deg


def point_to_line_distance_m(point, line, geod):
    foot = nearest_points(point, line)[1]
    _az1, _az2, dist = geod.inv(point.x, point.y, foot.x, foot.y)
    return dist


def build_line_segment_table(line, geod):
    """
    Return a table of precomputed cumulative distances from the start of the line
    for each segment, in both degrees (Shapely Euclidean distance, matching
    line.project units) and meters (Geod geodesic distance, used as the actual
    cumulative distance).

    This table allows actual segment distances to be accumulated even for
    polylines with three or more vertices.
    """
    coords = list(line.coords)
    table = []
    cum_deg = 0.0
    cum_m = 0.0
    for i in range(len(coords) - 1):
        p0, p1 = coords[i], coords[i + 1]
        seg_deg = Point(p0).distance(Point(p1))
        _, _, seg_m = geod.inv(p0[0], p0[1], p1[0], p1[1])
        table.append({
            'p0': p0,
            'cum_deg_start': cum_deg,
            'cum_deg_end': cum_deg + seg_deg,
            'cum_m_start': cum_m,
        })
        cum_deg += seg_deg
        cum_m += seg_m
    return table



def lidar_profile(point_records, line, buffer_distance_m, crs_wkt, unit="m"):
    """Project LIDAR points onto the profile line and return along-line distance.

    For unit="m", the along-line distance is the cumulative geodesic length
    of each polyline segment up to the projected foot — so bends in the line
    are followed rather than collapsed to a single start→foot great-circle.
    """
    geod, radius = geod_from_crs_wkt(crs_wkt)
    buffer_deg = m_to_deg_safe(buffer_distance_m * 1.1, line, radius)
    line_buffer = line.buffer(buffer_deg, cap_style=2)

    seg_table = build_line_segment_table(line, geod)

    records = []
    for record in point_records:
        point = record["point"]
        if not point.within(line_buffer):
            continue

        dist_m = point_to_line_distance_m(point, line, geod)
        if dist_m > buffer_distance_m:
            continue

        dist_along, foot = project_point_to_line(point, line, seg_table, geod, unit)

        records.append(
            {
                "dist_along": dist_along,
                "dist_to_line_m": dist_m,
                "height": record["height"],
                "foot": foot,
                "point_x": point.x,
                "point_y": point.y,
            }
        )

    records.sort(key=lambda item: item["dist_along"])
    distances = [item["dist_along"] for item in records]
    heights = [item["height"] for item in records]
    return distances, heights, records


def project_point_to_line(point, line, seg_table, geod, unit="m"):
    """
    Project point onto line and return the cumulative distance from its start
    and the projected point. Return (None, None) if it lies on the line extension.
    """
    frac = line.project(point, normalized=True)
    if frac < 0.0 or frac > 1.0:
        return None, None

    foot = line.interpolate(frac, normalized=True)

    if unit == 'm':
        dist_along = cumulative_distance_along_line_m(foot, seg_table, line, geod)
    else:
        dist_along = line.project(foot, normalized=False)

    return dist_along, foot


def cumulative_distance_along_line_m(foot, seg_table, line, geod):
    """
    Locate the segment containing foot and calculate its cumulative distance (m)
    as the sum of all preceding segment lengths and the distance from that
    segment's start to foot. Unlike the previous direct shortcut from the line
    start to foot, this accounts for bends in the polyline.
    """
    foot_deg = line.project(foot, normalized=False)

    eps = 1e-9
    seg = seg_table[-1]
    for s in seg_table:
        if s['cum_deg_start'] - eps <= foot_deg <= s['cum_deg_end'] + eps:
            seg = s
            break

    _, _, d_partial = geod.inv(seg['p0'][0], seg['p0'][1], foot.x, foot.y)
    return seg['cum_m_start'] + d_partial


def cumulative_distance_along_geod_m(sampled_lonlat, geod):
    """
    Return cumulative Geod geodesic distances (m) between adjacent points in an
    Nx2 lon/lat array sampled along the line at degree intervals (used in method 2).
    """
    lonlat = np.asarray(sampled_lonlat)
    _, _, seg_m = geod.inv(lonlat[:-1, 0], lonlat[:-1, 1], lonlat[1:, 0], lonlat[1:, 1])
    return np.concatenate([[0.0], np.cumsum(seg_m)])