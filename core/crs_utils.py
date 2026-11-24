import numpy as np


def unwrap_ring_lons(lons):
    """Unwrap ring longitudes to minimize jumps across the 360-degree boundary."""
    l = np.asarray(lons, dtype=float).copy()
    for i in range(1, len(l)):
        d = l[i] - l[i-1]
        if d > 180:  l[i:] -= 360
        if d < -180: l[i:] += 360
    return l

def unwrap_lons(lons, center=None):
    """Unwrap longitudes around a triangle."""
    l = np.asarray(lons, dtype=float).copy()
    if center is None:
        center = np.median(l)
    # Add or subtract 360 degrees to align longitudes with the nearest center.
    l = ((l - center + 180) % 360) - 180 + center
    return l

def sph2cart(lon_deg: float, lat_deg: float, r: float = 1.0) -> np.ndarray:
    """Convert spherical coordinates in degrees to Cartesian XYZ; r is the radius."""
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    x = r * np.cos(lat) * np.cos(lon)
    y = r * np.cos(lat) * np.sin(lon)
    z = r * np.sin(lat)
    return np.column_stack([x, y, z])

def xyz_to_lonlat(xyz):
    """Convert XYZ coordinates to longitude and latitude."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    r = np.linalg.norm(xyz, axis=1)
    lat = np.degrees(np.arcsin(z / r))
    lon = np.degrees(np.arctan2(y, x))
    lon = (lon + 360) % 360
    return lon, lat