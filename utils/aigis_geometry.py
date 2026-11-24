import math

from shapely.geometry import GeometryCollection, LineString, Polygon
from shapely.ops import split


line = LineString([(0, -90), (0, 90)])


def read_obj_file(file_path):
    vertices = []
    faces = []

    with open(file_path, "r") as file:
        for line_text in file:
            if line_text.startswith("v "):
                vertex = list(map(float, line_text.split()[1:]))
                vertices.append(vertex)

            elif line_text.startswith("f "):
                face = [int(idx.split("/")[0]) - 1 for idx in line_text.split()[1:]]
                faces.append(face)

    return vertices, faces


def adjusted_coordinates(coords):
    longitudes = [lon for lon, lat in coords]
    difference = max(longitudes) - min(longitudes)
    adjust_lon = difference >= 300
    adjusted_coords = [(lon - 360 if lon > 300 and adjust_lon else lon, lat) for lon, lat in coords]
    return adjusted_coords


def create_polygon(coords):
    longitudes = [lon for lon, lat in coords]
    difference = max(longitudes) - min(longitudes)
    adjust_lon = difference >= 300
    adjusted_coords = [(lon - 360 if lon > 300 and adjust_lon else lon, lat) for lon, lat in coords]
    return Polygon(adjusted_coords)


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


def xyz_to_lon_lat(vertices):
    root_xy = [math.sqrt(vertex[0]**2 + vertex[1]**2) for vertex in vertices]
    root_xyz = [math.sqrt(vertex[0]**2 + vertex[1]**2 + vertex[2]**2) for vertex in vertices]

    cos = [vertex[0] / r_xy if vertex[1] > 0 else vertex[0] / r_xy * (-1) for vertex, r_xy in zip(vertices, root_xy)]
    sin = [vertex[2] / r_xyz for vertex, r_xyz in zip(vertices, root_xyz)]

    lon = [
        (math.acos(c) * 180 / math.pi) if vertex[1] > 0 else (180 + math.acos(c) * 180 / math.pi)
        for vertex, c in zip(vertices, cos)
    ]
    lat = [(math.asin(s) * 180 / math.pi) for s in sin]
    return lon, lat
