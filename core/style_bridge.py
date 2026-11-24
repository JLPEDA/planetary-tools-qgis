from typing import Tuple
from qgis.core import QgsVectorLayer, QgsWkbTypes


def _qcolor_to_rgba_tuple(qcolor) -> Tuple[float, float, float, float]:
    return (qcolor.redF(), qcolor.greenF(), qcolor.blueF(), qcolor.alphaF())


def layer_style(layer: QgsVectorLayer):
    sym = layer.renderer().symbol()
    symLayers = layer.renderer().symbol().symbolLayers()[0]
    if layer.geometryType() == QgsWkbTypes.PointGeometry:
        size = sym.size() if hasattr(sym, 'size') else 2.0
        color = _qcolor_to_rgba_tuple(sym.color())
        opacity = sym.opacity() if hasattr(sym, 'opacity') else 1.0
        return {
                'type': 'point', 
                'size': float(size), 
                'color': color,
                'opacity':opacity
                }
    if layer.geometryType() == QgsWkbTypes.LineGeometry:
        color = _qcolor_to_rgba_tuple(sym.color())
        width = sym.width() if hasattr(sym, 'width') else 1.0
        opacity = sym.opacity() if hasattr(sym, 'opacity') else 1.0
        return {
                'type': 'line', 
                'color': color,
                'width': float(width), 
                'opacity':opacity
                }
    if layer.geometryType() == QgsWkbTypes.PolygonGeometry:
        color = _qcolor_to_rgba_tuple(sym.color())
        outline_color = _qcolor_to_rgba_tuple(symLayers.strokeColor())
        outline_width = symLayers.strokeWidth () if hasattr(symLayers, 'strokeWidth') else 1.0
        opacity = sym.opacity() if hasattr(sym, 'opacity') else 1.0
        return {
                'type': 'polygon', 
                'color': color,
                'outline_color': outline_color, 
                'outline_width':float(outline_width),
                'opacity':opacity
                }
    return {'type': 'unknown'}

