# -*- coding: utf-8 -*-
from qgis.PyQt.QtWidgets import QApplication
from qgis.PyQt import QtWidgets
from qgis.gui import QgsMapToolEmitPoint, QgsRubberBand
from qgis.core import QgsWkbTypes, QgsDistanceArea, QgsProject, QgsMessageLog, Qgis
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor
from shapely.geometry import Polygon, LineString
import numpy as np
import pyvista as pv 
from .mesh_projector import (
    area_3d_tin_from_lonlat_polygon, 
    surface_points_from_lonlat, 
    straight_length_from_lonlat_line,
    surface_length_from_lonlat_line, 
    build_face_index,
)

FILL_COLOR = QColor(255, 0, 0)
FILL_COLOR.setAlphaF(0.7)

class MeasurementMapTool(QgsMapToolEmitPoint):
    # Signal returning data to the dialog: (lon, lat, x, y, z, seg_ellip, seg_3d).
    point_added = pyqtSignal(float, float, float, float, float, float, float)
    measurement_started = pyqtSignal()

    def __init__(self, canvas, mode, is_length, cmb_unit, model_unit, model_path=None):
        self.canvas = canvas
        QgsMapToolEmitPoint.__init__(self, self.canvas)
        self.mode = mode
        self.is_length = is_length
        self.model_path = model_path

        self.cmb_unit = cmb_unit # Measurement result unit.
        self.model_unit = model_unit

        # === Determine the rubber band type ===
        if self.is_length:
            self.rubber_band_geom_type = QgsWkbTypes.LineGeometry
        else:
            self.rubber_band_geom_type = QgsWkbTypes.PolygonGeometry

        self.point_rubber_band_geom_type = QgsWkbTypes.PointGeometry
        
        self.rubber_band = QgsRubberBand(self.canvas, self.rubber_band_geom_type)
        self.rubber_band.setColor(FILL_COLOR)
        self.rubber_band.setWidth(2)

        self.point_rubber_band = QgsRubberBand(self.canvas, self.point_rubber_band_geom_type)
        self.point_rubber_band.setColor(FILL_COLOR)
        self.point_rubber_band.setIconSize(10)

        self.is_drawing = False # Drawing state flag.
        self.temp_point = None
        
        self.points = []
        self.mesh = None
        self.face_index = None
        if self.model_path:
            try:
                self.mesh = pv.read(self.model_path)
                if self.model_unit.currentText() in ('kilometers', 'square kilometers'):
                    self.mesh.points *= 1000  
                self.face_index = build_face_index(self.mesh)
            except Exception as e:
                self.mesh = None
                self.face_index = None
                QtWidgets.QMessageBox.warning(None, '3D Model', f'Failed to load 3D model: {e}')
        self.da = QgsDistanceArea()
        self.da.setEllipsoid(QgsProject.instance().ellipsoid())
    
    def recalculate(self, model_path):
        if model_path:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
            try:
                self.mesh = pv.read(model_path)
                if self.model_unit.currentText() in ('kilometers', 'square kilometers'):
                    self.mesh.points *= 1000  
                self.face_index = build_face_index(self.mesh)
            except Exception as e:
                self.mesh = None
                self.face_index = None
                QtWidgets.QMessageBox.warning(None, '3D Model', f'Failed to load 3D model: {e}')
            finally:
                QApplication.restoreOverrideCursor()
        if self.points:
            self.recalculation_points = list(self.points)
            self.reset()
            for recalculation_point in self.recalculation_points:
                self._add_point(recalculation_point)

    def reset(self):
        if hasattr(self, "rubber_band") and self.rubber_band:
            self.rubber_band.reset(self.rubber_band_geom_type)
            self.rubber_band = None
            
            self.rubber_band = QgsRubberBand(self.canvas, self.rubber_band_geom_type)
            self.rubber_band.setColor(FILL_COLOR)
            self.rubber_band.setWidth(2)

        if hasattr(self, "rubber_band") and self.point_rubber_band:
            self.point_rubber_band.reset(self.point_rubber_band_geom_type)
            self.point_rubber_band = None
            
            self.point_rubber_band = QgsRubberBand(self.canvas, self.point_rubber_band_geom_type)
            self.point_rubber_band.setColor(FILL_COLOR)
            self.point_rubber_band.setWidth(10)
        self.temp_point = None
        self.points = []

    def canvasReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            point = self.toMapCoordinates(event.pos())

            # Apply snapping.
            snapping_utils = self.canvas.snappingUtils()
            match = snapping_utils.snapToMap(point)
            
            if match.isValid():
                point = match.point()
            
            if not self.is_drawing:
                self.measurement_started.emit()
                self.is_drawing = True

            self._add_point(point)

        elif event.button() == Qt.RightButton:
            self._finish_measurement()
            self.is_drawing = False

    def canvasMoveEvent(self, event):
        if not self.is_drawing or self.rubber_band is None:
            return

        # Remove the temporary point.
        if self.temp_point:
            self.rubber_band.removeLastPoint()
        if len(self.points) == 0:
            # Do not track cursor movement until a point is confirmed.
            return
        
        self.temp_point = self.toMapCoordinates(event.pos())

        # Apply snapping.
        snapping_utils = self.canvas.snappingUtils()
        match = snapping_utils.snapToMap(self.temp_point)
        
        if match.isValid():
            self.temp_point = match.point()

        self.rubber_band.addPoint(self.temp_point, True)
        self.rubber_band.show()

    def _add_point(self, point):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.points.append(point)
            self.rubber_band.addPoint(point, True)
            self.point_rubber_band.addPoint(point, True)
            self.point_rubber_band.show()
            self.rubber_band.show()
            
            has_mesh = self.mesh is not None
            lon, lat = point.x(), point.y()
            x, y, z = 0.0, 0.0, 0.0
            seg_ellip = 0.0
            seg_mesh = 0.0

            if has_mesh:
                # Display the clicked point independently of the measurement geometry.
                pts3d = surface_points_from_lonlat(
                    self.mesh, np.array([lon]), np.array([lat]), _face_index=self.face_index,
                )
                if len(pts3d) > 0:
                    x, y, z = pts3d[0]
                else:
                    QgsMessageLog.logMessage(
                        "Could not obtain the clicked point's coordinates on the 3D model.",
                        "JAXA QGIS Plugin", Qgis.Warning,
                    )

            if self.is_length:
                # Measure length on the ellipsoid.
                if len(self.points) == 1: 
                    p_start = self.points[0]
                    p_end = self.points[0]
                elif len(self.points) > 1: 
                    p_start = self.points[-2]
                    p_end = self.points[-1]
                line = [p_start, p_end]

                seg_ellip = self.da.measureLine(p_start, p_end)

                if has_mesh and self.mode == 'length_surface':
                    # === Measure distance along the 3D model surface ===
                    seg_mesh, _ = surface_length_from_lonlat_line(
                        self.mesh,
                        LineString(line),
                        points_per_degree=10,
                        _face_index=self.face_index,
                    )

                elif has_mesh and self.mode == 'length_straight':
                    # === Measure distance between two points using 3D coordinates ===
                    seg_mesh, _ = straight_length_from_lonlat_line(
                        self.mesh, 
                        LineString(line),
                        _face_index=self.face_index,
                    )
          
            # === Measure area ===
            else:
                polygon_points = list(self.points)
                if len(self.points) > 2 and has_mesh:
                    polygon = [(p.x(), p.y()) for p in polygon_points]
                    seg_mesh, _ = area_3d_tin_from_lonlat_polygon(
                        self.mesh, Polygon(polygon), max_step_deg=0.1, build_mesh=False, _face_index=self.face_index,
                    )
                seg_ellip = self.da.measurePolygon(polygon_points)

            self.point_added.emit(lon, lat, x, y, z, seg_ellip, seg_mesh)
        finally:
            QApplication.restoreOverrideCursor()

    def _finish_measurement(self):
        # Remove the temporary point.
        if self.rubber_band and self.temp_point:
            self.rubber_band.removeLastPoint()
            self.temp_point = None

        if self.mode == 'area' and len(self.points) > 2:
            # Close the polygon.
            self.rubber_band.show()
            self.rubber_band.closePoints(True)
