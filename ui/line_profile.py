"""3D Profile (Line Profile)

Creates elevation/distance profiles along a user-drawn line.
Input: DEM (GeoTIFF) / 3D Model (.obj) / LIDAR points
Output: Profile graph (matplotlib), optional CSV export.
"""

import os
import csv
import numpy as np
from shapely.geometry import LineString, Point
from qgis.PyQt.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QComboBox,
    QPushButton, QGroupBox, QFileDialog, QMessageBox,
    QRadioButton, QButtonGroup, QWidget, QDockWidget, QListWidget,
    QListWidgetItem, QScrollArea, QApplication,
)
from qgis.PyQt.QtCore import Qt
from qgis.core import (
    QgsMapLayerProxyModel,
    QgsPointXY, QgsWkbTypes, QgsProject,
)
from qgis.gui import QgsMapLayerComboBox, QgsMapTool, QgsRubberBand
from qgis.PyQt.QtGui import QColor

from ..core.profile_2d import (
    geod_from_crs_wkt,
    lidar_profile,
    load_obj_mesh_for_profile,
    sample_obj_profile,
    project_point_to_3d_polyline,
    sample_linestring_by_degree_step,
    intersect_rays_along_latlon,
    cumulative_distance_3d,
    cumulative_distance_along_geod_m,
)
from ..utils.matplotlib_font import apply_japanese_font, get_japanese_font_properties

try:
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
    from matplotlib.figure import Figure
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


class _LineDrawingMapTool(QgsMapTool):
    """Map tool for interactive profile line drawing."""

    def __init__(self, canvas, dialog):
        super().__init__(canvas)
        self._dialog = dialog

    def canvasPressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dialog._handle_left_click(self.toMapCoordinates(event.pos()))
        elif event.button() == Qt.RightButton:
            self._dialog._handle_right_click()

    def canvasMoveEvent(self, event):
        self._dialog._handle_mouse_move(self.toMapCoordinates(event.pos()))


class LineProfileDialog(QDockWidget):
    """Dialog for 3D profile / line profile visualization."""

    def __init__(self, iface, parent=None):
        super().__init__(parent or iface.mainWindow())
        self.iface = iface
        self.setWindowTitle("2D Profile")
        self.resize(700, 500)
        self.setMinimumSize(420, 320)
        self.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea | Qt.TopDockWidgetArea | Qt.BottomDockWidgetArea)
        self.setFeatures(
            QDockWidget.DockWidgetClosable
            | QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
        )
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self._profile_points = []  # collected line vertices
        self._hover_point = None
        self._line_finalized = False
        self._line_tool = None
        self._previous_map_tool = None
        self._rubber_band = None
        self._preview_rubber_band = None
        self._obj_mesh = None
        self._obj_face_index = None
        self._obj_cache_path = None
        self._profile_series = []
        self._build_ui()

    def _build_ui(self):
        container = QWidget(self)
        self.setWidget(container)
        layout = QVBoxLayout(container)

        # Data source selection
        grp_source = QGroupBox("Input Data")
        sl = QVBoxLayout(grp_source)

        self.rb_dem = QRadioButton("DEM Layer (Raster)")
        self.rb_obj = QRadioButton("3D Model")
        self.rb_lidar = QRadioButton("LIDAR Points (Vector)")
        self.rb_dem.setChecked(True)
        bg = QButtonGroup(self)
        bg.addButton(self.rb_dem)
        bg.addButton(self.rb_obj)
        bg.addButton(self.rb_lidar)

        # DEM layer selector
        self.cmb_dem = QgsMapLayerComboBox()
        self.cmb_dem.setFilters(QgsMapLayerProxyModel.RasterLayer)

        # OBJ file selector
        h_obj = QHBoxLayout()
        self.txt_obj = QLineEdit()
        self.btn_obj = QPushButton("Browse...")
        self.btn_obj.clicked.connect(self._browse_obj)
        h_obj.addWidget(self.txt_obj)
        h_obj.addWidget(self.btn_obj)

        # LIDAR layer selector
        self.cmb_lidar = QgsMapLayerComboBox()
        self.cmb_lidar.setFilters(QgsMapLayerProxyModel.PointLayer)
        self.cmb_lidar_attr = QComboBox()
        self.cmb_lidar_attr.addItem("(Auto: Z)")
        self.cmb_lidar.layerChanged.connect(self._update_lidar_attribute_combo)
        self.txt_lidar_distance = QLineEdit()
        self.cmb_lidar_distance_unit = QComboBox()
        self.cmb_lidar_distance_unit.addItem("m", "m")
        self.cmb_lidar_distance_unit.addItem("km", "km")
        self.cmb_lidar_distance_unit.setCurrentIndex(0)

        sl.addWidget(self.rb_dem)
        sl.addWidget(self.cmb_dem)
        sl.addWidget(self.rb_obj)
        sl.addLayout(h_obj)
        sl.addWidget(self.rb_lidar)
        sl.addWidget(self.cmb_lidar)
        sl.addWidget(self.cmb_lidar_attr)
        lidar_distance_row = QHBoxLayout()
        lidar_distance_row.addWidget(QLabel("Buffer Distance"))
        lidar_distance_row.addWidget(self.txt_lidar_distance)
        lidar_distance_row.addWidget(self.cmb_lidar_distance_unit)
        lidar_distance_row.addStretch()
        sl.addLayout(lidar_distance_row)

        self.rb_dem.toggled.connect(lambda c: self.cmb_dem.setEnabled(c))
        self.rb_lidar.toggled.connect(lambda c: self.cmb_lidar.setEnabled(c))
        self.rb_lidar.toggled.connect(lambda c: self.cmb_lidar_attr.setEnabled(c))
        self.rb_lidar.toggled.connect(lambda c: self.txt_lidar_distance.setEnabled(c))
        self.rb_lidar.toggled.connect(lambda c: self.cmb_lidar_distance_unit.setEnabled(c))
        self.cmb_lidar.setEnabled(False)
        self.cmb_lidar_attr.setEnabled(False)
        self.txt_lidar_distance.setEnabled(False)
        self.cmb_lidar_distance_unit.setEnabled(False)

        layout.addWidget(grp_source)

        # Action buttons
        h_btns = QHBoxLayout()
        self.btn_generate = QPushButton("Draw Profile Line")
        self.btn_generate.clicked.connect(self._begin_profile_drawing)
        self.btn_add_profile = QPushButton("Add Profile")
        self.btn_add_profile.clicked.connect(self._generate_profile)
        self.btn_add_profile.setEnabled(False)
        self.btn_csv = QPushButton("Export CSV")
        self.btn_csv.clicked.connect(self._export_csv)
        self.btn_csv.setEnabled(False)
        h_btns.addWidget(self.btn_generate)
        h_btns.addWidget(self.btn_add_profile)
        h_btns.addWidget(self.btn_csv)
        layout.addLayout(h_btns)

        self.lst_profiles = QListWidget()
        self.lst_profiles.setMaximumHeight(80)
        self.lst_profiles.itemChanged.connect(self._on_profile_visibility_changed)
        layout.addWidget(QLabel("Profile Layers"))
        layout.addWidget(self.lst_profiles)

        # Matplotlib canvas for profile
        if HAS_MPL:
            self.figure = Figure(figsize=(6, 6))
            self.canvas = FigureCanvas(self.figure)
            self.canvas.setMinimumHeight(360)
            self.toolbar = NavigationToolbar(self.canvas, self)
            self.scroll_area = QScrollArea()
            self.scroll_area.setWidgetResizable(True)
            self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            self.scroll_area.setWidget(self.canvas)
            self.ax = self.figure.add_subplot(111)
            self.ax.set_xlabel("Distance (m)")
            self.ax.set_ylabel("Height (distance from center)")
            self.ax.set_title("Profile")
            apply_japanese_font(self.ax, get_japanese_font_properties())
            self.figure.tight_layout()
            layout.addWidget(self.toolbar)
            layout.addWidget(self.scroll_area, 1)
        else:
            layout.addWidget(QLabel("matplotlib is required for profile display."))

    def closeEvent(self, event):
        self._cleanup_map_tool(clear_line=True)
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Drawing tools
    # ------------------------------------------------------------------

    def _start_drawing(self):
        self._profile_points = []
        self._hover_point = None
        self._line_finalized = False
        canvas = self.iface.mapCanvas()

        if self._rubber_band is None:
            self._rubber_band = QgsRubberBand(canvas, QgsWkbTypes.LineGeometry)
            self._rubber_band.setColor(QColor(255, 0, 0))
            self._rubber_band.setWidth(2)
        else:
            self._rubber_band.reset(QgsWkbTypes.LineGeometry)
        if self._preview_rubber_band is None:
            self._preview_rubber_band = QgsRubberBand(canvas, QgsWkbTypes.LineGeometry)
            self._preview_rubber_band.setColor(QColor(255, 0, 0))
            self._preview_rubber_band.setWidth(1)
        else:
            self._preview_rubber_band.reset(QgsWkbTypes.LineGeometry)

        if self._line_tool is None:
            self._line_tool = _LineDrawingMapTool(canvas, self)
        if self._previous_map_tool is None:
            self._previous_map_tool = canvas.mapTool()
        canvas.setMapTool(self._line_tool)

    def _handle_left_click(self, point):
        if self._line_finalized:
            self._profile_points = []
            self._hover_point = None
            self._line_finalized = False
            if self._rubber_band:
                self._rubber_band.reset(QgsWkbTypes.LineGeometry)
        self._profile_points.append(QgsPointXY(point))
        if self._rubber_band:
            self._rubber_band.addPoint(point, True)
        self._refresh_preview_rubber_band()

    def _handle_right_click(self):
        if len(self._profile_points) < 2:
            QMessageBox.warning(self, "Warning", "Please draw at least 2 points.")
            return
        self._line_finalized = True
        self._hover_point = None
        self._refresh_preview_rubber_band()
        self._generate_profile()

    def _handle_mouse_move(self, point):
        if self._line_finalized or not self._profile_points:
            return
        self._hover_point = QgsPointXY(point)
        self._refresh_preview_rubber_band()

    def _refresh_preview_rubber_band(self):
        if self._preview_rubber_band is None:
            return
        self._preview_rubber_band.reset(QgsWkbTypes.LineGeometry)
        if (not self._line_finalized) and self._hover_point and self._profile_points:
            self._preview_rubber_band.addPoint(self._profile_points[-1], False)
            self._preview_rubber_band.addPoint(self._hover_point, True)
        self._preview_rubber_band.show()

    def _cleanup_map_tool(self, clear_line=False):
        canvas = self.iface.mapCanvas()
        if self._line_tool:
            if self._previous_map_tool and self._previous_map_tool != self._line_tool:
                canvas.setMapTool(self._previous_map_tool)
            else:
                canvas.unsetMapTool(self._line_tool)
            self._line_tool = None
        self._previous_map_tool = None
        if self._rubber_band:
            self._rubber_band.reset(QgsWkbTypes.LineGeometry)
            self.iface.mapCanvas().scene().removeItem(self._rubber_band)
            self._rubber_band = None
        if self._preview_rubber_band:
            self._preview_rubber_band.reset(QgsWkbTypes.LineGeometry)
            self.iface.mapCanvas().scene().removeItem(self._preview_rubber_band)
            self._preview_rubber_band = None
        if clear_line:
            self._profile_points = []
            self._hover_point = None
            self._line_finalized = False

    def _browse_obj(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select OBJ File", "", "OBJ Files (*.obj);;All Files (*)"
        )
        if path:
            self.txt_obj.setText(path)

    def _ensure_obj_cache(self, obj_path):
        """Load and KD-tree-index the OBJ once, reuse on subsequent draws."""
        if self._obj_cache_path == obj_path and self._obj_mesh is not None:
            return self._obj_mesh
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            mesh = load_obj_mesh_for_profile(obj_path)
        except Exception as exc:
            QMessageBox.warning(self, "3D Model", f"Failed to load 3D model: {exc}")
            self._obj_mesh = None
            self._obj_cache_path = None
            return None
        finally:
            QApplication.restoreOverrideCursor()
        self._obj_mesh = mesh
        self._obj_cache_path = obj_path
        return mesh

    def _update_lidar_attribute_combo(self, layer):
        self.cmb_lidar_attr.blockSignals(True)
        self.cmb_lidar_attr.clear()
        self.cmb_lidar_attr.addItem("(Auto: Z)")
        if layer:
            for field in layer.fields():
                if hasattr(field, "isNumeric") and field.isNumeric():
                    self.cmb_lidar_attr.addItem(field.name())
        self.cmb_lidar_attr.blockSignals(False)

    # ------------------------------------------------------------------
    # Profile generation
    # ------------------------------------------------------------------

    def _begin_profile_drawing(self):
        self.btn_csv.setEnabled(False)
        self.btn_add_profile.setEnabled(False)
        self._profile_series = []
        if hasattr(self, "lst_profiles"):
            self.lst_profiles.clear()
        self._redraw_profiles()
        self._start_drawing()

    def _generate_profile(self):
        distance_type = "Ellipsoid distance"
        if len(self._profile_points) < 2:
            QMessageBox.warning(self, "Warning", "No profile line drawn.")
            return
        if not self._line_finalized:
            QMessageBox.warning(self, "Warning", "Right-click to finish line drawing.")
            return

        if self.rb_dem.isChecked():
            layer = self.cmb_dem.currentLayer()
            if not layer:
                QMessageBox.warning(self, "Warning", "Select a DEM layer.")
                return
            obj_path = self.txt_obj.text().strip()
            mesh = None
            distance_type = "Ellipsoid distance"
            if obj_path:
                if not os.path.isfile(obj_path):
                    QMessageBox.warning(self, "Warning", "Select a valid OBJ file.")
                    return
                mesh = self._ensure_obj_cache(obj_path)
                if mesh is None:
                    return
                distance_type = "3D Model distance"
            sample_points = self._profile_points
            distance_crs = self.iface.mapCanvas().mapSettings().destinationCrs()
            distances, heights, export_points = _sample_dem(
                layer,
                sample_points,
                distance_crs=distance_crs,
                mesh=mesh,
            )

        elif self.rb_obj.isChecked():
            obj_path = self.txt_obj.text().strip()
            if not obj_path or not os.path.isfile(obj_path):
                QMessageBox.warning(self, "Warning", "Select a valid OBJ file.")
                return
            mesh = self._ensure_obj_cache(obj_path)
            if mesh is None:
                return
            distances, heights, sampled_lonlat = _sample_obj(
                obj_path, self._profile_points, mesh=mesh,
            )
            export_points = [QgsPointXY(float(lon), float(lat)) for lon, lat in sampled_lonlat]

        elif self.rb_lidar.isChecked():
            layer = self.cmb_lidar.currentLayer()
            if not layer:
                QMessageBox.warning(self, "Warning", "Select a LIDAR layer.")
                return
            selected_attr = self.cmb_lidar_attr.currentText().strip()
            if selected_attr == "(Auto: Z)":
                selected_attr = None
            search_radius = self._lidar_search_radius_map_units()
            if search_radius is None:
                return

            obj_path = self.txt_obj.text().strip()
            mesh = None
            distance_type = "Ellipsoid distance"

            if obj_path:
                if not os.path.isfile(obj_path):
                    QMessageBox.warning(self, "Warning", "Select a valid OBJ file.")
                    return
                mesh = self._ensure_obj_cache(obj_path)
                if mesh is None:
                    return
                distance_type = "3D Model distance"

            distances, heights, export_points = _sample_lidar(
                layer,
                self._profile_points,
                search_radius=search_radius,
                attr_name=selected_attr,
                distance_crs=self.iface.mapCanvas().mapSettings().destinationCrs(),
                mesh=mesh,
            )
            if not distances:
                QMessageBox.warning(self, "Warning", "No LIDAR points found within the specified distance from the line.")
                return
        else:
            return

        label = self._current_profile_label(distance_type)
        self._add_profile_series(label, distances, heights, export_points)

        self.btn_add_profile.setEnabled(True)
        self.btn_csv.setEnabled(True)

    def _current_profile_label(self, distance_type="Ellipsoid distance"):
        if self.rb_dem.isChecked():
            layer = self.cmb_dem.currentLayer()
            return f"DEM({distance_type}): {layer.name() if layer else 'Layer'}"
        if self.rb_obj.isChecked():
            obj_path = self.txt_obj.text().strip() or getattr(self, "_obj_path", "")
            return f"3D Model: {os.path.basename(obj_path) if obj_path else 'OBJ'}"
        if self.rb_lidar.isChecked():
            layer = self.cmb_lidar.currentLayer()
            attr = self.cmb_lidar_attr.currentText().strip()
            attr_label = attr if attr and attr != "(Auto: Z)" else "Z"
            return f"LIDAR({distance_type}): {layer.name() if layer else 'Layer'} ({attr_label})"
        return "Profile"

    def _add_profile_series(self, label, distances, heights, export_points):
        series_index = len(self._profile_series)
        series = {
            "label": label,
            "distances": distances,
            "heights": heights,
            "points": export_points,
            "visible": True,
        }
        self._profile_series.append(series)

        item = QListWidgetItem(label)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked)
        item.setData(Qt.UserRole, series_index)
        self.lst_profiles.addItem(item)
        self._redraw_profiles()

    def _on_profile_visibility_changed(self, item):
        series_index = item.data(Qt.UserRole)
        if series_index is None or series_index >= len(self._profile_series):
            return
        self._profile_series[series_index]["visible"] = item.checkState() == Qt.Checked
        self._redraw_profiles()

    def _redraw_profiles(self):
        if not HAS_MPL:
            return

        self.ax.clear()
        for legend in list(self.figure.legends):
            legend.remove()
        visible_series = [series for series in self._profile_series if series.get("visible", True)]
        base_canvas_height = 360
        legend_height = 0
        if visible_series:
            legend_height = 28 + len(visible_series) * 20
        canvas_height = base_canvas_height + legend_height
        self.canvas.setMinimumHeight(canvas_height)
        plotted_lines = []
        plotted_labels = []
        for series in visible_series:
            line, = self.ax.plot(
                series["distances"],
                series["heights"],
                linewidth=1,
                label=series["label"],
            )
            plotted_lines.append(line)
            plotted_labels.append(series["label"])
        self.ax.set_xlabel("Distance (m)")
        self.ax.set_ylabel("Height (distance from center)")
        self.ax.set_title("Profile")
        self.ax.grid(True, linestyle="--", alpha=0.5)
        apply_japanese_font(self.ax, get_japanese_font_properties())
        if visible_series:
            bottom_margin = min(0.7, max(0.14, (legend_height / canvas_height) + 0.01))
            self.figure.tight_layout(rect=(0, bottom_margin, 1, 1))
            self.figure.legend(
                plotted_lines,
                plotted_labels,
                loc="lower right",
                bbox_to_anchor=(0.98, 0.02),
                borderaxespad=0,
            )
        else:
            self.figure.tight_layout()
        self.canvas.draw()

    def _lidar_search_radius_map_units(self):
        try:
            distance_value = float(self.txt_lidar_distance.text().strip())
        except ValueError:
            QMessageBox.warning(self, "Warning", "Buffer Distance must be numeric.")
            return None

        if distance_value <= 0:
            QMessageBox.warning(self, "Warning", "Buffer Distance must be greater than 0.")
            return None

        distance_unit = self.cmb_lidar_distance_unit.currentData()
        return distance_value * (1000.0 if distance_unit == "km" else 1.0)

    def _export_csv(self):
        visible_series = [
            series for series in self._profile_series if series.get("visible", True)
        ]
        if not visible_series:
            QMessageBox.warning(self, "Warning", "No visible profile data to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", "", "CSV Files (*.csv);;All Files (*)"
        )
        if not path:
            return

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Lat", "Lon", "Z", "Series"])
            for series in visible_series:
                label = series["label"]
                heights = series["heights"]
                points = series["points"]
                for h, pt in zip(heights, points):
                    if pt is None:
                        writer.writerow(["", "", f"{h:.6f}", label])
                    else:
                        writer.writerow([f"{pt.y():.6f}", f"{pt.x():.6f}", f"{h:.6f}", label])

        QMessageBox.information(self, "Export", f"CSV saved to:\n{path}")


# ======================================================================
# Sampling helpers
# ======================================================================

def _sample_dem(layer, sample_points, distance_crs=None, mesh=None):
    """Sample DEM raster at each point. Returns (distances, heights) in metres.

    If an OBJ mesh is supplied, the cumulative distance follows the 3D model
    surface with the same sampling logic as the reference notebook.
    Otherwise it is measured with the body's geodesic via the canvas CRS
    ellipsoid.
    """
    dp = layer.dataProvider()
    nodata = dp.sourceNoDataValue(1) if dp.sourceHasNoDataValue(1) else None
    distances = []
    heights = []
    line = LineString([(point.x(), point.y()) for point in sample_points])
    sampled_lonlat_line = sample_linestring_by_degree_step(line, step_deg=0.01)

    if mesh is not None:
        profile_points_line = intersect_rays_along_latlon(mesh, sampled_lonlat_line, margin=1.5)
        cum_dist_line = cumulative_distance_3d(profile_points_line)

        for dist_3d, lonlat in zip(cum_dist_line, sampled_lonlat_line):
            pt = QgsPointXY(float(lonlat[0]), float(lonlat[1]))
            val, ok = dp.sample(pt, 1)
            if (not ok) or (nodata is not None and np.isclose(val, nodata)):
                val = np.nan
            distances.append(dist_3d * 1000.0 if not np.isnan(dist_3d) else np.nan)
            heights.append(val)

        export_points = [QgsPointXY(float(lon), float(lat)) for lon, lat in sampled_lonlat_line]
        return distances, heights, export_points

    crs = distance_crs if (distance_crs is not None and distance_crs.isValid()) else layer.crs()
    if not crs.isValid():
        crs = QgsProject.instance().crs()
    geod, _radius = geod_from_crs_wkt(crs.toWkt())

    heights = []
    for lonlat in sampled_lonlat_line:
        pt = QgsPointXY(float(lonlat[0]), float(lonlat[1]))
        val, ok = dp.sample(pt, 1)
        if (not ok) or (nodata is not None and np.isclose(val, nodata)):
            val = np.nan

        heights.append(val)

    distances = cumulative_distance_along_geod_m(sampled_lonlat_line, geod)

    export_points = [QgsPointXY(float(lon), float(lat)) for lon, lat in sampled_lonlat_line]
    return distances, heights, export_points


def _sample_obj(obj_path, sample_points, mesh=None):
    line = LineString([(point.x(), point.y()) for point in sample_points])
    return sample_obj_profile(
        obj_path, line, step_deg=0.01, margin=1.5, mesh=mesh,
    )


def _sample_lidar(layer, profile_points, search_radius=0.05, attr_name=None, distance_crs=None, mesh=None):
    if len(profile_points) < 2:
        return [], [], []

    line = LineString([(point.x(), point.y()) for point in profile_points])
    point_records = []
    for feat in layer.getFeatures():
        geom = feat.geometry()
        if geom.isNull():
            continue
        point_xy = geom.asPoint()

        height = np.nan
        if attr_name:
            val = feat[attr_name]
            try:
                height = float(val) if val is not None else np.nan
            except (TypeError, ValueError):
                height = np.nan
        else:
            point_obj = geom.constGet()
            if hasattr(point_obj, "z"):
                try:
                    height = float(point_obj.z())
                except (TypeError, ValueError):
                    height = np.nan

        if np.isnan(height):
            continue

        point_records.append({"point": Point(point_xy.x(), point_xy.y()), "height": height})

    # The profile line uses the 2D view (canvas) CRS, so measure distances with
    # that body's ellipsoid. This prevents a LIDAR layer that carries an Earth
    # CRS (WGS84, radius 6378137 m) from inflating the along-line distance by
    # several orders of magnitude for small bodies such as Ryugu (radius ~450 m).
    crs = distance_crs if (distance_crs is not None and distance_crs.isValid()) else layer.crs()
    if not crs.isValid():
        crs = QgsProject.instance().crs()
    distances, heights, _records = lidar_profile(
        point_records,
        line,
        buffer_distance_m=search_radius,
        crs_wkt=crs.toWkt(),
        unit="m",
    )
    if mesh is not None and _records:
        sampled_lonlat_line = sample_linestring_by_degree_step(line, step_deg=0.01)
        profile_points_line = intersect_rays_along_latlon(mesh, sampled_lonlat_line, margin=1.5)
        cum_dist_line = cumulative_distance_3d(profile_points_line)

        valid_cum_dist = cum_dist_line[~np.isnan(cum_dist_line)]
        if len(valid_cum_dist) > 0:
            print(f"LIDAR 3D model line length: {valid_cum_dist[-1] * 1000.0:.6f} m")
            print(f"LIDAR 3D model sampled point count: {len(sampled_lonlat_line)}")

        # Also project the selected points onto the mesh by radial ray casting.
        pts_lonlat = np.array([[r['point_x'], r['point_y']] for r in _records])
        points_3d = intersect_rays_along_latlon(mesh, pts_lonlat, margin=1.5)

        for rec, p3d in zip(_records, points_3d):
            if np.isnan(p3d).any():
                rec["dist_along"] = np.nan
                continue

            dist_along_3d, _perp_3d, _foot_3d = project_point_to_3d_polyline(
                p3d, profile_points_line, cum_dist_line
            )
            rec['dist_to_line_3d_m'] = _perp_3d * 1000
            rec["dist_along"] = dist_along_3d * 1000.0

    _records = [record for record in _records if not np.isnan(record["dist_along"])]
    _records.sort(key=lambda record: record["dist_along"])

    if _records:
        print(f"LIDAR plotted max distance: {_records[-1]['dist_along']:.6f} m")
        print(f"LIDAR plotted point count: {len(_records)}")

    distances = [record["dist_along"] for record in _records]
    heights = [record["height"] for record in _records]

    points = [QgsPointXY(record["point_x"], record["point_y"]) for record in _records]
    return distances, heights, points
