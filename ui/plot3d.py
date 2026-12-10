from qgis.PyQt import QtWidgets, QtCore
from qgis.core import QgsRectangle, QgsProject, QgsMapLayer, QgsRasterLayer, QgsWkbTypes, QgsMapSettings, QgsMapRendererCustomPainterJob, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsPointXY, QgsGeometry
from qgis.PyQt.QtWidgets import QFileDialog, QSplitter, QApplication
from qgis.PyQt.QtGui import QDoubleValidator, QImage, QPainter, QColor, QPolygonF
from qgis.PyQt.QtCore import QSize, Qt, pyqtSignal, QPointF
from qgis.gui import QgsMapTool, QgsRubberBand
from shapely import wkb
import numpy as np
import sys
import logging
import pyvista as pv
from pyvistaqt import QtInteractor
from shapely.geometry import Polygon, LineString
from ..core.crs_utils import xyz_to_lonlat
from ..core.mesh_projector import create_mesh_from_polygon_overlap
from ..core.style_bridge import layer_style
from ..core.mesh_projector import create_point_cloud_on_mesh, build_face_index, create_lines_from_polyline

# Clear existing handlers to address conflicting settings from other plugins.
for h in logging.root.handlers[:]:
    logging.root.removeHandler(h)

handler = logging.StreamHandler(sys.stdout)  # Alternatively, use open(path, 'a', encoding='utf-8').
formatter = logging.Formatter('%(levelname)s:%(name)s:%(message)s')
handler.setFormatter(formatter)
logging.basicConfig(level=logging.WARNING, handlers=[handler])


class _RedPolygonMapTool(QgsMapTool):
    pointsUpdated = pyqtSignal(list)
    polygonCompleted = pyqtSignal(object)

    def __init__(self, canvas):
        super().__init__(canvas)
        self.canvas = canvas
        self._points = []
        self._hover_point = None
        self._rubber_band = QgsRubberBand(canvas, QgsWkbTypes.PolygonGeometry)
        self._apply_style()

    def _apply_style(self):
        line_color = QColor(255, 0, 0, 230)
        fill_color = QColor(255, 0, 0, 60)
        self._rubber_band.setColor(line_color)
        if hasattr(self._rubber_band, "setStrokeColor"):
            self._rubber_band.setStrokeColor(line_color)
        if hasattr(self._rubber_band, "setFillColor"):
            self._rubber_band.setFillColor(fill_color)
        self._rubber_band.setWidth(2)

    def canvasPressEvent(self, event):
        if event.button() == Qt.LeftButton:
            pt = self.toMapCoordinates(event.pos())
            self._points.append(QgsPointXY(pt))
            self._hover_point = None
            self._update_rubber_band()
            self.pointsUpdated.emit(list(self._points))
        elif event.button() == Qt.RightButton:
            if len(self._points) < 3:
                return
            geom = QgsGeometry.fromPolygonXY([self._points])
            self.polygonCompleted.emit(geom)

    def canvasMoveEvent(self, event):
        if self._rubber_band is None:
            return
        if not self._points:
            return
        self._hover_point = QgsPointXY(self.toMapCoordinates(event.pos()))
        self._update_rubber_band()

    def _update_rubber_band(self):
        if self._rubber_band is None:
            return
        self._rubber_band.reset(QgsWkbTypes.PolygonGeometry)
        if not self._points:
            return
        for pt in self._points:
            self._rubber_band.addPoint(pt, False)
        if self._hover_point:
            self._rubber_band.addPoint(self._hover_point, False)
        self._rubber_band.closePoints()
        self._rubber_band.show()

    def cleanup(self):
        if self._rubber_band:
            self._rubber_band.reset(QgsWkbTypes.PolygonGeometry)
            self.canvas.scene().removeItem(self._rubber_band)
            self._rubber_band = None


class Plot3dDialog(QtWidgets.QDialog):
    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self._display_geometry = None
        self._extent_tool = None
        self._display_rubber_band = None
        self._base_mesh_added = False
        # Set the window title specified in the UI design.
        self.setWindowTitle('3D Viewer')
        self.resize(900, 600)
        self._build_ui()  # Build the widgets.

    def _build_ui(self):
        left = QtWidgets.QVBoxLayout()

        # List vector and raster layers from the 2D viewer; allow multiple selections.
        left.addWidget(QtWidgets.QLabel('Layers for 3D Visualization'))
        self.layer_list = QtWidgets.QListWidget(self)
        self.layer_list.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        self.layer_list.itemSelectionChanged.connect(self._update_add_button_state)
        left.addWidget(self.layer_list)

        hl = QtWidgets.QHBoxLayout()
        left.addWidget(QtWidgets.QLabel('3D Model File (.obj recommended)'))
        self.file_path = QtWidgets.QLineEdit(self)
        self.file_path.setReadOnly(True)
        self.btn_browse = QtWidgets.QPushButton('...')
        self.btn_browse.clicked.connect(self._browse_file)
        self.btn_browse.setFixedWidth(25)
        hl.addWidget(self.file_path, 1)
        hl.addWidget(self.btn_browse)
        left.addLayout(hl)

        hl4 = QtWidgets.QHBoxLayout()
        self.opacity = QtWidgets.QLineEdit(self)
        double_validator = QDoubleValidator()
        self.opacity.setValidator(double_validator)
        hl4.addWidget(QtWidgets.QLabel('Opacity (Between 0 and 1)'))
        hl4.addWidget(self.opacity, 1)
        left.addLayout(hl4)

        hl2 = QtWidgets.QHBoxLayout()
        # Model units for the 3D model, used for rendering scale.
        self.unit = QtWidgets.QComboBox(self)
        self.unit.addItems(['meters', 'kilometers'])
        self.unit.setCurrentIndex(1)
        hl2.addWidget(QtWidgets.QLabel('Model Unit'))
        hl2.addWidget(self.unit, 1)
        left.addLayout(hl2)

        # Units for Toggle Ruler.
        hl3 = QtWidgets.QHBoxLayout()
        self.ruler_unit = QtWidgets.QComboBox(self)
        self.ruler_unit.addItems(['meters', 'kilometers'])
        self.ruler_unit.setCurrentIndex(1)
        hl3.addWidget(QtWidgets.QLabel('Display Unit'))
        hl3.addWidget(self.ruler_unit, 1)
        left.addLayout(hl3)

        # Point scale.
        hl4 = QtWidgets.QHBoxLayout()
        self.point_scale = QtWidgets.QLineEdit(self)
        self.double_validator = QDoubleValidator()
        self.point_scale.setValidator(self.double_validator)
        hl4.addWidget(QtWidgets.QLabel('Point Scale'))
        hl4.addWidget(self.point_scale, 1)
        left.addLayout(hl4)

        # Grid display.
        self.checkBox = QtWidgets.QCheckBox("Show Ruler")
        left.addWidget(self.checkBox)

        hl_range = QtWidgets.QHBoxLayout()
        self.btn_draw_display_range = QtWidgets.QPushButton("Draw Mask Area")
        self.btn_draw_display_range.clicked.connect(self._start_extent_selection)
        hl_range.addWidget(self.btn_draw_display_range, 1)
        self.btn_clear_display_range = QtWidgets.QPushButton("Clear")
        self.btn_clear_display_range.clicked.connect(self._clear_display_range)
        hl_range.addWidget(self.btn_clear_display_range)
        left.addLayout(hl_range)

        self.txt_display_range = QtWidgets.QPlainTextEdit(self)
        self.txt_display_range.setReadOnly(True)
        self.txt_display_range.setPlaceholderText("No Area Selected")
        self.txt_display_range.setFixedHeight(90)
        left.addWidget(self.txt_display_range)

        hl_update = QtWidgets.QHBoxLayout()
        self.btn_update = QtWidgets.QPushButton('Update')
        self.btn_update.clicked.connect(self._update)
        hl_update.addWidget(self.btn_update)
        self.btn_add = QtWidgets.QPushButton('Add Masked Layer')
        self.btn_add.clicked.connect(self._add)
        self.btn_add.setEnabled(False)
        hl_update.addWidget(self.btn_add)
        left.addLayout(hl_update)

        left_widget = QtWidgets.QWidget()
        left_widget.setLayout(left)

        right_layout = QtWidgets.QVBoxLayout()
        # Embed the PyVista view.
        self.plotter = None
        try:
            self.plotter = QtInteractor(self, line_smoothing=True,  point_smoothing=True, polygon_smoothing = True)
            right_layout.addWidget(self.plotter.interactor, 2)
        except Exception:
            # Show an information label if embedding is unavailable; render in an external window.
            self.viewer_info = QtWidgets.QLabel('Draws in an external window because pyvistaqt is not available.')
            right_layout.addWidget(self.viewer_info, 2)
        
        right_widget = QtWidgets.QWidget()
        right_widget.setLayout(right_layout)

        # Use QSplitter to allow resizing the left and right panes.
        splitter_filebrowser = QSplitter(Qt.Horizontal)
        splitter_filebrowser.addWidget(left_widget)
        splitter_filebrowser.addWidget(right_widget)
        splitter_filebrowser.setStretchFactor(1, 1)
 
        hbox = QtWidgets.QHBoxLayout(self)
        hbox.addWidget(splitter_filebrowser)
        
        self._refresh_layers()

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Select 3D Model')
        if path:
            self.file_path.setText(path)

    def _refresh_layers(self):
        """Refresh the layer list from the QGIS project."""
        selected_ids = [self.layer_list.item(i).data(QtCore.Qt.UserRole) for i in range(self.layer_list.count()) if self.layer_list.item(i).isSelected()]
        self.layer_list.clear()
        for lyr in QgsProject().instance().layerTreeRoot().layerOrder():
            if lyr.type() in (QgsMapLayer.VectorLayer, QgsMapLayer.RasterLayer):
                item = QtWidgets.QListWidgetItem(lyr.name())
                item.setData(QtCore.Qt.UserRole, lyr.id())
                self.layer_list.addItem(item)
                # Preserve the selection of previously selected layers.
                if lyr.id() in selected_ids: 
                    item.setSelected(True)
        self._update_add_button_state()

    def _selected_layer_ids(self):
        return [self.layer_list.item(i).data(QtCore.Qt.UserRole) for i in range(self.layer_list.count()) if self.layer_list.item(i).isSelected()]

    def _has_display_range(self):
        return self._display_geometry is not None and not self._display_geometry.isNull()

    def _update_add_button_state(self):
        if not hasattr(self, 'btn_add'):
            return
        self.btn_add.setEnabled(bool(self._selected_layer_ids()) and self._has_display_range())

    def _load_mesh(self):
        """Load a 3D file and return a PyVista mesh."""
        path = self.file_path.text().strip()
        if not path:
            QtWidgets.QMessageBox.warning(self, 'Error', 'Please specify the file.')
            return None
        try:
            mesh = pv.read(path)
            if mesh.volume <= 0.0 :
                QtWidgets.QMessageBox.warning(self, 'Error', 'The file does not contain a mesh.')
                return None
            else:
                return mesh
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Error', f'Failed to read file.: {e}')
            return None
        
    def _check_opacity(self):
        """Validate the opacity input."""
        opacity = self.opacity.text()
        if not opacity:
            return 1.0

        try:
            value = float(opacity)
        except ValueError:
            QtWidgets.QMessageBox.warning(self, 'Error', 'Opacity is invalid. Please enter a value between 0.0 and 1.0.')
            return None

        if 0.0 <= value <= 1.0:
            return value
        else:
            QtWidgets.QMessageBox.warning(self, 'Error', 'Opacity is invalid. Please enter a value between 0.0 and 1.0.')
            return None
        
    def _check_point_scale(self):
        """Validate the point scale input."""
        point = self.point_scale.text()
        if not point:
            return 1.0

        try:
            value = float(point)
        except ValueError:
            QtWidgets.QMessageBox.warning(self, 'Error', 'Point is invalid.')
            return None

        if 0.0 <= value:
            return value
        else:
            QtWidgets.QMessageBox.warning(self, 'Error', 'Point is invalid.')
            return None
        
    def _render_raster(self, extent, width, height, dstCrs, layer):
        img = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        ms = QgsMapSettings()
        ms.setBackgroundColor(QColor(0, 0, 0, 0))
        ms.setOutputSize(QSize(width, height))
        ms.setDestinationCrs(dstCrs)
        ms.setExtent(extent)
        ms.setLayers([layer])
        painter = QPainter(img)
        job = QgsMapRendererCustomPainterJob(ms, painter)
        job.start(); job.waitForFinished(); painter.end()
        return img

    def _start_extent_selection(self):
        canvas = self.iface.mapCanvas()
        self._cleanup_extent_tool()
        self._extent_tool = _RedPolygonMapTool(canvas)
        self._extent_tool.pointsUpdated.connect(self._on_polygon_points_updated)
        self._extent_tool.polygonCompleted.connect(self._on_polygon_completed)
        self.txt_display_range.setPlainText("")
        self.txt_display_range.appendPlainText("Left click: add point")
        self.txt_display_range.appendPlainText("Right click: finish polygon")
        canvas.setMapTool(self._extent_tool)

    def _on_polygon_points_updated(self, points):
        self._update_polygon_points_text(points)

    def _on_polygon_completed(self, geom):
        self._display_geometry = geom
        points = geom.asPolygon()[0] if not geom.isNull() else []
        if len(points) > 1 and points[0] == points[-1]:
            points = points[:-1]
        self._show_persistent_display_polygon(points)
        self._update_polygon_points_text(points)
        self._cleanup_extent_tool()
        self._update_add_button_state()

    def _cleanup_extent_tool(self):
        if self._extent_tool:
            self.iface.mapCanvas().unsetMapTool(self._extent_tool)
            if hasattr(self._extent_tool, "cleanup"):
                self._extent_tool.cleanup()
            self._extent_tool = None

    def _clear_display_range(self):
        self._cleanup_extent_tool()
        self._display_geometry = None
        self._clear_persistent_display_extent()
        self.txt_display_range.setPlainText("")
        self.txt_display_range.setPlaceholderText("No Area Selected")
        self._update_add_button_state()

    def _show_persistent_display_polygon(self, points):
        canvas = self.iface.mapCanvas()
        if self._display_rubber_band is None:
            self._display_rubber_band = QgsRubberBand(canvas, QgsWkbTypes.PolygonGeometry)
            line_color = QColor(255, 0, 0, 230)
            fill_color = QColor(255, 0, 0, 60)
            self._display_rubber_band.setColor(line_color)
            if hasattr(self._display_rubber_band, "setStrokeColor"):
                self._display_rubber_band.setStrokeColor(line_color)
            if hasattr(self._display_rubber_band, "setFillColor"):
                self._display_rubber_band.setFillColor(fill_color)
            self._display_rubber_band.setWidth(2)
        self._display_rubber_band.reset(QgsWkbTypes.PolygonGeometry)
        for pt in points:
            self._display_rubber_band.addPoint(pt, False)
        self._display_rubber_band.closePoints()
        self._display_rubber_band.show()

    def _update_polygon_points_text(self, points):
        self.txt_display_range.setPlainText("")
        for pt in points:
            self.txt_display_range.appendPlainText(f"({pt.x():.6f}, {pt.y():.6f})")

    def _clear_persistent_display_extent(self):
        if self._display_rubber_band:
            self._display_rubber_band.reset(QgsWkbTypes.PolygonGeometry)
            self.iface.mapCanvas().scene().removeItem(self._display_rubber_band)
            self._display_rubber_band = None

    def _update_ruler(self, mesh, axes_ranges, labels):
        if not self.plotter:
            return
        if hasattr(self.plotter, "remove_bounds_axes"):
            try:
                self.plotter.remove_bounds_axes()
            except Exception:  # nosec B110
                pass
        if self.checkBox.isChecked():
            self.plotter.show_grid(mesh=mesh, axes_ranges=axes_ranges, **labels, font_size=13)

    def _run(self, clear_plot=True, require_display_range=False):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            """Project the selected layers onto the 3D model and render them."""
            ids = self._selected_layer_ids()
            if require_display_range and not self._has_display_range():
                QtWidgets.QMessageBox.warning(self, 'Error', 'Please draw display range before adding.')
                return
            if require_display_range and not ids:
                QtWidgets.QMessageBox.warning(self, 'Error', 'Please select at least one layer to add.')
                return
            mesh = self._load_mesh()
            if mesh is None:
                return
            
            # Get the mesh bounds.
            xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds

            # Set the 3D model scale and the polygon fill offset.
            if self.unit.currentText()  == 'kilometers':
                mesh.points *= 1000.0
                poly_offset = 0.2
            else:
                poly_offset = 0.001
            
            # Set the label to the selected ruler unit.
            if self.ruler_unit.currentText()  == 'kilometers':
                labels =dict(ztitle='Z(km)', xtitle='X(km)', ytitle='Y(km)')
            else:
                labels =dict(ztitle='Z(m)', xtitle='X(m)', ytitle='Y(m)')

            # Build the face index.
            face_index = build_face_index(mesh)
            
            # Set the 3D model opacity.
            input_opacity = self._check_opacity()
            if input_opacity is None:
                return
            opacity = input_opacity

            # Display the 3D model.
            if self.plotter:
                if clear_plot:
                    self.plotter.clear()
                    self._base_mesh_added = False
                if clear_plot or not self._base_mesh_added:
                    self.plotter.add_mesh(mesh, color='lightgray', opacity=opacity)
                    self._base_mesh_added = True
            
            # Convert self._display_geometry to a Shapely polygon.
            display_polygon =None
            if self._display_geometry:
                display_polygon = wkb.loads(bytes(self._display_geometry.asWkb()))

            # Render in layer panel order (QGIS display order).
            for lid in reversed(ids):
                lyr = QgsProject.instance().mapLayer(lid)
                if isinstance(lyr, QgsRasterLayer):
                    """Display the raster layer."""
                    try:
                        # Convert the raster to PNG and apply it as a texture.
                        prj = QgsProject.instance()
                        dstCrs = QgsCoordinateReferenceSystem('EPSG:4326')
                        try:
                            xform = QgsCoordinateTransform(lyr.crs(), dstCrs, prj)
                            ext = xform.transformBoundingBox(lyr.extent())
                        except Exception:
                            ext = lyr.extent()
                        
                        # Check for crossings of the 0/360-degree boundary.
                        wrap_minus = False
                        wrap_plus = False
                        
                        wrap_minus = ext.xMinimum() < 0.0
                        wrap_plus = ext.xMaximum() > 360.0
                        
                        # Fix the rendering extent to the entire globe to prevent flickering.
                        xL= 0; yB= 90; xR= 360; yT= -90
                        ext = QgsRectangle(xL, yB , xR, yT)

                        lon_min, lon_max = float(ext.xMinimum()), float(ext.xMaximum())
                        lat_min, lat_max = float(ext.yMinimum()), float(ext.yMaximum())
                        width = lyr.width()
                        aspect = (lat_max - lat_min) / (lon_max - lon_min) if (lon_max - lon_min) != 0 else 0.5
                        height = max(1, int(width * aspect))

                        img_base = self._render_raster(ext, width, height, dstCrs, lyr)

                        if wrap_minus:
                            ext_minus = QgsRectangle(xL - 360, yB, xR - 360, yT)
                            img_minus = self._render_raster(ext_minus, width, height, dstCrs, lyr)
                            
                            painter_merge = QPainter(img_base)
                            painter_merge.setCompositionMode(QPainter.CompositionMode_SourceOver)
                            painter_merge.drawImage(0, 0, img_minus)   # Wrap -360..0 degrees to the right.
                            painter_merge.end()

                        if wrap_plus:
                            ext_plus = QgsRectangle(xL + 360, yB, xR + 360, yT)
                            img_plus = self._render_raster(ext_plus, width, height, dstCrs, lyr)
                            
                            painter_merge = QPainter(img_base)
                            painter_merge.setCompositionMode(QPainter.CompositionMode_SourceOver)
                            painter_merge.drawImage(0, 0, img_plus)   # Wrap 360..720 degrees to the left.
                            painter_merge.end()


                        if display_polygon:
                            valid_mask = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
                            valid_mask.fill(QColor(0, 0, 0, 0))

                            painter = QPainter(valid_mask)
                            painter.setBrush(QColor(255, 255, 255, 255))
                            painter.setPen(Qt.NoPen)

                            polygon_points = []
                            # Convert the extent polygon's lon/lat coordinates to mask image pixels.
                            coords = list(display_polygon.exterior.coords)
                            has_minus = any(x < 0.0 for x, _ in coords)
                            has_plus = any(x > 360.0 for x, _ in coords)

                            mask_shifts = [0,0]

                            if has_minus:
                                mask_shifts.append(360.0)
                            if has_plus:
                                mask_shifts.append(-360.0)

                            for shift in mask_shifts:
                                polygon_points = []
                                for x, y in coords:
                                    lon_value = x + shift

                                    px = (lon_value - lon_min) / (lon_max - lon_min) * width
                                    py = (lat_max - y) / (lat_max - lat_min) * height
                                    polygon_points.append(QPointF(px, py))
                                # Draw the polygon on the mask image.
                                painter.drawPolygon(QPolygonF(polygon_points))
                            painter.end()

                            # Make img_base transparent wherever the mask is transparent.
                            painter = QPainter(img_base)
                            painter.setCompositionMode(QPainter.CompositionMode_DestinationIn)
                            painter.drawImage(0, 0, valid_mask)
                            painter.end() 

                        img_rgba = img_base.convertToFormat(QImage.Format_RGBA8888)
                        ptr = img_rgba.bits()
                        ptr.setsize(img_rgba.height() * img_rgba.bytesPerLine())
                        rgba = np.frombuffer(ptr, np.uint8).reshape(
                            img_rgba.height(),
                            img_rgba.bytesPerLine() // 4,
                            4,
                        )[:, :img_rgba.width(), :].copy()

                        # Create a PyVista texture from the image array.
                        pts = mesh.points
                        lon, lat = xyz_to_lonlat(pts)

                        lon = np.where(lon < 0.0, lon + 360.0, lon)
                        
                        valid_mask = (
                            (lon >= lon_min) & (lon <= lon_max) &
                            (lat >= lat_min) & (lat <= lat_max)
                        )
                        lon_wrapped = np.where(lon >= 360.0, 0.0, lon)

                        u = np.clip((lon_wrapped - lon_min) / (lon_max - lon_min), 0.0, 1.0 - 1e-6)
                        v = np.clip((lat - lat_min) / (lat_max - lat_min), 0.0, 1.0)

                        uv = np.column_stack((u, v)).astype(np.float32)
                        
                        # Mark out-of-range values as invalid with -1.
                        uv[~valid_mask] = -1.0

                        faces        = mesh.faces.reshape(-1, 4)  # (N, 4): [3, v0, v1, v2]
                        face_pt_ids  = faces[:, 1:]               # (N, 3)
                        uv_face      = uv[face_pt_ids]            # (N, 3, 2): fetch two UV values for each of three vertices.
                        all_valid    = np.all((uv_face >= 0.0) & (uv_face <= 1.0), axis=(1, 2))
                        valid_cells  = np.where(all_valid)[0]
                        
                        # Extract only valid cells.
                        if len(valid_cells) == 0:
                            QtWidgets.QMessageBox.warning(self, 'Raster', 'There are no valid cells.')
                            continue

                        masked_mesh = mesh.extract_cells(valid_cells)

                        if masked_mesh.faces is None:
                            # Extract and triangulate the surface.
                            masked_mesh = masked_mesh.extract_surface().triangulate()

                        
                        # Apply corrections to avoid texture seams.
                        masked_uv = uv[masked_mesh.point_data["vtkOriginalPointIds"]]

                        faces = masked_mesh.faces.reshape((-1, 4))
                        face_ids = faces[:, 1:]
                        uv_faces = masked_uv[face_ids]
                        seam_mask = np.ptp(uv_faces[:, :, 0], axis=1) > 0.5
                        dup = 0

                        if np.any(seam_mask):
                            pts = masked_mesh.points
                            new_pts = pts.tolist()
                            new_uv = masked_uv.tolist()
                            new_faces = faces.tolist()

                            for face_idx in np.where(seam_mask)[0]:
                                ids = face_ids[face_idx]
                                uvf = uv_faces[face_idx]
                                new_ids = []

                                for pid, uvv in zip(ids, uvf):
                                    if uvv[0] < 0.5:
                                        new_pts.append(pts[pid])
                                        new_uv.append([uvv[0] + 1.0, uvv[1]])
                                        new_ids.append(len(new_pts) - 1)
                                        dup += 1
                                    else:
                                        new_ids.append(int(pid))

                                new_faces[face_idx] = [3] + new_ids

                            masked_mesh = pv.PolyData(
                                np.array(new_pts),
                                np.array(new_faces, dtype=np.int64).reshape(-1),
                            )
                            masked_uv = np.array(new_uv, dtype=np.float32)

                        masked_mesh.active_texture_coordinates = masked_uv

                        # --- 5. Visualization ---
                        texture = pv.Texture(rgba)
                        if self.plotter:
                            texture.repeat = True
                            actor = self.plotter.add_mesh(masked_mesh, show_edges=False, interpolate_before_map=False, smooth_shading=True, specular=0.0, texture=texture, opacity=1.0)
                            texture.interpolate = False
                            actor.GetTexture().InterpolateOff() 
                    except Exception as e:
                        QtWidgets.QMessageBox.warning(self, 'Raster', f'Raster projection failure: {e}')
                    continue

                # Apply QGIS vector layer styles to the 3D view.
                st = layer_style(lyr)
                
                # Set the scale applied to the point cloud.
                input_point = self._check_point_scale()
                if input_point is None:
                    return
                point_scale = input_point

                # Get the style from the 2D view.
                color = st.get('color', (1.0, 0.0, 0.0, 1.0))
                size = max(5, st.get('size', 10.0))
                width = max(5, st.get('width', 5.0))
                outline_color = st.get('outline_color', (1.0, 0.0, 0.0, 1.0))
                outline_width = st.get('outline_width', 5.0)
                opacity = st.get('opacity', 1.0)
                
                if lyr.geometryType() == QgsWkbTypes.PointGeometry:
                    wkts = []
                    for f in lyr.getFeatures():
                        wktStr=f.geometry().asWkt() 
                        wkts.append(wktStr)
                    if not wkts:
                        continue
                    cloud = create_point_cloud_on_mesh(
                            wkts, mesh,
                            display_polygon,
                            z_source="geometry",      
                            prefer='auto',
                            z_mode='absolute',       # Interpret Z as an absolute radius.
                            z_scale=point_scale,
                            _face_index=face_index
                        )
                    if cloud.n_points == 0:
                        logging.warning(
                            "Skipping point layer %s: no points remain after filtering.",
                            lyr.name(),
                        )
                        continue
                    if self.plotter:
                        self.plotter.add_mesh(cloud,  render_points_as_spheres=True, color=color, point_size=size, opacity=opacity)

                elif lyr.geometryType() == QgsWkbTypes.LineGeometry:
                    for f in lyr.getFeatures():
                        geom = f.geometry()
                        
                        if self._display_geometry: # Extract only the specified display extent.
                            geom = geom.intersection(self._display_geometry)
                        
                        ls = None
                        if geom.isMultipart() :                        
                            ls = geom.asMultiPolyline()
                        else :
                            ls = geom.asPolyline()
                        if ls:
                            # Process MultiLineString geometries.
                            if geom.isMultipart():
                                lines = ls
                            else:
                                lines = [ls]
                            for line in lines:
                                lines_3d, _ = create_lines_from_polyline(
                                    [LineString(line)], mesh, step=0.2, _face_index=face_index
                                )
                                for line in lines_3d:
                                    if self.plotter:
                                        self.plotter.add_mesh(line, color=color[:3], line_width=width, opacity=opacity, render_lines_as_tubes=False)

                elif lyr.geometryType() == QgsWkbTypes.PolygonGeometry:
                    shapely_polys = []
                    for f in lyr.getFeatures():
                        geom = f.geometry()

                        if self._display_geometry: # Extract only the specified display extent.
                            geom = geom.intersection(self._display_geometry)
                        if geom.isNull() or geom.isEmpty():
                            continue
                        
                        if geom.isMultipart():
                            polys = geom.asMultiPolygon()
                        else:
                            polys = [geom.asPolygon()]

                        for poly in polys:
                            shell = poly[0]
                            holes = poly[1:] if len(poly) > 1 else []
                            shapely_polys.append(Polygon(shell, holes))

                    if not shapely_polys:
                        continue
                    combined_patch, outlines, _ = create_mesh_from_polygon_overlap(
                        shapely_polys, mesh, poly_offset, _face_index=face_index
                        )

                    if self.plotter:
                        if combined_patch is not None:
                            self.plotter.add_mesh(combined_patch, color=color[:3], opacity=opacity)
                        for line in outlines:    
                            self.plotter.add_mesh(line, color=outline_color[:3], line_width=outline_width, opacity=opacity, render_lines_as_tubes=False)
            self._update_ruler(mesh, (xmin, xmax, ymin, ymax, zmin, zmax), labels)

        finally:
            QApplication.restoreOverrideCursor()

    def _update(self):
        """Refresh the layer list and render."""
        self._refresh_layers()
        self._run()

    def _add(self):
        self._update_add_button_state()
        if not self.btn_add.isEnabled():
            return
        self._run(clear_plot=False, require_display_range=True)

    def closeEvent(self,event):
        self._cleanup_extent_tool()
        self._clear_persistent_display_extent()
        if self.plotter:
            self.plotter.close()
        super(Plot3dDialog, self).closeEvent(event)
