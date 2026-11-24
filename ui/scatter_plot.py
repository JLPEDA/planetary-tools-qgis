"""Scatter Plot Dialog - Feature 6: Create scatter plots from two raster layers."""

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QComboBox, QPushButton, QGroupBox, QMessageBox, QSizePolicy,
    QCheckBox, QRadioButton, QWidget
)
from qgis.core import (
    Qgis, QgsRasterLayer, QgsVectorLayer,
    QgsGeometry, QgsWkbTypes, QgsPointXY,
)
from qgis.gui import QgsMapLayerComboBox, QgsMapTool, QgsRubberBand

from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from ..core.scatter_plot import plot_scatter_data, read_raster_data

try:
    from rasterio.enums import Resampling
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


class _MaskPolygonMapTool(QgsMapTool):
    def __init__(self, canvas, dialog):
        super().__init__(canvas)
        self._dialog = dialog
        self.setCursor(Qt.CrossCursor)

    def canvasPressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dialog._handle_mask_left_click(self.toMapCoordinates(event.pos()))
        elif event.button() == Qt.RightButton:
            self._dialog._handle_mask_right_click()

    def canvasMoveEvent(self, event):
        self._dialog._handle_mask_mouse_move(self.toMapCoordinates(event.pos()))


class ScatterPlotDialog(QDialog):
    """Dialog for creating scatter plots from two raster layers."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("Scatter Plot")
        self.setMinimumSize(800, 480)
        self._mask_geometry = None
        self._mask_draw_points = []
        self._mask_hover_point = None
        self._mask_tool = None
        self._previous_map_tool = None
        self._mask_rubber_band = None
        self._setup_ui()

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        left_widget = QWidget(self)
        left_widget.setMaximumWidth(380)
        left_widget.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Maximum)
        left_panel = QVBoxLayout(left_widget)
        left_panel.setContentsMargins(0, 0, 0, 0)
        left_panel.setSpacing(4)

        right_widget = QWidget(self)
        right_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_panel = QVBoxLayout(right_widget)
        right_panel.setContentsMargins(0, 0, 0, 0)
        right_panel.setSpacing(6)

        # --- Input parameters ---
        input_group = QGroupBox("Input Parameters")
        form = QFormLayout()

        # X-axis layer
        self.cmb_x_layer = QgsMapLayerComboBox()
        self.cmb_x_layer.setFilters(Qgis.LayerFilters(Qgis.LayerFilter.RasterLayer))
        self.cmb_x_layer.layerChanged.connect(self._update_x_bands)
        form.addRow("X-axis Layer", self.cmb_x_layer)

        # X-axis band
        self.cmb_x_band = QComboBox()
        form.addRow("X-axis Band", self.cmb_x_band)

        # Y-axis layer
        self.cmb_y_layer = QgsMapLayerComboBox()
        self.cmb_y_layer.setFilters(Qgis.LayerFilters(Qgis.LayerFilter.RasterLayer))
        self.cmb_y_layer.layerChanged.connect(self._update_y_bands)
        form.addRow("Y-axis Layer", self.cmb_y_layer)

        # Y-axis band
        self.cmb_y_band = QComboBox()
        form.addRow("Y-axis Band", self.cmb_y_band)

        self.cmb_plot_type = QComboBox()
        self.cmb_plot_type.addItem("Scatter", "scatter")
        self.cmb_plot_type.addItem("Heatmap", "heatmap")
        form.addRow("Plot Type", self.cmb_plot_type)

        self.chk_use_mask = QCheckBox()
        self.chk_use_mask.toggled.connect(self._on_mask_toggled)
        form.addRow("Use Mask", self.chk_use_mask)

        mask_source_row = QHBoxLayout()
        self.rb_mask_source_layer = QRadioButton("Layer")
        self.rb_mask_source_draw = QRadioButton("Draw")
        self.rb_mask_source_layer.setChecked(True)
        self.rb_mask_source_layer.toggled.connect(self._on_mask_source_changed)
        self.rb_mask_source_draw.toggled.connect(self._on_mask_source_changed)
        mask_source_row.addWidget(self.rb_mask_source_layer)
        mask_source_row.addWidget(self.rb_mask_source_draw)
        mask_source_row.addStretch()
        form.addRow("Mask Creation Method", mask_source_row)

        self.cmb_mask_type = QComboBox()
        self.cmb_mask_type.addItem("Binary", "binary")
        self.cmb_mask_type.addItem("Label", "label")
        self.cmb_mask_type.addItem("Vector", "vector")
        self.cmb_mask_type.currentIndexChanged.connect(self._on_mask_type_changed)
        form.addRow("Mask Type", self.cmb_mask_type)

        self.cmb_mask_layer = QgsMapLayerComboBox()
        self.cmb_mask_layer.setFilters(Qgis.LayerFilters(Qgis.LayerFilter.RasterLayer | Qgis.LayerFilter.VectorLayer))
        self.cmb_mask_layer.layerChanged.connect(self._refresh_mask_fields)
        form.addRow("Mask Layer", self.cmb_mask_layer)

        self.cmb_mask_field = QComboBox()
        self.cmb_mask_field.setEnabled(False)
        form.addRow("Vector Class Field (Optional)", self.cmb_mask_field)

        self.cmb_resampling = QComboBox()
        self.cmb_resampling.addItem("Nearest Neighbor", "NN")
        self.cmb_resampling.addItem("Bilinear", "BI")
        self.cmb_resampling.addItem("Cubic Convolution", "CC")
        form.addRow("Resample Method", self.cmb_resampling)

        input_group.setLayout(form)
        input_group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        left_panel.addWidget(input_group, 0)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        self.btn_run = QPushButton("Run")
        self.btn_run.setFixedWidth(120)
        self.btn_run.clicked.connect(self._run)
        btn_layout.addWidget(self.btn_run)
        btn_layout.addStretch()
        left_panel.addLayout(btn_layout)

        # --- Matplotlib canvas ---
        self.figure = Figure(figsize=(8, 6), facecolor="white")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background-color: white;")
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.toolbar = NavigationToolbar(self.canvas, self)
        right_panel.addWidget(self.toolbar, 0)
        right_panel.addWidget(self.canvas, 1)

        main_layout.addWidget(left_widget, 0, Qt.AlignTop)
        main_layout.addWidget(right_widget, 1)
        main_layout.setStretchFactor(right_widget, 1)

        # Initialize band lists
        self._update_x_bands()
        self._update_y_bands()
        self._on_mask_toggled(False)

    # ------------------------------------------------------------------
    def _update_x_bands(self):
        self._populate_bands(self.cmb_x_layer.currentLayer(), self.cmb_x_band)

    def _update_y_bands(self):
        self._populate_bands(self.cmb_y_layer.currentLayer(), self.cmb_y_band)

    @staticmethod
    def _populate_bands(layer, combo):
        combo.clear()
        if layer and isinstance(layer, QgsRasterLayer):
            for i in range(1, layer.bandCount() + 1):
                name = layer.bandName(i) or f"Band {i}"
                combo.addItem(name, i)

    @staticmethod
    def _axis_label(layer, band_combo):
        if not layer:
            return ""
        if layer.bandCount() <= 1:
            return layer.name()
        band_name = band_combo.currentText().strip()
        return f"{layer.name()} ({band_name})" if band_name else layer.name()

    def _on_mask_toggled(self, checked):
        self.cmb_mask_type.setEnabled(checked)
        self.cmb_resampling.setEnabled(checked)
        self.rb_mask_source_layer.setEnabled(checked)
        self.rb_mask_source_draw.setEnabled(checked)
        if not checked:
            self._cancel_mask_drawing()
        self._update_mask_layer_filter()
        self._on_mask_source_changed()
        self._on_mask_type_changed(self.cmb_mask_type.currentIndex() if checked else -1)

    def _on_mask_type_changed(self, _index):
        self._update_mask_layer_filter()
        is_vector = (
            self.chk_use_mask.isChecked()
            and self._current_mask_source() == "layer"
            and self.cmb_mask_type.currentData() == "vector"
        )
        self.cmb_mask_field.setEnabled(is_vector)
        self._refresh_mask_fields()

    def _update_mask_layer_filter(self):
        current_layer = self.cmb_mask_layer.currentLayer()
        if self.cmb_mask_type.currentData() == "vector":
            self.cmb_mask_layer.setFilters(Qgis.LayerFilters(Qgis.LayerFilter.VectorLayer))
            if current_layer is not None and not isinstance(current_layer, QgsVectorLayer):
                self.cmb_mask_layer.setLayer(None)
        else:
            self.cmb_mask_layer.setFilters(Qgis.LayerFilters(Qgis.LayerFilter.RasterLayer))
            if current_layer is not None and not isinstance(current_layer, QgsRasterLayer):
                self.cmb_mask_layer.setLayer(None)

    def _current_mask_source(self):
        return "draw" if self.rb_mask_source_draw.isChecked() else "layer"

    def _on_mask_source_changed(self, *_args):
        use_mask = self.chk_use_mask.isChecked()
        mask_source = self._current_mask_source()
        is_layer = use_mask and mask_source == "layer"
        is_draw = use_mask and mask_source == "draw"
        self.cmb_mask_layer.setEnabled(is_layer)
        if is_draw:
            self.cmb_mask_type.setCurrentIndex(self.cmb_mask_type.findData("binary"))
            self.cmb_mask_type.setEnabled(False)
            self._start_mask_drawing()
        else:
            self._cancel_mask_drawing()
            self.cmb_mask_type.setEnabled(use_mask)
        self._refresh_mask_fields()

    def _refresh_mask_fields(self):
        self.cmb_mask_field.clear()
        self.cmb_mask_field.setEnabled(False)
        if not self.chk_use_mask.isChecked() or self._current_mask_source() != "layer":
            return
        mask_layer = self.cmb_mask_layer.currentLayer()
        if not mask_layer:
            return
        if isinstance(mask_layer, QgsVectorLayer):
            self.cmb_mask_type.setCurrentIndex(self.cmb_mask_type.findData("vector"))
            self.cmb_mask_type.setEnabled(True)
            self.cmb_mask_field.setEnabled(True)
        elif isinstance(mask_layer, QgsRasterLayer):
            if self.cmb_mask_type.currentData() == "vector":
                self.cmb_mask_type.setCurrentIndex(self.cmb_mask_type.findData("binary"))
            self.cmb_mask_type.setEnabled(True)
            return
        else:
            return

        self.cmb_mask_field.addItem("", "")
        for field in mask_layer.fields():
            # Skip the fid column because GeoPandas does not load it.
            if field.name() == "fid":
                continue
            self.cmb_mask_field.addItem(field.name(), field.name())

    def _start_mask_drawing(self):
        canvas = self.iface.mapCanvas()
        self._mask_draw_points = []
        self._mask_hover_point = None
        self._mask_geometry = None
        if self._mask_rubber_band is None:
            self._mask_rubber_band = QgsRubberBand(canvas, QgsWkbTypes.PolygonGeometry)
            line_color = QColor(255, 0, 0, 220)
            fill_color = QColor(255, 0, 0, 60)
            self._mask_rubber_band.setColor(line_color)
            if hasattr(self._mask_rubber_band, "setStrokeColor"):
                self._mask_rubber_band.setStrokeColor(line_color)
            if hasattr(self._mask_rubber_band, "setFillColor"):
                self._mask_rubber_band.setFillColor(fill_color)
            self._mask_rubber_band.setWidth(2)
        else:
            self._mask_rubber_band.reset(QgsWkbTypes.PolygonGeometry)
        if self._mask_tool is None:
            self._mask_tool = _MaskPolygonMapTool(canvas, self)
        if self._previous_map_tool is None:
            self._previous_map_tool = canvas.mapTool()
        canvas.setMapTool(self._mask_tool)

    def _handle_mask_left_click(self, point):
        self._mask_draw_points.append(QgsPointXY(point))
        self._mask_hover_point = None
        self._refresh_mask_rubber_band()

    def _handle_mask_right_click(self):
        if len(self._mask_draw_points) < 3:
            QMessageBox.warning(self, "Warning", "Please draw at least 3 points for the mask.")
            return
        self._mask_geometry = QgsGeometry.fromPolygonXY([self._mask_draw_points])
        self._cleanup_mask_tool()

    def _handle_mask_mouse_move(self, point):
        if not self._mask_draw_points:
            return
        self._mask_hover_point = QgsPointXY(point)
        self._refresh_mask_rubber_band()

    def _refresh_mask_rubber_band(self):
        if self._mask_rubber_band is None:
            return
        self._mask_rubber_band.reset(QgsWkbTypes.PolygonGeometry)
        if not self._mask_draw_points:
            return
        for pt in self._mask_draw_points:
            self._mask_rubber_band.addPoint(pt, False)
        if self._mask_hover_point:
            self._mask_rubber_band.addPoint(self._mask_hover_point, False)
        self._mask_rubber_band.closePoints()
        self._mask_rubber_band.show()

    def _cleanup_mask_tool(self):
        canvas = self.iface.mapCanvas()
        if self._mask_tool:
            if self._previous_map_tool and self._previous_map_tool != self._mask_tool:
                canvas.setMapTool(self._previous_map_tool)
            else:
                canvas.unsetMapTool(self._mask_tool)
        self._mask_tool = None
        self._previous_map_tool = None
        self._mask_draw_points = []
        self._mask_hover_point = None

    def _cancel_mask_drawing(self):
        self._cleanup_mask_tool()
        if self._mask_rubber_band is not None:
            self._mask_rubber_band.reset(QgsWkbTypes.PolygonGeometry)
        self._mask_geometry = None

    def closeEvent(self, event):
        self._cancel_mask_drawing()
        if self._mask_rubber_band:
            self._mask_rubber_band.reset(QgsWkbTypes.PolygonGeometry)
            self.iface.mapCanvas().scene().removeItem(self._mask_rubber_band)
            self._mask_rubber_band = None
        super().closeEvent(event)

    # ------------------------------------------------------------------
    def _run(self):
        x_layer = self.cmb_x_layer.currentLayer()
        y_layer = self.cmb_y_layer.currentLayer()
        if not x_layer or not y_layer:
            QMessageBox.warning(self, "Warning", "Please select both X and Y raster layers.")
            return

        x_band = self.cmb_x_band.currentData()
        y_band = self.cmb_y_band.currentData()
        if x_band is None or y_band is None:
            QMessageBox.warning(self, "Warning", "Please select bands for both axes.")
            return

        mask_source = self._current_mask_source() if self.chk_use_mask.isChecked() else ""
        mask_layer = self.cmb_mask_layer.currentLayer() if self.chk_use_mask.isChecked() else None
        mask_type = self.cmb_mask_type.currentData()
        if self.chk_use_mask.isChecked() and not HAS_RASTERIO:
            QMessageBox.warning(self, "Warning", "rasterio is required for mask processing.")
            return
        if self.chk_use_mask.isChecked() and mask_source == "layer" and mask_layer is None:
            QMessageBox.warning(self, "Warning", "Please select a mask layer.")
            return
        if self.chk_use_mask.isChecked() and mask_source == "draw" and (self._mask_geometry is None or self._mask_geometry.isNull()):
            QMessageBox.warning(self, "Warning", "Please complete the mask polygon with a right-click.")
            return
        try:
            x_data, y_data, mask_data, combined_mask = read_raster_data(
                x_layer.source(),
                x_band,
                y_layer.source(),
                y_band,
                use_mask=self.chk_use_mask.isChecked(),
                mask_source=mask_source,
                mask_layer=mask_layer,
                mask_geometry=self._mask_geometry,
                canvas_crs=self.iface.mapCanvas().mapSettings().destinationCrs(),
                mask_type=mask_type,
                mask_field=self.cmb_mask_field.currentData() or "",
                resample_key=self.cmb_resampling.currentData(),
            )
            plot_scatter_data(
                self.figure,
                x_data,
                y_data,
                x_band,
                y_band,
                use_mask=self.chk_use_mask.isChecked(),
                mask_type=mask_type,
                mask_data=mask_data,
                combined_mask=combined_mask,
                label_x=self._axis_label(x_layer, self.cmb_x_band),
                label_y=self._axis_label(y_layer, self.cmb_y_band),
                plot_type=self.cmb_plot_type.currentData(),
            )
            self.canvas.draw()
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
