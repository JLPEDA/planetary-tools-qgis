import os

from qgis.PyQt.QtCore import Qt, QThread
from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QComboBox, QPushButton,
    QFileDialog, QGroupBox, QRadioButton, QLineEdit, QMessageBox, QCheckBox,
    QMenu, QAction, QApplication, QWidget, QDialogButtonBox, QProgressDialog
)
from qgis.PyQt.QtGui import QDoubleValidator
from qgis.core import (
    QgsProject, QgsVectorLayer, QgsRasterLayer, QgsRectangle,
    QgsMessageLog, QgsProcessingUtils, Qgis
)
from qgis.gui import QgsProcessingMultipleSelectionDialog, QgsMapToolExtent

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot
import numpy as np

try:
    import geopandas as gpd
    geopandas_available = True
except ImportError:
    geopandas_available = False

try:
    import rasterio
    from rasterio.transform import Affine
    from rasterio.crs import CRS
    rasterio_available = True
except ImportError:
    rasterio_available = False

from ..core.raster_map import rasterize_attributes, write_raster


class RasterizeWorker(QObject):
    """Worker for rasterizing attributes in a background thread."""

    progressChanged = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    errorOccurred = pyqtSignal(str)
    canceled = pyqtSignal()

    def __init__(self, vector_gdf, selected_attributes, output_path, out_transform,
                 out_width, out_height, out_crs, algorithm, output_count_layer):
        super().__init__()
        self.vector_gdf = vector_gdf
        self.selected_attributes = selected_attributes
        self.output_path = output_path
        self.out_transform = out_transform
        self.out_width = out_width
        self.out_height = out_height
        self.out_crs = out_crs
        self.algorithm = algorithm
        self.output_count_layer = output_count_layer
        self._canceled = False

    def cancel(self):
        self._canceled = True

    @pyqtSlot()
    def run(self):
        try:
            cnl = len(self.selected_attributes)
            out_arr, count_arr = rasterize_attributes(
                self.vector_gdf,
                self.selected_attributes,
                (self.out_height, self.out_width),
                self.out_transform,
                algorithm=self.algorithm,
                batch_size=1000,
                progress_callback=lambda value: self.progressChanged.emit(
                    5 + int(value * 0.85),
                    "Processing raster...",
                ),
                canceled=lambda: self._canceled,
            )

            if self._canceled:
                self.canceled.emit()
                return
            if out_arr is None:
                self.canceled.emit()
                return

            self.progressChanged.emit(90, "Writing output raster...")
            nodata_val = -9999
            write_raster(
                self.output_path,
                out_arr,
                (self.out_height, self.out_width),
                self.out_crs,
                self.out_transform,
                cnl,
                "float32",
                nodata_val,
            )

            count_path = None
            if self.output_count_layer:
                count_path = self._build_count_path(self.output_path)
                write_raster(
                    count_path,
                    count_arr,
                    (self.out_height, self.out_width),
                    self.out_crs,
                    self.out_transform,
                    1,
                    "int16",
                    nodata_val,
                )

            self.progressChanged.emit(100, "Finishing...")
            self.finished.emit({"output_path": self.output_path, "count_path": count_path})
        except Exception as e:
            self.errorOccurred.emit(str(e))

    def _build_count_path(self, output_path):
        base, ext = os.path.splitext(output_path)
        ext = ext if ext else ".tif"
        return f"{base}_count{ext}"


class MapCreationDialog(QDialog):
    """Map Creation (GeoPackage to Raster)."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("Map Creation")

        self.old_map_tool = None
        self.extent_map_tool = None
        self.selected_attributes = []
        self.supported_vector_extensions = (".gpkg", ".shp", ".geojson", ".json")

        self.worker = None
        self.thread = None
        self.progress_dialog = None
        self._folder_jobs = None
        self._worker_outcome = None
        self._cancel_requested = False

        self._build_ui()

    def _build_ui(self):
        float_validator = QDoubleValidator()
        float_validator.setNotation(QDoubleValidator.StandardNotation)

        main_layout = QVBoxLayout(self)
        wrapper_grid = QGridLayout()

        title_label = QLabel("Map Creation")
        title_label.setStyleSheet("font-weight: bold;")
        wrapper_grid.addWidget(title_label, 0, 0, 1, 2)

        left_grid = QGridLayout()

        left_grid.addWidget(QLabel("Input Data"), 0, 0)
        input_mode_layout = QHBoxLayout()
        self.input_mode_layer = QRadioButton("Layer")
        self.input_mode_file = QRadioButton("File")
        self.input_mode_folder = QRadioButton("Folder")
        self.input_mode_layer.setChecked(True)
        input_mode_layout.addWidget(self.input_mode_layer)
        input_mode_layout.addWidget(self.input_mode_file)
        input_mode_layout.addWidget(self.input_mode_folder)
        input_mode_layout.addStretch()
        left_grid.addLayout(input_mode_layout, 0, 1, 1, 2)

        self.vector_layer_combo = QComboBox()
        self.populate_vector_layers()
        self.vector_layer_combo.currentIndexChanged.connect(self.reset_attributes)
        left_grid.addWidget(self.vector_layer_combo, 1, 1, 1, 2)

        self.input_source_line_edit = QLineEdit()
        self.input_source_line_edit.setReadOnly(True)
        self.input_source_line_edit.setVisible(False)
        self.input_source_button = QPushButton("…")
        self.input_source_button.setMaximumWidth(30)
        self.input_source_button.clicked.connect(self.choose_input_source)
        self.input_source_button.setVisible(False)
        left_grid.addWidget(self.input_source_line_edit, 1, 1)
        left_grid.addWidget(self.input_source_button, 1, 2)

        self.attribute_button = QPushButton("…")
        self.attribute_button.setMaximumWidth(30)
        self.attribute_button.clicked.connect(self.select_attributes)
        self.attribute_label = QLineEdit("0 Fields Selected")
        self.attribute_label.setReadOnly(True)
        left_grid.addWidget(QLabel("Attributes"), 2, 0)
        left_grid.addWidget(self.attribute_label, 2, 1)
        left_grid.addWidget(self.attribute_button, 2, 2)

        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItems(["Mean", "Median", "Weighted", "Min", "Max"])
        left_grid.addWidget(QLabel("Rasterization Algorithm"), 3, 0)
        left_grid.addWidget(self.algorithm_combo, 3, 1, 1, 2)

        self.output_button = QPushButton("…")
        self.output_button.setMaximumWidth(30)
        self.output_button.clicked.connect(self.show_output_menu)
        self.output_path_label = QLineEdit("[Save to Temporary File]")
        self.output_path_label.setReadOnly(True)
        left_grid.addWidget(QLabel("Output"), 4, 0)
        left_grid.addWidget(self.output_path_label, 4, 1)
        left_grid.addWidget(self.output_button, 4, 2)

        self.count_layer_check = QCheckBox("Output Count Raster (Data Count per Pixel)")
        self.count_layer_check.setChecked(False)
        left_grid.addWidget(self.count_layer_check, 5, 0, 1, 3)

        wrapper_grid.addLayout(left_grid, 1, 0, alignment=Qt.AlignTop)

        right_grid = QGridLayout()

        extent_group = QGroupBox("Spatial Extent")
        extent_layout = QVBoxLayout()
        self.extent_entire_layer = QRadioButton("Use Entire Layer")
        self.extent_entire_layer.setChecked(True)
        self.extent_layer = QRadioButton("Use Layer Extent")
        self.extent_layer_combo = QComboBox()
        self.populate_raster_layers(self.extent_layer_combo)
        self.extent_layer_combo.setEnabled(False)
        self.extent_manual = QRadioButton("Set Bounds Manually")

        self.xmin, self.xmax = QLineEdit(), QLineEdit()
        self.ymin, self.ymax = QLineEdit(), QLineEdit()
        self.draw_on_map_button = QPushButton("Draw on Map")
        self.draw_on_map_button.setFixedWidth(120)

        for widget in [self.xmin, self.xmax, self.ymin, self.ymax, self.draw_on_map_button]:
            widget.setEnabled(False)
        for widget in [self.xmin, self.xmax, self.ymin, self.ymax]:
            widget.setValidator(float_validator)

        extent_layout.addWidget(self.extent_entire_layer)
        extent_layout.addWidget(self.extent_layer)
        extent_layout.addWidget(self.extent_layer_combo)
        extent_layout.addWidget(self.extent_manual)

        extent_grid = QGridLayout()
        extent_grid.addWidget(QLabel("X min"), 0, 0)
        extent_grid.addWidget(self.xmin, 0, 1)
        extent_grid.addWidget(QLabel("X max"), 0, 2)
        extent_grid.addWidget(self.xmax, 0, 3)
        extent_grid.addWidget(QLabel("Y min"), 1, 0)
        extent_grid.addWidget(self.ymin, 1, 1)
        extent_grid.addWidget(QLabel("Y max"), 1, 2)
        extent_grid.addWidget(self.ymax, 1, 3)
        extent_layout.addLayout(extent_grid)
        extent_layout.addWidget(self.draw_on_map_button)
        extent_group.setLayout(extent_layout)

        resolution_group = QGroupBox("Resolution")
        resolution_layout = QVBoxLayout()
        self.res_layer_resolution = QRadioButton("Use Layer Resolution")
        self.res_layer_resolution.setChecked(True)
        self.res_layer_combo = QComboBox()
        self.populate_raster_layers(self.res_layer_combo)
        self.res_manual = QRadioButton("Specify Manually")
        self.xres, self.yres = QLineEdit(), QLineEdit()

        for widget in [self.xres, self.yres]:
            widget.setEnabled(False)
            widget.setFixedWidth(110)
            widget.setValidator(float_validator)

        resolution_layout.addWidget(self.res_layer_resolution)
        resolution_layout.addWidget(self.res_layer_combo)
        resolution_layout.addWidget(self.res_manual)

        res_grid = QGridLayout()
        res_grid.addWidget(QLabel("X"), 0, 0)
        res_grid.addWidget(self.xres, 0, 1)
        res_grid.addWidget(QLabel("deg/px"), 0, 2)
        res_grid.addWidget(QLabel("Y"), 1, 0)
        res_grid.addWidget(self.yres, 1, 1)
        res_grid.addWidget(QLabel("deg/px"), 1, 2)

        res_widget = QWidget()
        res_widget.setLayout(res_grid)
        resolution_layout.addWidget(res_widget, alignment=Qt.AlignLeft)
        resolution_group.setLayout(resolution_layout)

        right_grid.addWidget(extent_group, 0, 0)
        right_grid.addWidget(resolution_group, 1, 0)

        wrapper_grid.addLayout(right_grid, 1, 1)
        main_layout.addLayout(wrapper_grid)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.button_box.button(QDialogButtonBox.Ok).setText("Run")
        self.button_box.button(QDialogButtonBox.Cancel).setText("Close")
        self.button_box.rejected.connect(self.reject)
        self.button_box.accepted.connect(self.on_run_clicked)
        main_layout.addWidget(self.button_box)

        self.extent_layer.toggled.connect(self.toggle_extent_combo)
        self.extent_manual.toggled.connect(self.toggle_extent_fields)
        self.draw_on_map_button.clicked.connect(self.on_draw_on_map_clicked)
        self.res_layer_resolution.toggled.connect(self.toggle_resolution_combo)
        self.res_manual.toggled.connect(self.toggle_resolution_fields)
        self.input_mode_layer.toggled.connect(self.update_input_mode_ui)
        self.input_mode_file.toggled.connect(self.update_input_mode_ui)
        self.input_mode_folder.toggled.connect(self.update_input_mode_ui)
        self.update_input_mode_ui()

    def toggle_extent_combo(self):
        self.extent_layer_combo.setEnabled(self.extent_layer.isChecked())

    def toggle_extent_fields(self):
        enabled = self.extent_manual.isChecked()
        for widget in [self.xmin, self.xmax, self.ymin, self.ymax, self.draw_on_map_button]:
            widget.setEnabled(enabled)

    def toggle_resolution_combo(self):
        self.res_layer_combo.setEnabled(self.res_layer_resolution.isChecked())

    def toggle_resolution_fields(self):
        enabled = self.res_manual.isChecked()
        for widget in [self.xres, self.yres]:
            widget.setEnabled(enabled)

    def populate_vector_layers(self):
        self.vector_layer_combo.clear()
        layers = [layer for layer in QgsProject.instance().mapLayers().values() if isinstance(layer, QgsVectorLayer)]
        for layer in layers:
            self.vector_layer_combo.addItem(layer.name(), layer.id())

    def populate_raster_layers(self, combo_box):
        combo_box.clear()
        layers = [layer for layer in QgsProject.instance().mapLayers().values() if isinstance(layer, QgsRasterLayer)]
        for layer in layers:
            combo_box.addItem(layer.name(), layer.id())

    def select_attributes(self):
        fields = self.get_available_attribute_fields()
        dialog = QgsProcessingMultipleSelectionDialog(
            availableOptions=fields,
            selectedOptions=self.selected_attributes,
            parent=self,
        )
        if dialog.exec_() == QDialog.Accepted:
            self.selected_attributes = dialog.selectedOptions()
            self.attribute_label.setText(f"{len(self.selected_attributes)} Fields Selected")

    def build_output_menu(self):
        menu = QMenu(self)

        action_temp = QAction("Save to Temporary File", self)
        action_temp.triggered.connect(self.set_temporary_file_output)
        menu.addAction(action_temp)

        if self.input_mode_folder.isChecked():
            action_folder = QAction("Save to Folder", self)
            action_folder.triggered.connect(self.choose_output_folder)
            menu.addAction(action_folder)
        else:
            action_file = QAction("Save to File", self)
            action_file.triggered.connect(self.choose_output_file)
            menu.addAction(action_file)

        return menu

    def show_output_menu(self):
        QApplication.setEffectEnabled(Qt.UI_AnimateMenu, False)
        menu = self.build_output_menu()
        menu.exec_(self.output_button.mapToGlobal(self.output_button.rect().bottomLeft()))
        QApplication.setEffectEnabled(Qt.UI_AnimateMenu, True)

    def set_temporary_file_output(self):
        self.output_path_label.setText("[Save to Temporary File]")

    def choose_output_file(self):
        filepath, _ = QFileDialog.getSaveFileName(self, "Select output file", "", "GeoTiff (*.tif);;All files (*)")
        if filepath:
            self.output_path_label.setText(filepath)

    def choose_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select output folder", "")
        if folder:
            self.output_path_label.setText(folder)

    def reset_attributes(self):
        self.selected_attributes = []
        self.attribute_label.setText("0 Fields Selected")

    def update_input_mode_ui(self):
        is_layer = self.input_mode_layer.isChecked()
        self.vector_layer_combo.setVisible(is_layer)
        self.input_source_line_edit.setVisible(not is_layer)
        self.input_source_button.setVisible(not is_layer)
        # Per the spec, "Save to Temporary File" is the default output for every
        # input mode (Layer / File / Folder), so show that sentinel rather than
        # leaving the field blank when switching to File or Folder input.
        self.output_path_label.setText("[Save to Temporary File]")
        self.reset_attributes()

    def choose_input_source(self):
        if self.input_mode_file.isChecked():
            filepath, _ = QFileDialog.getOpenFileName(
                self,
                "Select input file",
                "",
                "Vector Files (*.gpkg *.shp *.geojson *.json);;All files (*)",
            )
            if filepath:
                self.input_source_line_edit.setText(filepath)
                self.reset_attributes()
        elif self.input_mode_folder.isChecked():
            folder = QFileDialog.getExistingDirectory(self, "Select input folder", "")
            if folder:
                self.input_source_line_edit.setText(folder)
                self.reset_attributes()

    def get_available_attribute_fields(self):
        if self.input_mode_layer.isChecked():
            layer_id = self.vector_layer_combo.currentData()
            vector_layer = QgsProject.instance().mapLayer(layer_id)
            if not vector_layer:
                return []
            return [field.name() for field in vector_layer.fields() if field.isNumeric()]

        source_path = self.input_source_line_edit.text().strip()
        if not source_path:
            return []

        target_path = source_path
        if self.input_mode_folder.isChecked():
            files = self.list_input_files(source_path)
            if not files:
                return []
            target_path = files[0]

        try:
            gdf = gpd.read_file(target_path)
        except Exception:
            return []
        return [col for col in gdf.columns if col != "geometry" and np.issubdtype(gdf[col].dtype, np.number)]

    def list_input_files(self, folder_path):
        if not folder_path or not os.path.isdir(folder_path):
            return []
        return [
            os.path.join(folder_path, name)
            for name in sorted(os.listdir(folder_path))
            if os.path.splitext(name)[1].lower() in self.supported_vector_extensions
        ]

    def on_draw_on_map_clicked(self):
        canvas = self.iface.mapCanvas()
        self.old_map_tool = canvas.mapTool()
        self.extent_map_tool = QgsMapToolExtent(canvas)
        self.extent_map_tool.setAction(None)
        self.extent_map_tool.extentChanged.connect(self.on_user_drew_extent)
        canvas.setMapTool(self.extent_map_tool)
        self.hide()

    def on_user_drew_extent(self, rect: QgsRectangle):
        self.xmin.setText(str(rect.xMinimum()))
        self.xmax.setText(str(rect.xMaximum()))
        self.ymin.setText(str(rect.yMinimum()))
        self.ymax.setText(str(rect.yMaximum()))

        self.extent_map_tool.clearRubberBand()

        canvas = self.iface.mapCanvas()
        canvas.setMapTool(self.old_map_tool)

        self.show()
        self.raise_()
        self.activateWindow()

        self.extent_map_tool.extentChanged.disconnect(self.on_user_drew_extent)
        self.extent_map_tool = None
        self.old_map_tool = None

    def on_run_clicked(self):
        if self.thread is not None or self._folder_jobs is not None:
            return

        if not geopandas_available or not rasterio_available:
            QMessageBox.warning(
                self,
                "Library Error",
                "Required libraries are missing. Please install geopandas and rasterio.",
            )
            return

        input_mode = self.get_input_mode()
        input_layer_name = self.vector_layer_combo.currentText()
        input_layer_id = self.vector_layer_combo.currentData()
        input_source_path = self.input_source_line_edit.text().strip()
        selected_attributes = self.selected_attributes
        algorithm = self.algorithm_combo.currentText()
        output_count_layer = self.count_layer_check.isChecked()
        output_path = self.output_path_label.text()

        extent_selection = None
        extent_values = None
        if self.extent_entire_layer.isChecked():
            extent_selection = "Entire Layer"
        elif self.extent_layer.isChecked():
            extent_selection = "Use Layer Extent"
        elif self.extent_manual.isChecked():
            extent_selection = "Set Bounds Manually"

        if extent_selection == "Use Layer Extent":
            extent_values = {
                "layer_id": self.extent_layer_combo.currentData(),
                "layer_name": self.extent_layer_combo.currentText(),
            }
        elif extent_selection == "Set Bounds Manually":
            extent_values = {
                "X min": self.xmin.text(),
                "X max": self.xmax.text(),
                "Y min": self.ymin.text(),
                "Y max": self.ymax.text(),
            }

        resolution_selection = None
        resolution_values = None
        if self.res_layer_resolution.isChecked():
            resolution_selection = "Use Layer Resolution"
        elif self.res_manual.isChecked():
            resolution_selection = "Specify Manually"

        if resolution_selection == "Use Layer Resolution":
            resolution_values = {
                "layer_id": self.res_layer_combo.currentData(),
                "layer_name": self.res_layer_combo.currentText(),
            }
        elif resolution_selection == "Specify Manually":
            resolution_values = {
                "X resolution": self.xres.text(),
                "Y resolution": self.yres.text(),
            }

        errors = []
        if input_mode == "layer":
            if not input_layer_name:
                errors.append("No input layer selected.")
        elif input_mode == "file":
            if not input_source_path or not os.path.isfile(input_source_path):
                errors.append("No valid input file selected.")
        else:
            input_files = self.list_input_files(input_source_path)
            if not input_source_path or not os.path.isdir(input_source_path):
                errors.append("No valid input folder selected.")
            elif not input_files:
                errors.append("No supported vector files found in input folder.")
        if not selected_attributes:
            errors.append("No attributes selected.")
        is_temporary_output = output_path == "[Save to Temporary File]"
        if not output_path:
            errors.append("No output destination specified.")
        elif input_mode == "folder" and not is_temporary_output and not os.path.isdir(output_path):
            errors.append("Output must be a folder for folder input.")

        if not extent_selection:
            errors.append("No spatial extent option selected.")
        else:
            if extent_selection == "Use Layer Extent":
                try:
                    if not (extent_values["layer_id"] and extent_values["layer_name"]):
                        errors.append("No reference raster selected for layer extent.")
                except (ValueError, KeyError, TypeError):
                    errors.append("Invalid reference raster selected for layer extent.")
            elif extent_selection == "Set Bounds Manually":
                try:
                    xmin = float(extent_values["X min"])
                    xmax = float(extent_values["X max"])
                    ymin = float(extent_values["Y min"])
                    ymax = float(extent_values["Y max"])
                    if xmin >= xmax:
                        errors.append("X min must be less than X max.")
                    if ymin >= ymax:
                        errors.append("Y min must be less than Y max.")
                except (ValueError, KeyError, TypeError):
                    errors.append("Invalid manual extent bounds.")

        if not resolution_selection:
            errors.append("No resolution option selected.")
        else:
            if resolution_selection == "Use Layer Resolution":
                try:
                    if not (resolution_values["layer_id"] and resolution_values["layer_name"]):
                        errors.append("No reference raster selected for layer resolution.")
                except (ValueError, KeyError, TypeError):
                    errors.append("Invalid reference raster selected for layer resolution.")
            elif resolution_selection == "Specify Manually":
                try:
                    xres = float(resolution_values["X resolution"])
                    yres = float(resolution_values["Y resolution"])
                    if xres <= 0 or yres <= 0:
                        errors.append("Resolution values must be > 0.")
                except (ValueError, KeyError, TypeError):
                    errors.append("Invalid manual resolution entries.")

        if errors:
            msg_text = "Please correct the following errors:\n\n" + "\n".join(errors)
            QMessageBox.warning(self, "Validation Error", msg_text)
            return

        if input_mode == "folder":
            self.process_raster_folder(
                input_source_path,
                selected_attributes,
                algorithm,
                output_count_layer,
                output_path,
                extent_selection,
                extent_values,
                resolution_selection,
                resolution_values,
            )
        else:
            self.process_raster(
                input_mode,
                input_layer_id,
                input_layer_name,
                input_source_path,
                selected_attributes,
                algorithm,
                output_count_layer,
                output_path,
                extent_selection,
                extent_values,
                resolution_selection,
                resolution_values,
            )

    def process_raster(self, input_mode, input_layer_id, input_layer_name, input_source_path, selected_attributes, algorithm, output_count_layer, output_path,
                       extent_selection, extent_values, resolution_selection, resolution_values):
        QgsMessageLog.logMessage("Starting Raster Processing", "JAXA QGIS Plugin", Qgis.Info)
        QgsMessageLog.logMessage(f"Input Mode: {input_mode}", "JAXA QGIS Plugin", Qgis.Info)
        QgsMessageLog.logMessage(f"Input Layer: {input_layer_name}", "JAXA QGIS Plugin", Qgis.Info)
        if input_source_path:
            QgsMessageLog.logMessage(f"Input Source Path: {input_source_path}", "JAXA QGIS Plugin", Qgis.Info)
        QgsMessageLog.logMessage(f"Selected Attributes: {selected_attributes}", "JAXA QGIS Plugin", Qgis.Info)
        QgsMessageLog.logMessage(f"Rasterization Algorithm: {algorithm}", "JAXA QGIS Plugin", Qgis.Info)
        QgsMessageLog.logMessage(f"Output Count Raster: {output_count_layer}", "JAXA QGIS Plugin", Qgis.Info)
        QgsMessageLog.logMessage(f"Output Path: {output_path}", "JAXA QGIS Plugin", Qgis.Info)

        if not output_path:
            QMessageBox.warning(self, "Output Error", "No output file selected.")
            return
        if output_path == "[Save to Temporary File]":
            output_path = QgsProcessingUtils.generateTempFilename("result.tif")

        vector_layer, input_path, vector = self.resolve_input_vector(input_mode, input_layer_id, input_layer_name, input_source_path)
        if input_path is None or vector is None:
            return

        minx = maxx = miny = maxy = None

        extent_ref_layer = None
        extent_ref_path = None
        extent_ref_transform = None
        extent_ref_crs = None

        if extent_selection == "Entire Layer":
            if vector_layer:
                extent = vector_layer.extent()
                minx = extent.xMinimum()
                maxx = extent.xMaximum()
                miny = extent.yMinimum()
                maxy = extent.yMaximum()
            else:
                minx, miny, maxx, maxy = vector.total_bounds
        elif extent_selection == "Use Layer Extent":
            ref_layer_name = extent_values["layer_name"]
            ref_layer_id = extent_values["layer_id"]
            lyr = QgsProject.instance().mapLayer(ref_layer_id)
            extent_ref_layer = lyr if isinstance(lyr, QgsRasterLayer) else None

            if not extent_ref_layer or not extent_ref_layer.isValid():
                QMessageBox.warning(self, "Layer Error", f"Could not find valid reference raster: {ref_layer_name}")
                return

            extent_ref_path = extent_ref_layer.dataProvider().dataSourceUri().split("|")[0]
            try:
                with rasterio.open(extent_ref_path) as ref_rst:
                    minx, miny, maxx, maxy = ref_rst.bounds
                    extent_ref_transform = ref_rst.transform
                    extent_ref_crs = ref_rst.crs
            except Exception as e:
                QMessageBox.warning(self, "Layer Error", f"Failed to read extent from raster: {e}")
                return
        elif extent_selection == "Set Bounds Manually":
            try:
                minx = float(extent_values["X min"])
                maxx = float(extent_values["X max"])
                miny = float(extent_values["Y min"])
                maxy = float(extent_values["Y max"])
            except (ValueError, KeyError):
                QMessageBox.warning(self, "Extent Error", "Invalid manual extent entries.")
                return

        if None in [minx, maxx, miny, maxy] or (minx >= maxx or miny >= maxy):
            QMessageBox.warning(self, "Extent Error", "Invalid or empty bounding box.")
            return

        resolution_ref_layer = None
        resolution_ref_path = None
        resolution_ref_transform = None
        resolution_ref_crs = None
        xres = yres = None

        if resolution_selection == "Use Layer Resolution":
            ref_layer_name = resolution_values["layer_name"]
            ref_layer_id = resolution_values["layer_id"]

            if extent_ref_layer is not None and extent_ref_layer.id() == ref_layer_id:
                resolution_ref_layer = extent_ref_layer
                resolution_ref_path = extent_ref_path
                resolution_ref_transform = extent_ref_transform
                resolution_ref_crs = extent_ref_crs
            else:
                lyr = QgsProject.instance().mapLayer(ref_layer_id)
                resolution_ref_layer = lyr if isinstance(lyr, QgsRasterLayer) else None

                if not resolution_ref_layer or not resolution_ref_layer.isValid():
                    QMessageBox.warning(self, "Layer Error", f"Could not find valid reference raster for resolution: {ref_layer_name}")
                    return

                resolution_ref_path = resolution_ref_layer.dataProvider().dataSourceUri().split("|")[0]
                try:
                    with rasterio.open(resolution_ref_path) as ref_rst:
                        resolution_ref_transform = ref_rst.transform
                        resolution_ref_crs = ref_rst.crs
                except Exception as e:
                    QMessageBox.warning(self, "Layer Error", f"Failed to read resolution from raster: {e}")
                    return

            if resolution_ref_transform is None:
                QMessageBox.warning(self, "Resolution Error", "No reference raster transform available.")
                return

            xres = abs(resolution_ref_transform.a)
            yres = abs(resolution_ref_transform.e)

        elif resolution_selection == "Specify Manually":
            try:
                xres = float(resolution_values["X resolution"])
                yres = float(resolution_values["Y resolution"])
            except (ValueError, KeyError):
                QMessageBox.warning(self, "Resolution Error", "Invalid manual resolution entries.")
                return

        if not xres or not yres or xres <= 0 or yres <= 0:
            QMessageBox.warning(self, "Resolution Error", "Invalid resolution.")
            return

        out_width = int(round((maxx - minx) / xres))
        out_height = int(round((maxy - miny) / yres))
        out_transform = Affine(xres, 0, minx, 0, -yres, maxy)

        out_crs = None
        if resolution_selection == "Use Layer Resolution" and resolution_ref_crs is not None:
            out_crs = resolution_ref_crs
        if not out_crs and extent_selection == "Use Layer Extent" and extent_ref_crs is not None:
            out_crs = extent_ref_crs
        if not out_crs:
            if vector_layer:
                vector_crs = vector_layer.crs()
                if vector_crs.isValid():
                    try:
                        out_crs = CRS.from_string(vector_crs.authid())
                    except Exception:
                        out_crs = CRS.from_string(vector_crs.toProj())
            elif vector.crs:
                try:
                    out_crs = CRS.from_user_input(vector.crs)
                except Exception:
                    out_crs = None

        self.worker = RasterizeWorker(
            vector_gdf=vector,
            selected_attributes=selected_attributes,
            output_path=output_path,
            out_transform=out_transform,
            out_width=out_width,
            out_height=out_height,
            out_crs=out_crs,
            algorithm=algorithm,
            output_count_layer=output_count_layer,
        )

        self.thread = QThread(parent=self.iface.mainWindow())
        self.worker.moveToThread(self.thread)

        self.worker.progressChanged.connect(self.onWorkerProgressChanged)
        self.worker.finished.connect(self.onWorkerFinished)
        self.worker.errorOccurred.connect(self.onWorkerError)
        self.worker.canceled.connect(self.onWorkerCanceled)
        self.thread.started.connect(self.worker.run)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.onThreadFinished)

        self.progress_dialog = QProgressDialog("Processing raster...", "Cancel", 0, 100, self)
        self.progress_dialog.setWindowTitle("Processing")
        self.progress_dialog.setWindowModality(Qt.WindowModal)
        self.progress_dialog.setAutoClose(False)
        self.progress_dialog.setAutoReset(False)
        self.progress_dialog.canceled.connect(self.onProgressDialogCancelPressed)

        self._worker_outcome = None
        self._cancel_requested = False
        self.button_box.button(QDialogButtonBox.Ok).setEnabled(False)
        self.thread.start()
        self.progress_dialog.show()
        return True

    def process_raster_folder(self, input_folder_path, selected_attributes, algorithm, output_count_layer, output_folder_path,
                              extent_selection, extent_values, resolution_selection, resolution_values):
        input_files = self.list_input_files(input_folder_path)
        if not input_files:
            QMessageBox.warning(self, "Input Error", "No supported vector files found in input folder.")
            return

        try:
            self._validate_folder_attribute_consistency(input_files, selected_attributes)
        except Exception as e:
            QMessageBox.warning(self, "Input Error", str(e))
            return

        self._folder_jobs = []
        for input_file in input_files:
            output_name = os.path.splitext(os.path.basename(input_file))[0] + ".tif"
            if output_folder_path == "[Save to Temporary File]":
                output_path = QgsProcessingUtils.generateTempFilename(output_name)
            else:
                output_path = os.path.join(output_folder_path, output_name)
            self._folder_jobs.append((
                "file",
                None,
                os.path.basename(input_file),
                input_file,
                list(selected_attributes),
                algorithm,
                output_count_layer,
                output_path,
                extent_selection,
                extent_values,
                resolution_selection,
                resolution_values,
            ))
        QgsMessageLog.logMessage(
            f"Starting folder raster processing: {len(input_files)} files",
            "JAXA QGIS Plugin", Qgis.Info,
        )
        self._cancel_requested = False
        self._start_next_folder_job()

    def _start_next_folder_job(self):
        if self._cancel_requested:
            self._finish_processing("Raster processing canceled.")
            return
        if not self._folder_jobs:
            self._finish_processing("Folder raster processing complete.")
            QMessageBox.information(self, "Processing Complete", "Folder raster processing is complete.")
            return

        job = self._folder_jobs.pop(0)
        try:
            started = self.process_raster(*job)
        except Exception as e:
            self._finish_processing(f"Failed to start raster processing: {e}", Qgis.Warning)
            QMessageBox.warning(self, "Output Error", f"Failed to process: {e}")
            return
        if not started:
            self._finish_processing(
                f"Folder raster processing stopped before processing: {job[3]}", Qgis.Warning,
            )

    def _finish_processing(self, message, level=Qgis.Info):
        self._folder_jobs = None
        self.button_box.button(QDialogButtonBox.Ok).setEnabled(True)
        QgsMessageLog.logMessage(message, "JAXA QGIS Plugin", level)

    def _validate_folder_attribute_consistency(self, input_files, selected_attributes):
        def numeric_fields(file_path):
            gdf = gpd.read_file(file_path)
            return sorted(
                [
                    col
                    for col in gdf.columns
                    if col != "geometry" and np.issubdtype(gdf[col].dtype, np.number)
                ]
            )

        reference_file = input_files[0]
        reference_fields = numeric_fields(reference_file)

        for attr in selected_attributes:
            if attr not in reference_fields:
                raise ValueError(
                    f"Selected attribute '{attr}' was not found in the reference file: {os.path.basename(reference_file)}"
                )

        for file_path in input_files[1:]:
            current_fields = numeric_fields(file_path)
            if current_fields != reference_fields:
                raise ValueError(
                    "Attribute mismatch detected between input files in the folder. "
                    f"Reference: {os.path.basename(reference_file)}, "
                    f"Mismatch: {os.path.basename(file_path)}"
                )

    def resolve_input_vector(self, input_mode, input_layer_id, input_layer_name, input_source_path):
        if input_mode == "layer":
            lyr = QgsProject.instance().mapLayer(input_layer_id)
            vector_layer = lyr if isinstance(lyr, QgsVectorLayer) else None
            if not vector_layer or not vector_layer.isValid():
                QMessageBox.warning(self, "Layer Error", f"Could not find valid vector layer: {input_layer_name}")
                return None, None, None
            input_path = vector_layer.dataProvider().dataSourceUri().split("|")[0]
        else:
            vector_layer = None
            input_path = input_source_path

        try:
            vector = gpd.read_file(input_path)
        except Exception as e:
            QMessageBox.warning(self, "Input Error", f"Failed to read input vector: {e}")
            return None, None, None
        return vector_layer, input_path, vector

    def get_input_mode(self):
        if self.input_mode_file.isChecked():
            return "file"
        if self.input_mode_folder.isChecked():
            return "folder"
        return "layer"

    def onWorkerProgressChanged(self, value, text):
        if self.progress_dialog:
            self.progress_dialog.setLabelText(text)
            self.progress_dialog.setValue(value)

    def onWorkerFinished(self, result):
        self._worker_outcome = ("success", result)
        self.thread.quit()

    def onWorkerError(self, error_msg):
        self._worker_outcome = ("error", error_msg)
        self.thread.quit()

    def onWorkerCanceled(self):
        self._worker_outcome = ("canceled", None)
        self.thread.quit()

    def onThreadFinished(self):
        # Advance the folder queue only after the current thread has stopped.
        thread = self.thread
        self.thread = None
        self.worker = None
        thread.deleteLater()
        if self.progress_dialog:
            self.progress_dialog.blockSignals(True)
            self.progress_dialog.close()
            self.progress_dialog.deleteLater()
            self.progress_dialog = None

        status, result = self._worker_outcome or ("error", "Raster worker stopped without a result.")
        self._worker_outcome = None
        if status == "error":
            self._finish_processing(f"Raster processing failed: {result}", Qgis.Warning)
            QMessageBox.warning(self, "Output Error", f"Failed to process: {result}")
            return
        if status == "canceled" or self._cancel_requested:
            self._finish_processing("Raster processing canceled.")
            return

        try:
            for path in (result["output_path"], result.get("count_path")):
                if not path:
                    continue
                layer = QgsRasterLayer(path, os.path.basename(path))
                if not layer.isValid():
                    raise ValueError(f"Failed to load the raster layer: {path}")
                QgsProject.instance().addMapLayer(layer)
        except Exception as e:
            self._finish_processing(f"Failed to load raster output: {e}", Qgis.Warning)
            QMessageBox.warning(self, "Layer Error", str(e))
            return

        QgsMessageLog.logMessage(
            f"Raster processing complete: {result['output_path']}",
            "JAXA QGIS Plugin", Qgis.Info,
        )
        if self._folder_jobs is not None:
            self._start_next_folder_job()
        else:
            self._finish_processing("Raster processing complete.")
            QMessageBox.information(self, "Processing Complete", "Raster processing is complete.")

    def onProgressDialogCancelPressed(self):
        QgsMessageLog.logMessage("Received CANCELED. Aborting...", "JAXA QGIS Plugin", Qgis.Info)
        self._cancel_requested = True
        if self.worker:
            self.worker.cancel()

    def reject(self):
        if self.thread is not None:
            self.onProgressDialogCancelPressed()
            return
        super().reject()

    def closeEvent(self, event):
        if self.thread is not None:
            self.onProgressDialogCancelPressed()
            event.ignore()
            return
        if self.extent_map_tool:
            try:
                self.extent_map_tool.extentChanged.disconnect(self.on_user_drew_extent)
            except Exception:  # nosec B110
                pass
            self.extent_map_tool = None
        if self.old_map_tool:
            self.iface.mapCanvas().setMapTool(self.old_map_tool)
            self.old_map_tool = None
        event.accept()
