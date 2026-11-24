"""SBMT Output Conversion

Converts SBMT output Line features to Polygons.
Automatically adjusts longitude range to the selected CRS.
Splits features that cross longitude boundaries.
"""

import os
from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QPushButton, QGroupBox, QFileDialog, QMessageBox,
    QLineEdit, QRadioButton, QButtonGroup, QCheckBox,
)
from qgis.core import (
    QgsMapLayerProxyModel, QgsVectorLayer, QgsWkbTypes,
    QgsRasterLayer, Qgis, QgsMessageLog,
)
from qgis.gui import QgsMapLayerComboBox, QgsProjectionSelectionWidget

from ..core.sbmt_converter import convert_sbmt, save_gdf


class SbmtConvertDialog(QDialog):
    """Dialog for SBMT output conversion."""

    OUTPUT_PREFIX = "output_"

    def __init__(self, iface, parent=None):
        super().__init__(parent or iface.mainWindow())
        self.iface = iface
        self.setWindowTitle("SBMT Conversion")
        self.setMinimumWidth(480)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # Input layer / file
        grp_input = QGroupBox("Input Data")
        il = QVBoxLayout(grp_input)

        self.rb_layer = QRadioButton("Layer")
        self.rb_file = QRadioButton("File")
        self.rb_folder = QRadioButton("Folder")
        self.rb_layer.setChecked(True)
        bg = QButtonGroup(self)
        bg.addButton(self.rb_layer)
        bg.addButton(self.rb_file)
        bg.addButton(self.rb_folder)

        self.cmb_layer = QgsMapLayerComboBox()
        self.cmb_layer.setFilters(QgsMapLayerProxyModel.VectorLayer)

        self.txt_file = QLineEdit()
        self.txt_file.setPlaceholderText("Select Shapefile...")
        self.txt_file.setReadOnly(True)
        self.btn_file = QPushButton("Browse...")
        self.btn_file.clicked.connect(self._browse_input)

        file_row = QHBoxLayout()
        file_row.addWidget(self.txt_file)
        file_row.addWidget(self.btn_file)

        input_mode_row = QHBoxLayout()
        input_mode_row.addWidget(self.rb_file)
        input_mode_row.addWidget(self.rb_folder)
        input_mode_row.addStretch()

        il.addWidget(self.rb_layer)
        il.addWidget(self.cmb_layer)
        il.addLayout(input_mode_row)
        il.addLayout(file_row)

        self.rb_layer.toggled.connect(lambda c: self.cmb_layer.setEnabled(c))
        self.rb_file.toggled.connect(lambda c: self.txt_file.setEnabled(c))
        self.rb_folder.toggled.connect(lambda c: self.txt_file.setEnabled(c))
        self.rb_file.toggled.connect(self._update_output_placeholder)
        self.rb_folder.toggled.connect(self._update_output_placeholder)
        self.rb_layer.toggled.connect(self._update_output_placeholder)
        self.txt_file.setEnabled(False)
        self.btn_file.setEnabled(True)

        layout.addWidget(grp_input)

        # CRS definition (CRS assigned to the output file)
        grp_crs = QGroupBox("Output CRS")
        cl = QVBoxLayout(grp_crs)

        self.rb_view_crs = QRadioButton("Use Current View CRS")
        self.rb_custom_crs = QRadioButton("Specify CRS")
        self.rb_reference_crs = QRadioButton("Reference File")
        self.rb_view_crs.setChecked(True)
        crs_bg = QButtonGroup(self)
        crs_bg.addButton(self.rb_view_crs)
        crs_bg.addButton(self.rb_custom_crs)
        crs_bg.addButton(self.rb_reference_crs)

        self.crs_selector = QgsProjectionSelectionWidget()
        self.crs_selector.setEnabled(False)
        self.rb_custom_crs.toggled.connect(self.crs_selector.setEnabled)

        prj_row = QHBoxLayout()
        self.txt_prj_file = QLineEdit()
        self.txt_prj_file.setReadOnly(True)
        self.txt_prj_file.setPlaceholderText("Select Reference GeoPackage or GeoTIFF...")
        self.txt_prj_file.setEnabled(False)
        self.btn_prj_file = QPushButton("Browse...")
        self.btn_prj_file.setEnabled(False)
        self.btn_prj_file.clicked.connect(self._browse_reference_file)
        prj_row.addWidget(self.txt_prj_file)
        prj_row.addWidget(self.btn_prj_file)

        self.rb_reference_crs.toggled.connect(lambda c: self.txt_prj_file.setEnabled(c))
        self.rb_reference_crs.toggled.connect(lambda c: self.btn_prj_file.setEnabled(c))

        cl.addWidget(self.rb_view_crs)
        cl.addWidget(self.rb_custom_crs)
        cl.addWidget(self.crs_selector)
        cl.addWidget(self.rb_reference_crs)
        cl.addLayout(prj_row)

        grp_conversion = QGroupBox("Coordinate Conversion")
        conversion_layout = QVBoxLayout(grp_conversion)

        self.chk_convert_longitude = QCheckBox("Convert Longitude Range to 0-360")
        self.chk_convert_longitude.setChecked(True)
        conversion_layout.addWidget(self.chk_convert_longitude)

        range_layout = QHBoxLayout()
        range_layout.addWidget(QLabel("Input Longitude Range"))
        range_layout.addWidget(QLabel("Min"))
        self.txt_lon_min = QLineEdit("-180")
        range_layout.addWidget(self.txt_lon_min)
        range_layout.addWidget(QLabel("Max"))
        self.txt_lon_max = QLineEdit("180")
        range_layout.addWidget(self.txt_lon_max)
        conversion_layout.addLayout(range_layout)

        self.chk_convert_longitude.toggled.connect(self._update_longitude_range_enabled)
        layout.addWidget(grp_conversion)

        # Output
        grp_out = QGroupBox("Output")
        out_layout = QVBoxLayout(grp_out)
        fmt_layout = QHBoxLayout()
        fmt_label = QLabel("Format")
        fmt_label.setMinimumWidth(120)
        fmt_layout.addWidget(fmt_label)
        self.cmb_output_format = QComboBox()
        self.cmb_output_format.addItem("GeoPackage (*.gpkg)", ".gpkg")
        self.cmb_output_format.addItem("Shapefile (*.shp)", ".shp")
        self.cmb_output_format.currentIndexChanged.connect(self._sync_output_path_extension)
        self.cmb_output_format.currentIndexChanged.connect(self._update_output_placeholder)
        fmt_layout.addWidget(self.cmb_output_format)
        fmt_layout.addStretch()
        out_layout.addLayout(fmt_layout)

        geometry_layout = QHBoxLayout()
        geometry_label = QLabel("Output Geometry")
        geometry_label.setMinimumWidth(120)
        geometry_layout.addWidget(geometry_label)
        self.cmb_geometry_type = QComboBox()
        self.cmb_geometry_type.addItem("Line", "line")
        self.cmb_geometry_type.addItem("Polygon", "polygon")
        geometry_layout.addWidget(self.cmb_geometry_type)
        geometry_layout.addStretch()
        out_layout.addLayout(geometry_layout)

        # CRS selection group lives inside Output so it reads as the output file CRS.
        out_layout.addWidget(grp_crs)

        ol = QHBoxLayout()
        self.lbl_output_path = QLabel("Output File")
        self.lbl_output_path.setMinimumWidth(120)
        ol.addWidget(self.lbl_output_path)
        self.txt_output = QLineEdit()
        self.txt_output.setPlaceholderText("Output File Path...")
        self.txt_output.setReadOnly(True)
        self.btn_output = QPushButton("Browse...")
        self.btn_output.clicked.connect(self._browse_output)
        ol.addWidget(self.txt_output)
        ol.addWidget(self.btn_output)
        out_layout.addLayout(ol)
        layout.addWidget(grp_out)

        self.btn_run = QPushButton("Run")
        self.btn_run.clicked.connect(self._run)
        layout.addWidget(self.btn_run)
        self._update_output_placeholder()
        self._update_longitude_range_enabled()

    # ------------------------------------------------------------------
    # Browse helpers
    # ------------------------------------------------------------------

    def _browse_input(self):
        if self.rb_folder.isChecked():
            path = QFileDialog.getExistingDirectory(self, "Select Input Folder", "")
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Shapefile", "", "Shapefiles (*.shp);;All Files (*)"
            )
        if path:
            self.txt_file.setText(path)
            if self.rb_folder.isChecked():
                self.rb_folder.setChecked(True)
            else:
                self.rb_file.setChecked(True)

    def _browse_output(self):
        selected_ext = self.cmb_output_format.currentData()
        if self.rb_folder.isChecked():
            path = QFileDialog.getExistingDirectory(self, "Select Output Folder", "")
            if path:
                self.txt_output.setText(path)
        else:
            if selected_ext == ".shp":
                file_filter = "Shapefile (*.shp);;All Files (*)"
            else:
                file_filter = "GeoPackage (*.gpkg);;All Files (*)"

            path, _ = QFileDialog.getSaveFileName(
                self, "Save Output", "",
                file_filter
            )
            if path:
                if not path.lower().endswith(selected_ext):
                    path = f"{path}{selected_ext}"
                self.txt_output.setText(path)

    def _browse_reference_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Reference File",
            "",
            "Reference Files (*.gpkg *.tif *.tiff);;All Files (*)",
        )
        if path:
            self.txt_prj_file.setText(path)

    def _update_output_placeholder(self):
        selected_ext = self.cmb_output_format.currentData()
        if self.rb_folder.isChecked():
            self.lbl_output_path.setText("Output Folder")
            self.txt_file.setPlaceholderText("Select Folder Containing Shapefiles...")
            self.txt_output.setPlaceholderText("Output Folder Path...")
        else:
            self.lbl_output_path.setText("Output File")
            self.txt_file.setPlaceholderText("Select Shapefile...")
            self.txt_output.setPlaceholderText("Output File Path...")

    def _sync_output_path_extension(self):
        if self.rb_folder.isChecked():
            return
        output_path = self.txt_output.text().strip()
        if not output_path:
            return

        selected_ext = self.cmb_output_format.currentData()
        base, _ = os.path.splitext(output_path)
        self.txt_output.setText(f"{base}{selected_ext}")

    def _update_longitude_range_enabled(self):
        enabled = self.chk_convert_longitude.isChecked()
        self.txt_lon_min.setEnabled(enabled)
        self.txt_lon_max.setEnabled(enabled)

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def _run(self):
        # Determine input layer
        if self.rb_layer.isChecked():
            source_layers = [self.cmb_layer.currentLayer()]
            if source_layers[0] is None:
                QMessageBox.warning(self, "Warning", "Please select a layer.")
                return
            input_mode = "layer"
        else:
            input_path = self.txt_file.text().strip()
            if self.rb_folder.isChecked():
                if not input_path or not os.path.isdir(input_path):
                    QMessageBox.warning(self, "Warning", "Please select a valid input folder.")
                    return
                source_layers = self._load_layers_from_folder(input_path)
                if not source_layers:
                    QMessageBox.warning(self, "Warning", "No valid Shapefiles found in the selected folder.")
                    return
                input_mode = "folder"
            else:
                if not input_path or not os.path.isfile(input_path):
                    QMessageBox.warning(self, "Warning", "Please select a valid input file.")
                    return
                source_layer = QgsVectorLayer(input_path, "sbmt_input", "ogr")
                if not source_layer.isValid():
                    QMessageBox.critical(self, "Error", "Failed to load input file.")
                    return
                source_layers = [source_layer]
                input_mode = "file"

        output_path = self.txt_output.text().strip()
        if not output_path:
            QMessageBox.warning(self, "Warning", "Please specify an output path.")
            return
        selected_ext = self.cmb_output_format.currentData()
        if input_mode == "folder":
            if not os.path.isdir(output_path):
                QMessageBox.warning(self, "Warning", "Please specify a valid output folder.")
                return
        else:
            if not output_path.lower().endswith(selected_ext):
                output_path = f"{output_path}{selected_ext}"
                self.txt_output.setText(output_path)
            output_dir = os.path.dirname(output_path) or os.getcwd()
            if not os.path.isdir(output_dir):
                QMessageBox.warning(self, "Warning", "Please specify a valid output folder.")
                return

        # Get CRS
        if self.rb_view_crs.isChecked():
            crs = self.iface.mapCanvas().mapSettings().destinationCrs()
        elif self.rb_reference_crs.isChecked():
            prj_path = self.txt_prj_file.text().strip()
            if not prj_path or not os.path.isfile(prj_path):
                QMessageBox.warning(self, "Warning", "Please select a valid reference file.")
                return
            try:
                crs = self._load_crs_from_reference(prj_path)
            except ValueError as e:
                QMessageBox.critical(self, "Error", str(e))
                return
        else:
            crs = self.crs_selector.crs()

        convert_longitude = self.chk_convert_longitude.isChecked()
        input_lon_min = None
        input_lon_max = None
        if convert_longitude:
            try:
                input_lon_min = float(self.txt_lon_min.text())
                input_lon_max = float(self.txt_lon_max.text())
            except ValueError:
                QMessageBox.warning(self, "Warning", "Input longitude range must be numeric.")
                return
            if input_lon_min >= input_lon_max:
                QMessageBox.warning(self, "Warning", "Input longitude range min must be less than max.")
                return

        try:
            saved_paths = []
            for source_layer in source_layers:
                _log_sbmt(f"Converting layer '{source_layer.name()}' with geometry '{QgsWkbTypes.displayString(source_layer.wkbType())}'.")
                inputpath = self._source_layer_path(source_layer)
                self._validate_sbmt_layer(source_layer)
                transformed_gdf = convert_sbmt(
                    inputpath,
                    crs.toWkt(),
                    self.cmb_geometry_type.currentData(),
                    convert_longitude=convert_longitude,
                    input_lon_min=input_lon_min,
                    input_lon_max=input_lon_max,
                )
                if input_mode == "folder":
                    layer_output_path = self._build_output_path_for_layer(source_layer, output_path)
                else:
                    layer_output_path = output_path
                save_gdf(transformed_gdf, layer_output_path)
                saved_paths.append(layer_output_path)

            if input_mode == "folder":
                QMessageBox.information(
                    self,
                    "Complete",
                    f"{len(saved_paths)} file(s) saved to:\n{output_path}",
                )
            else:
                QMessageBox.information(self, "Complete", f"Output saved to:\n{saved_paths[0]}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _load_layers_from_folder(self, folder_path):
        layers = []
        for entry in sorted(os.listdir(folder_path)):
            if not entry.lower().endswith(".shp"):
                continue
            shp_path = os.path.join(folder_path, entry)
            layer_name = os.path.splitext(entry)[0]
            layer = QgsVectorLayer(shp_path, layer_name, "ogr")
            if layer.isValid():
                layers.append(layer)
        return layers

    def _build_output_path_for_layer(self, source_layer, output_dir):
        selected_ext = self.cmb_output_format.currentData()
        base_name = source_layer.name() or "sbmt_output"
        return os.path.join(output_dir, f"{self.OUTPUT_PREFIX}{base_name}{selected_ext}")

    def _source_layer_path(self, source_layer):
        inputpath = source_layer.dataProvider().dataSourceUri()
        if "|" in inputpath:
            inputpath = inputpath.split("|", 1)[0]
        if not inputpath or not os.path.exists(inputpath):
            raise ValueError("Input layer must have a file-based data source.")
        return inputpath

    def _validate_sbmt_layer(self, source_layer):
        source_wkb = source_layer.wkbType()
        if source_wkb != QgsWkbTypes.MultiLineString and source_wkb != QgsWkbTypes.MultiLineStringZ:
            raise ValueError(
                "SBMT input must be a Multi Line layer. "
                f"Unsupported geometry: {QgsWkbTypes.displayString(source_wkb)}."
            )

    def _load_crs_from_reference(self, reference_path):
        ext = os.path.splitext(reference_path)[1].lower()
        if ext == ".gpkg":
            layer = QgsVectorLayer(reference_path, "sbmt_reference", "ogr")
        elif ext in {".tif", ".tiff"}:
            layer = QgsRasterLayer(reference_path, "sbmt_reference")
        else:
            raise ValueError("Unsupported reference file format. Select a GeoPackage or GeoTIFF.")

        if not layer.isValid():
            raise ValueError("Failed to load CRS from the selected reference file.")

        crs = layer.crs()
        if not crs.isValid():
            raise ValueError("The selected reference file does not have a valid CRS.")
        return crs


def _log_sbmt(message):
    QgsMessageLog.logMessage(message, "JAXA QGIS Plugin", Qgis.Info)
