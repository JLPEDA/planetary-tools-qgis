"""Format Conversion (AiGIS Compatible)

Converts between GIS formats (GeoTIFF, GeoPackage) and AiGIS formats.
Supported conversions:
  - Raster => AiGIS (MAP data)
  - Raster => AiGIS (Spectrum data)
  - Vector => AiGIS (MAP data)
  - Vector => AiGIS (Spectrum data)
  - AiGIS => Raster
  - AiGIS => Vector
"""

import csv
import os
from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QPushButton, QFileDialog, QMessageBox, QLineEdit, QWidget,
    QProgressBar, QRadioButton, QButtonGroup, QCheckBox, QGroupBox,
)
from qgis.PyQt.QtCore import QThread, Qt
from qgis.core import QgsMapLayerProxyModel, QgsMessageLog, Qgis
from qgis.gui import QgsMapLayerComboBox, QgsProcessingMultipleSelectionDialog

from ..core.format_converter import (
    convert_AiGIS_to_raster,
    convert_AiGIS_to_vector,
    convert_raster_to_AiGIS_multiwavelength,
    convert_raster_to_AiGIS_single,
    convert_vector_to_AiGIS_multiwavelength,
    convert_vector_to_AiGIS_single,
    count_output_path,
)


CONVERT_METHODS = [
    "Raster → AiGIS Map Data",
    "Raster → AiGIS Spectrum Data",
    "Vector → AiGIS Map Data",
    "Vector → AiGIS Spectrum Data",
    "AiGIS → Raster",
    "AiGIS → Vector",
]


class ConversionThread(QThread):
    """Run file conversion without accessing dialog widgets."""

    def __init__(self, input_paths, conversion_args, parent):
        super().__init__(parent)
        self.input_paths = input_paths
        self.conversion_args = conversion_args
        self.error_message = None

    def run(self):
        method_idx, model_path, output_path, output_is_folder, selected_details, wavelength_setting = self.conversion_args
        try:
            _validate_input_details(method_idx, self.input_paths, selected_details)
            for input_path in self.input_paths:
                QgsMessageLog.logMessage(
                    f"Starting AiGIS conversion: {input_path}", "JAXA QGIS Plugin", Qgis.Info,
                )
                _run_conversion(
                    method_idx, input_path, model_path, output_path,
                    output_is_folder, selected_details, wavelength_setting,
                )
                QgsMessageLog.logMessage(
                    f"AiGIS conversion complete: {input_path}", "JAXA QGIS Plugin", Qgis.Info,
                )
        except Exception as e:
            self.error_message = str(e)
            QgsMessageLog.logMessage(
                f"AiGIS conversion failed: {e}", "JAXA QGIS Plugin", Qgis.Warning,
            )


class FormatConvertDialog(QDialog):
    """Dialog for AiGIS format conversion."""

    def __init__(self, iface, parent=None):
        super().__init__(parent or iface.mainWindow())
        self.iface = iface
        self.setWindowTitle("AiGIS Conversion")
        self.setMinimumWidth(480)
        plugin_root = os.path.dirname(os.path.dirname(__file__))
        self.default_nirs3_csv_path = os.path.join(plugin_root, "assets", "nirs3_channels.csv")
        self.default_onc_csv_path = os.path.join(plugin_root, "assets", "onc_t_filters.csv")
        self.input_detail_choices = []
        self.selected_input_details = []
        self._thread = None
        self._disabled_controls = []
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # Conversion method
        layout.addWidget(QLabel("Conversion Method"))
        self.cmb_method = QComboBox()
        self.cmb_method.addItems(CONVERT_METHODS)
        self.cmb_method.currentIndexChanged.connect(self._on_method_changed)
        layout.addWidget(self.cmb_method)

        layout.addWidget(QLabel("Input Data"))
        self.chk_batch_input = QCheckBox("Batch Processing")
        self.chk_batch_input.toggled.connect(self._on_input_source_changed)
        layout.addWidget(self.chk_batch_input)

        layout.addWidget(QLabel("Input Source"))
        input_mode_layout = QHBoxLayout()
        self.rb_input_layer = QRadioButton("Layer")
        self.rb_input_file = QRadioButton("File")
        self.rb_input_file.setChecked(True)
        self.input_source_group = QButtonGroup(self)
        self.input_source_group.addButton(self.rb_input_layer)
        self.input_source_group.addButton(self.rb_input_file)
        self.rb_input_layer.toggled.connect(self._on_input_source_changed)
        self.rb_input_file.toggled.connect(self._on_input_source_changed)
        input_mode_layout.addWidget(self.rb_input_layer)
        input_mode_layout.addWidget(self.rb_input_file)
        input_mode_layout.addStretch()
        layout.addLayout(input_mode_layout)

        self.cmb_input_layer = QgsMapLayerComboBox()
        self.cmb_input_layer.layerChanged.connect(self._update_input_detail_choices)
        layout.addWidget(self.cmb_input_layer)

        self.txt_input = QLineEdit()
        self.txt_input.setReadOnly(True)
        self.btn_input = QPushButton("Browse...")
        self.btn_input.clicked.connect(self._browse_input)
        h_input = QHBoxLayout()
        h_input.addWidget(self.txt_input)
        h_input.addWidget(self.btn_input)
        layout.addLayout(h_input)

        self.lbl_input_detail = QLabel("Band")
        self.cmb_input_detail = QComboBox()
        self.txt_input_detail = QLineEdit()
        self.txt_input_detail.setReadOnly(True)
        self.btn_input_detail = QPushButton("Select...")
        self.btn_input_detail.clicked.connect(self._select_input_details)
        h_input_detail = QHBoxLayout()
        h_input_detail.addWidget(self.cmb_input_detail)
        h_input_detail.addWidget(self.txt_input_detail)
        h_input_detail.addWidget(self.btn_input_detail)
        layout.addWidget(self.lbl_input_detail)
        layout.addLayout(h_input_detail)

        self.grp_wavelength = QGroupBox("Wavelength Setting")
        wavelength_layout = QVBoxLayout(self.grp_wavelength)
        self.rb_wavelength_nirs3 = QRadioButton("NIRS3")
        self.rb_wavelength_onc = QRadioButton("ONC")
        self.rb_wavelength_csv = QRadioButton("From CSV File")
        self.rb_wavelength_nirs3.setChecked(True)
        self.wavelength_source_group = QButtonGroup(self)
        self.wavelength_source_group.addButton(self.rb_wavelength_nirs3)
        self.wavelength_source_group.addButton(self.rb_wavelength_onc)
        self.wavelength_source_group.addButton(self.rb_wavelength_csv)
        wavelength_layout.addWidget(self.rb_wavelength_nirs3)
        wavelength_layout.addWidget(self.rb_wavelength_onc)
        wavelength_layout.addWidget(self.rb_wavelength_csv)
        h_wavelength_csv = QHBoxLayout()
        self.txt_wavelength_csv = QLineEdit()
        self.txt_wavelength_csv.setReadOnly(True)
        self.btn_wavelength_csv = QPushButton("Browse...")
        self.btn_wavelength_csv.clicked.connect(self._browse_wavelength_csv)
        h_wavelength_csv.addWidget(self.txt_wavelength_csv)
        h_wavelength_csv.addWidget(self.btn_wavelength_csv)
        wavelength_layout.addLayout(h_wavelength_csv)
        self.rb_wavelength_nirs3.toggled.connect(self._update_wavelength_csv_input_state)
        self.rb_wavelength_onc.toggled.connect(self._update_wavelength_csv_input_state)
        self.rb_wavelength_csv.toggled.connect(self._update_wavelength_csv_input_state)
        layout.addWidget(self.grp_wavelength)

        # 3D model
        self.grp_model = QWidget()
        mol = QVBoxLayout(self.grp_model)
        mol.setContentsMargins(0, 0, 0, 0)
        self.lbl_model = QLabel("3D Model File (.obj)")
        mol.addWidget(self.lbl_model)
        self.txt_model = QLineEdit()
        self.txt_model.setPlaceholderText("Select a 3D Model File...")
        self.txt_model.setReadOnly(True)
        self.btn_model = QPushButton("Browse...")
        self.btn_model.clicked.connect(self._browse_model)
        h_model = QHBoxLayout()
        h_model.addWidget(self.txt_model)
        h_model.addWidget(self.btn_model)
        mol.addLayout(h_model)
        layout.addWidget(self.grp_model)

        # Output
        layout.addWidget(QLabel("Output"))
        output_mode_layout = QHBoxLayout()
        self.rb_output_file = QRadioButton("File")
        self.rb_output_folder = QRadioButton("Folder")
        self.rb_output_folder.setChecked(True)
        self.output_source_group = QButtonGroup(self)
        self.output_source_group.addButton(self.rb_output_file)
        self.output_source_group.addButton(self.rb_output_folder)
        self.rb_output_file.toggled.connect(self._on_output_source_changed)
        self.rb_output_folder.toggled.connect(self._on_output_source_changed)
        output_mode_layout.addWidget(self.rb_output_file)
        output_mode_layout.addWidget(self.rb_output_folder)
        output_mode_layout.addStretch()
        layout.addLayout(output_mode_layout)

        ol = QHBoxLayout()
        self.txt_output = QLineEdit()
        self.txt_output.setReadOnly(True)
        self.txt_output.setPlaceholderText("Output Folder Path...")
        self.btn_output = QPushButton("Browse...")
        self.btn_output.clicked.connect(self._browse_output)
        ol.addWidget(self.txt_output)
        ol.addWidget(self.btn_output)
        layout.addLayout(ol)

        # Progress
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        self.btn_run = QPushButton("Run")
        self.btn_run.clicked.connect(self._run)
        layout.addWidget(self.btn_run)
        self._update_layer_filter()
        self._update_input_placeholder()
        self._on_input_source_changed()
        self._update_wavelength_setting_visibility()
        self._update_wavelength_csv_input_state()

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def _on_method_changed(self, idx):
        self.grp_model.setVisible(True)
        if idx in (4, 5):
            self.lbl_model.setText("3D Model File (.bds or .obj)")
            self.txt_model.setPlaceholderText("Select a BDS or OBJ Shape Model...")
        else:
            self.lbl_model.setText("3D Model File (.obj)")
            self.txt_model.setPlaceholderText("Select a 3D Model File...")
        if idx in (4, 5) and self._get_input_source() == "layer":
            self.rb_input_file.setChecked(True)
        is_batch_input = self._get_input_source() == "folder"
        self.rb_input_layer.setEnabled(not is_batch_input and idx not in (4, 5))
        self.rb_input_file.setEnabled(not is_batch_input)
        self._update_layer_filter()
        self._sync_output_mode_with_input_mode()
        self._on_output_source_changed()
        self._update_input_placeholder()
        self._update_input_detail_choices()
        self._update_wavelength_setting_visibility()

    def _on_input_source_changed(self, *_args):
        self.txt_input.clear()
        self.txt_output.clear()
        is_layer_input = self._get_input_source() == "layer"
        is_batch_input = self._get_input_source() == "folder"
        self.rb_input_layer.setEnabled(not is_batch_input and self.cmb_method.currentIndex() not in (4, 5))
        self.rb_input_file.setEnabled(not is_batch_input)
        self.cmb_input_layer.setVisible(is_layer_input)
        self.txt_input.setVisible(not is_layer_input)
        self.btn_input.setVisible(not is_layer_input)
        self._sync_output_mode_with_input_mode()
        self._on_output_source_changed()
        self._update_input_placeholder()
        self._update_input_detail_choices()

    def _update_input_placeholder(self):
        if self._get_input_source() == "layer":
            self.txt_input.setPlaceholderText("Input Layer...")
        elif self._get_input_source() == "folder":
            self.txt_input.setPlaceholderText("Input Folder Path for Batch Processing...")
        else:
            self.txt_input.setPlaceholderText("Input File Path...")

    def _get_input_source(self):
        if self.chk_batch_input.isChecked():
            return "folder"
        if self.rb_input_layer.isChecked():
            return "layer"
        return "file"

    def _get_output_source(self):
        return "folder" if self.rb_output_folder.isChecked() else "file"

    def _sync_output_mode_with_input_mode(self):
        is_folder_input = self._get_input_source() == "folder"
        self.rb_output_file.setEnabled(not is_folder_input)
        if is_folder_input:
            self.rb_output_folder.setChecked(True)

    def _update_layer_filter(self):
        idx = self.cmb_method.currentIndex()
        if idx in (0, 1):
            self.cmb_input_layer.setFilters(QgsMapLayerProxyModel.RasterLayer)
        elif idx in (2, 3):
            self.cmb_input_layer.setFilters(QgsMapLayerProxyModel.VectorLayer)

    def _on_output_source_changed(self, *_args):
        self.txt_output.clear()
        if self._get_output_source() == "folder":
            self.txt_output.setPlaceholderText("Select Output Folder...")
        else:
            ext, _filter = _get_output_file_spec(self.cmb_method.currentIndex())
            self.txt_output.setPlaceholderText(f"Output File Path (*{ext})...")

    def _browse_input(self):
        idx = self.cmb_method.currentIndex()
        if self._get_input_source() == "folder":
            path = QFileDialog.getExistingDirectory(self, "Select Input Folder")
        else:
            if idx in (4, 5):
                filt = "AiGIS Files (*.dat *.bin *.txt);;All Files (*)"
            elif idx in (0, 1):
                filt = "Raster Files (*.tif *.tiff);;All Files (*)"
            elif idx in (2, 3):
                filt = "Vector Files (*.gpkg *.shp);;All Files (*)"
            else:
                filt = "All Files (*)"

            path, _ = QFileDialog.getOpenFileName(self, "Select Input", "", filt)
        if path:
            self.txt_input.setText(path)
            self._update_input_detail_choices()

    def _browse_model(self):
        idx = self.cmb_method.currentIndex()
        if idx in (4, 5):
            file_filter = "3D Shape Model (*.bds *.obj);;All Files (*)"
            title = "Select 3D Shape Model"
        else:
            file_filter = "OBJ Files (*.obj);;All Files (*)"
            title = "Select 3D Model"
        path, _ = QFileDialog.getOpenFileName(
            self, title, "", file_filter
        )
        if path:
            self.txt_model.setText(path)

    def _browse_wavelength_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Wavelength CSV", "", "CSV Files (*.csv);;All Files (*)")
        if path:
            self.txt_wavelength_csv.setText(path)

    def _browse_output(self):
        method_idx = self.cmb_method.currentIndex()
        if self._get_output_source() == "folder":
            path = QFileDialog.getExistingDirectory(self, "Select Output Folder")
            if path:
                self.txt_output.setText(path)
            return

        ext, file_filter = _get_output_file_spec(method_idx)
        path, _ = QFileDialog.getSaveFileName(self, "Select Output File", "", file_filter)
        if path:
            if ext and not path.lower().endswith(ext):
                path = f"{path}{ext}"
            self.txt_output.setText(path)

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def _run(self):
        if self._thread is not None:
            return

        input_path = self.txt_input.text()
        output_path = self.txt_output.text()
        model_path = self.txt_model.text()
        method_idx = self.cmb_method.currentIndex()
        input_source = self._get_input_source()
        output_source = self._get_output_source()

        if input_source == "layer":
            layer = self.cmb_input_layer.currentLayer()
            if layer is None:
                QMessageBox.warning(self, "Warning", "Please select a valid input layer.")
                return
            try:
                input_path = self._source_layer_path(layer)
            except ValueError as e:
                QMessageBox.warning(self, "Warning", str(e))
                return
        elif input_source == "folder":
            if not input_path or not os.path.isdir(input_path):
                QMessageBox.warning(self, "Warning", "Please select a valid input folder.")
                return
        elif not input_path or not os.path.isfile(input_path):
            QMessageBox.warning(self, "Warning", "Please select a valid input file.")
            return
        if not output_path:
            QMessageBox.warning(self, "Warning", "Please specify output destination.")
            return
        if output_source == "folder":
            if not os.path.isdir(output_path):
                QMessageBox.warning(self, "Warning", "Please specify a valid output folder.")
                return
        elif os.path.isdir(output_path):
            QMessageBox.warning(self, "Warning", "Please specify an output file path.")
            return

        if not model_path or not os.path.isfile(model_path):
            QMessageBox.warning(self, "Warning", "Please select a valid 3D shape model.")
            return

        try:
            model_extension = os.path.splitext(model_path)[1].lower()
            if method_idx in (0, 1, 2, 3) and model_extension != ".obj":
                raise ValueError(
                    f"Unsupported 3D model format: {model_extension or '(no extension)'}. "
                    "Please select an OBJ (.obj) file."
                )
            input_paths = self._collect_input_paths(method_idx, input_path, input_source == "folder")
            if not input_paths:
                QMessageBox.warning(self, "Warning", "No supported input files found in the selected folder.")
                return

            if output_source == "file" and len(input_paths) > 1:
                raise ValueError("Output mode 'File' cannot be used when input source is a folder.")

            selected_details = self._selected_input_details()
            wavelength_setting = self._selected_wavelength_setting(method_idx)

            self._thread = ConversionThread(
                input_paths,
                (method_idx, model_path, output_path, output_source == "folder",
                 selected_details, wavelength_setting),
                self,
            )
            self._thread.finished.connect(self._on_conversion_finished)
            self._set_processing(True)
            self._thread.start()
        except Exception as e:
            if self._thread is not None:
                self._thread.deleteLater()
                self._thread = None
            self._set_processing(False)
            QMessageBox.critical(self, "Error", str(e))

    def _set_processing(self, processing):
        if processing:
            self._disabled_controls = [
                (widget, widget.isEnabled())
                for widget in self.findChildren(QWidget, "", Qt.FindDirectChildrenOnly)
                if widget is not self.progress
            ]
            for widget, _ in self._disabled_controls:
                widget.setEnabled(False)
            self.progress.setRange(0, 0)
        else:
            for widget, enabled in self._disabled_controls:
                widget.setEnabled(enabled)
            self._disabled_controls = []
        self.progress.setVisible(processing)

    def _on_conversion_finished(self):
        thread = self._thread
        self._thread = None
        error_message = thread.error_message
        thread.deleteLater()
        self._set_processing(False)
        if error_message is not None:
            QMessageBox.critical(self, "Error", error_message)
        else:
            QMessageBox.information(self, "Complete", "Conversion complete.")

    def reject(self):
        if self._thread is None:
            super().reject()

    def closeEvent(self, event):
        if self._thread is not None:
            event.ignore()
            return
        super().closeEvent(event)

    def _source_layer_path(self, layer):
        input_path = layer.dataProvider().dataSourceUri()
        if "|" in input_path:
            input_path = input_path.split("|", 1)[0]
        if not input_path or not os.path.exists(input_path):
            raise ValueError("Input layer must have a file-based data source.")
        return input_path

    def _collect_input_paths(self, method_idx, input_path, is_folder):
        if not is_folder:
            return [input_path]

        extensions = _get_input_extensions(method_idx)
        input_paths = []
        for entry in sorted(os.listdir(input_path)):
            full_path = os.path.join(input_path, entry)
            if os.path.isfile(full_path) and entry.lower().endswith(extensions):
                input_paths.append(full_path)
        return input_paths

    def _input_detail_path(self):
        method_idx = self.cmb_method.currentIndex()
        input_source = self._get_input_source()
        if method_idx in (4, 5):
            return None
        if input_source == "layer":
            layer = self.cmb_input_layer.currentLayer()
            if layer is None:
                return None
            try:
                return self._source_layer_path(layer)
            except ValueError:
                return None
        input_path = self.txt_input.text()
        if input_source == "folder":
            input_paths = self._collect_input_paths(method_idx, input_path, True) if os.path.isdir(input_path) else []
            return input_paths[0] if input_paths else None
        return input_path if os.path.isfile(input_path) else None

    def _update_input_detail_choices(self, *_args):
        self.input_detail_choices = []
        self.selected_input_details = []
        self.cmb_input_detail.clear()
        method_idx = self.cmb_method.currentIndex()
        use_detail = method_idx in (0, 1, 2, 3)
        use_multiple_detail = method_idx in (1, 3)
        self.lbl_input_detail.setVisible(use_detail)
        self.cmb_input_detail.setVisible(use_detail and not use_multiple_detail)
        self.txt_input_detail.setVisible(use_detail and use_multiple_detail)
        self.btn_input_detail.setVisible(use_detail and use_multiple_detail)
        if not use_detail:
            self.txt_input_detail.clear()
            return

        self.lbl_input_detail.setText("Band" if method_idx in (0, 1) else "Attribute")
        self._update_input_detail_label()
        input_path = self._input_detail_path()
        if not input_path:
            return

        try:
            metadata = _read_input_detail_metadata(method_idx, input_path)
        except Exception:
            return
        self.input_detail_choices = metadata["choices"]
        for label, value in self.input_detail_choices:
            self.cmb_input_detail.addItem(label, value)
        if use_multiple_detail and len(self.input_detail_choices) == 1:
            self.selected_input_details = [self.input_detail_choices[0]]
        self._update_input_detail_label()

    def _select_input_details(self):
        method_idx = self.cmb_method.currentIndex()
        if method_idx not in (0, 1, 2, 3):
            return
        if not self.input_detail_choices:
            QMessageBox.warning(self, "Warning", "No band or attribute choices are available.")
            return

        labels = [label for label, _value in self.input_detail_choices]
        label_to_choice = {label: (label, value) for label, value in self.input_detail_choices}
        selected_labels = [label for label, _value in self.selected_input_details]
        dialog = QgsProcessingMultipleSelectionDialog(
            availableOptions=labels,
            selectedOptions=selected_labels,
            parent=self,
        )
        if dialog.exec_() == QDialog.Accepted:
            self.selected_input_details = [label_to_choice[label] for label in dialog.selectedOptions() if label in label_to_choice]
            self._update_input_detail_label()

    def _update_input_detail_label(self):
        method_idx = self.cmb_method.currentIndex()
        detail_name = "Bands" if method_idx in (0, 1) else "Attributes"
        count = len(self.selected_input_details)
        self.txt_input_detail.setText(f"{count} {detail_name} Selected")

    def _selected_input_details(self):
        method_idx = self.cmb_method.currentIndex()
        if method_idx in (4, 5):
            return []
        if method_idx in (0, 2):
            selected = self.cmb_input_detail.currentData()
            if selected is None:
                raise ValueError("Please select a band or attribute.")
            return [selected]
        if not self.selected_input_details:
            raise ValueError("Please select at least one band or attribute.")
        values = [value for _label, value in self.selected_input_details]
        return values

    def _update_wavelength_setting_visibility(self):
        self.grp_wavelength.setVisible(self.cmb_method.currentIndex() in (1, 3))

    def _update_wavelength_csv_input_state(self, *_args):
        use_custom_csv = self.rb_wavelength_csv.isChecked()
        self.txt_wavelength_csv.setEnabled(use_custom_csv)
        self.btn_wavelength_csv.setEnabled(use_custom_csv)
        if not use_custom_csv:
            self.txt_wavelength_csv.clear()

    def _selected_wavelength_setting(self, method_idx):
        if method_idx not in (1, 3):
            return None
        if self.rb_wavelength_nirs3.isChecked():
            csv_path = self.default_nirs3_csv_path
        elif self.rb_wavelength_onc.isChecked():
            csv_path = self.default_onc_csv_path
        else:
            csv_path = self.txt_wavelength_csv.text().strip()
        if not csv_path or not os.path.isfile(csv_path):
            raise ValueError("Wavelength CSV path does not exist.")
        try:
            return _read_wavelength_csv(csv_path)
        except (ValueError, csv.Error) as e:
            raise ValueError(
                "Invalid wavelength CSV format. Please check the CSV structure "
                "and ensure that wavelength values are numeric.\n"
                f"Details: {e}"
            ) from e


# ======================================================================
# AiGIS format helpers
# ======================================================================


def _run_conversion(method_idx, input_path, model_path, output_target, output_is_folder, selected_details, wavelength_setting):
    if output_is_folder:
        output_path = _build_batch_output_path(input_path, output_target, method_idx)
    else:
        output_path = output_target
    if method_idx == 0:
        convert_raster_to_AiGIS_single(input_path, model_path, output_path, band=selected_details[0])
    elif method_idx == 1:
        convert_raster_to_AiGIS_multiwavelength(
            input_path,
            model_path,
            output_path,
            count_output_path(output_path, "_cnt"),
            wl=wavelength_setting["values"] if wavelength_setting else None,
            bands=selected_details,
        )
    elif method_idx == 2:
        convert_vector_to_AiGIS_single(
            input_path,
            model_path,
            output_path,
            count_output_path(output_path, "_count"),
            field_name=selected_details[0],
        )
    elif method_idx == 3:
        convert_vector_to_AiGIS_multiwavelength(
            input_path,
            model_path,
            output_path,
            count_output_path(output_path, "_count"),
            field_names=selected_details,
            wl=wavelength_setting["values"] if wavelength_setting else None,
            field_wavelengths=wavelength_setting["field_map"] if wavelength_setting else None,
        )
    elif method_idx == 4:
        convert_AiGIS_to_raster(input_path, model_path, output_path)
    elif method_idx == 5:
        convert_AiGIS_to_vector(input_path, model_path, output_path)


def _validate_input_details(method_idx, input_paths, selected_details):
    if method_idx in (4, 5):
        return
    reference = _read_input_detail_metadata(method_idx, input_paths[0])
    reference_signature = reference["signature"]
    reference_values = [value for _label, value in reference["choices"]]
    missing_details = [detail for detail in selected_details if detail not in reference_values]
    if missing_details:
        raise ValueError("The selected band or attribute was not found in the reference input.")

    for input_path in input_paths[1:]:
        metadata = _read_input_detail_metadata(method_idx, input_path)
        if metadata["signature"] != reference_signature:
            raise ValueError(
                "Input file does not match the reference band or attribute settings: "
                f"{os.path.basename(input_path)}"
            )


def _get_output_file_spec(method_idx):
    if method_idx in (0, 1, 2, 3):
        return ".txt", "AiGIS Files (*.txt);;All Files (*)"
    if method_idx == 4:
        return ".tif", "GeoTIFF (*.tif);;All Files (*)"
    if method_idx == 5:
        return ".gpkg", "GeoPackage (*.gpkg);;All Files (*)"
    return "", "All Files (*)"


def _get_input_extensions(method_idx):
    if method_idx in (4, 5):
        return (".dat", ".bin", ".txt")
    if method_idx in (0, 1):
        return (".tif", ".tiff")
    if method_idx in (2, 3):
        return (".gpkg", ".shp")
    return ("",)


def _read_input_detail_metadata(method_idx, input_path):
    if method_idx in (0, 1):
        return _read_raster_band_metadata(input_path)
    if method_idx in (2, 3):
        return _read_vector_attribute_metadata(input_path)
    return {"choices": [], "signature": ()}


def _read_raster_band_metadata(input_path):
    import rasterio

    with rasterio.open(input_path) as raster:
        choices = []
        signature = []
        descriptions = raster.descriptions or ()
        for band_index in range(1, raster.count + 1):
            description = descriptions[band_index - 1] if band_index <= len(descriptions) else None
            label = description or f"Band {band_index}"
            dtype = raster.dtypes[band_index - 1] if band_index <= len(raster.dtypes) else ""
            choices.append((label, band_index))
            signature.append((band_index, description or "", dtype))

    if not choices:
        raise ValueError("No raster bands were found in the input.")
    return {"choices": choices, "signature": tuple(signature)}


def _read_vector_attribute_metadata(input_path):
    import geopandas as gpd

    try:
        gdf = gpd.read_file(input_path, rows=0)
    except TypeError:
        gdf = gpd.read_file(input_path).head(0)

    choices = []
    signature = []
    geometry_name = gdf.geometry.name if gdf.geometry is not None else None
    for column in gdf.columns:
        if column == geometry_name:
            continue
        dtype = str(gdf[column].dtype)
        choices.append((column, column))
        signature.append((column, dtype))

    if not choices:
        raise ValueError("No vector attributes were found in the input.")
    return {"choices": choices, "signature": tuple(signature)}


def _read_wavelength_csv(csv_path):
    values = []
    field_map = {}

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as file_obj:
        rows = [row for row in csv.reader(file_obj) if row]

    if not rows:
        raise ValueError("No valid rows in the wavelength CSV.")

    header = [cell.strip() for cell in rows[0]]
    lower_header = [cell.lower() for cell in header]
    has_header = any(
        key in lower_header
        for key in ("no", "channel", "filter", "wavelength_µm", "wavelength_um", "center_wavelength_um")
    )

    if has_header:
        for row in rows[1:]:
            item = {header[index].strip(): row[index].strip() for index in range(min(len(header), len(row)))}
            item_lower = {key.lower(): value for key, value in item.items()}
            wavelength_text = (
                item_lower.get("wavelength_µm")
                or item_lower.get("wavelength_um")
                or item_lower.get("center_wavelength_um")
                or item_lower.get("wavelength")
            )
            if wavelength_text is None:
                raise ValueError("Wavelength CSV does not contain a wavelength column.")
            wavelength = float(wavelength_text)
            values.append(wavelength)

            number = item_lower.get("no")
            if number:
                field_map[f"wl{number}"] = wavelength
            channel = item_lower.get("channel")
            if channel:
                field_map[channel] = wavelength
            filter_name = item_lower.get("filter")
            if filter_name:
                field_map[filter_name] = wavelength
        if not values:
            raise ValueError("No valid rows in the wavelength CSV.")
        return {"values": values, "field_map": field_map}

    for row in rows:
        if len(row) < 2:
            raise ValueError("Wavelength CSV row does not have enough columns.")
        field_name = row[0].strip()
        wavelength = float(row[1].strip())
        values.append(wavelength)
        if field_name:
            field_map[field_name] = wavelength

    return {"values": values, "field_map": field_map}


def _build_batch_output_path(input_path, output_dir, method_idx):
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    ext, _ = _get_output_file_spec(method_idx)
    if method_idx == 0:
        file_name = f"{base_name}_aigis_map{ext}"
    elif method_idx == 1:
        file_name = f"{base_name}_aigis_spectrum{ext}"
    elif method_idx == 2:
        file_name = f"{base_name}_aigis_map{ext}"
    elif method_idx == 3:
        file_name = f"{base_name}_aigis_spectrum{ext}"
    else:
        file_name = f"{base_name}{ext}"
    return os.path.join(output_dir, file_name)
