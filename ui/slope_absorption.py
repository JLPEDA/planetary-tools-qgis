import io
import os
import csv
import traceback
from typing import TypedDict

import geopandas as gpd
import numpy as np

try:
    import fiona
except ImportError:
    fiona = None

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QComboBox, QLineEdit, QPushButton, QCheckBox, QGroupBox,
    QRadioButton, QFileDialog, QDialogButtonBox, QMenu, QAction,
    QProgressDialog, QMessageBox
)
from qgis.core import (
    Qgis, QgsProject, QgsMessageLog, QgsVectorLayer, QgsProcessingUtils, QgsField
)
from qgis.PyQt.QtCore import QVariant

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot, QThread

from ..core.slope_calculation import calc_slope


class GeoPackageProperty(TypedDict):
    name: str
    values: np.ndarray


class CalculateWorker(QObject):
    """Worker for calculate slope in a background thread."""
    progressChanged = pyqtSignal(int, str)
    finished = pyqtSignal(QVariant)
    errorOccurred = pyqtSignal(str)
    canceled = pyqtSignal()

    def __init__(self, gpkg_path, line1_from, line1_to, line2_from, line2_to, do_normalize,
                 reference_band, field_to_wl, output_type,
                 overwrite_layer_id, output_path, keep_attrs, calculate_kink):
        super().__init__()
        self.gpkg_path = gpkg_path
        self.line1_from = line1_from
        self.line1_to = line1_to
        self.line2_from = line2_from
        self.line2_to = line2_to
        self.do_normalize = do_normalize
        self.reference_band = reference_band
        self.field_to_wl = field_to_wl
        self.output_type = output_type
        self.overwrite_layer_id = overwrite_layer_id
        self.output_path = output_path
        self.keep_attrs = keep_attrs
        self.calculate_kink = calculate_kink

        self._canceled = False

    def cancel(self):
        self._canceled = True

    @pyqtSlot()
    def run(self):
        try:
            slopes, kink_wavelengths = self.calculate_slope_polyfit(
                self.gpkg_path,
                self.line1_from,
                self.line1_to,
                self.line2_from,
                self.line2_to,
                self.do_normalize,
                self.reference_band,
                self.field_to_wl,
            )

            if self._canceled:
                self.canceled.emit()
                return

            if slopes is None:
                raise RuntimeError("Slope calculation returned None.")

            slope_attr_name = self.build_slope_attr_name(
                self.line1_from,
                self.line1_to,
                self.line2_from,
                self.line2_to,
            )

            self.finished.emit({
                "slopes": slopes,
                "kink_wavelengths": kink_wavelengths,
                "slope_attr_name": slope_attr_name,
                "kink_attr_name": "kink_wavelength",
                "output_type": self.output_type,
                "overwrite_layer_id": self.overwrite_layer_id,
                "keep_attrs": self.keep_attrs,
                "gpkg_path": self.gpkg_path,
                "output_path": self.output_path,
            })

        except Exception as e:
            self.errorOccurred.emit(str(e))

    def _format_range_token(self, value):
        return f"{value:.3f}".replace("-", "m").replace(".", "p")

    def build_slope_attr_name(self, line1_from, line1_to, line2_from, line2_to):
        tokens = [
            self._format_range_token(line1_from),
            self._format_range_token(line1_to),
        ]
        if line2_from is not None and line2_to is not None:
            tokens.extend([
                self._format_range_token(line2_from),
                self._format_range_token(line2_to),
            ])
        return f"slope_{'_'.join(tokens)}"

    def calculate_slope_polyfit(self, gpkg_path, line1_from, line1_to, line2_from, line2_to,
                                do_normalize, reference_band, field_to_wl):
        normalize_wl = field_to_wl.get(reference_band, 2.0) if do_normalize else 2.0
        slopes = calc_slope(
            gpkg_path,
            line1_from,
            line1_to,
            line2_from,
            line2_to,
            normalize=do_normalize,
            normalize_wl=normalize_wl,
            field_to_wl=field_to_wl,
            canceled=lambda: self._canceled,
        )
        if self._canceled:
            return None, None

        kink_wavelengths = None
        if self.calculate_kink:
            kink_wavelengths = self.calculate_kink_positions(
                gpkg_path,
                line1_from,
                line1_to,
                line2_from,
                line2_to,
                do_normalize,
                reference_band,
                field_to_wl,
            )
            if self._canceled:
                return None, None
        return slopes, kink_wavelengths

    def calculate_kink_positions(self, gpkg_path, line1_from, line1_to, line2_from, line2_to,
                                 do_normalize, reference_band, field_to_wl):
        gdf = self.read_file_gpd(gpkg_path)

        valid_pairs = []
        for col in gdf.columns:
            if col in field_to_wl:
                valid_pairs.append((col, field_to_wl[col]))
        valid_pairs.sort(key=lambda x: x[1])

        def get_range_pairs(start_wl, end_wl):
            lower, upper = sorted((float(start_wl), float(end_wl)))
            pairs = [(field_name, wavelength) for field_name, wavelength in valid_pairs if lower <= wavelength <= upper]
            if not pairs:
                raise ValueError(
                    f"No wavelength fields found in the selected range: {lower}-{upper}"
                )
            return pairs

        line1_pairs = get_range_pairs(line1_from, line1_to)
        line2_pairs = get_range_pairs(line2_from, line2_to)
        range_pairs = []
        seen_fields = set()
        for field_name, wavelength in line1_pairs + line2_pairs:
            if field_name in seen_fields:
                continue
            seen_fields.add(field_name)
            range_pairs.append((field_name, wavelength))

        band_fields = [rp[0] for rp in range_pairs]
        band_index = {field_name: i for i, field_name in enumerate(band_fields)}
        line1_fields = [rp[0] for rp in line1_pairs]
        line1_wl = np.array([rp[1] for rp in line1_pairs])
        line2_fields = [rp[0] for rp in line2_pairs]
        line2_wl = np.array([rp[1] for rp in line2_pairs])
        sp = gdf[band_fields].values.astype(float)

        if do_normalize:
            if reference_band not in field_to_wl:
                raise ValueError("Reference band not found in CSV mapping.")
            if reference_band not in gdf.columns:
                raise ValueError("Reference band not present in input data.")

            ref_vals = gdf[reference_band].values.astype(float)
            invalid = ref_vals == 0
            sp[~invalid] = (sp[~invalid].T / ref_vals[~invalid]).T
            sp[invalid] = np.nan

        kink_wavelengths = []
        for row in sp:
            if self._canceled:
                return None
            line1_vals = np.array([row[band_index[f]] for f in line1_fields], dtype=float)
            line2_vals = np.array([row[band_index[f]] for f in line2_fields], dtype=float)
            kink_wavelengths.append(
                self.compute_kink_wavelength(line1_wl, line1_vals, line2_wl, line2_vals)
            )

        return np.array(kink_wavelengths, dtype=float)

    def compute_kink_wavelength(self, wl1, val1, wl2, val2):
        valid1 = ~np.isnan(val1)
        valid2 = ~np.isnan(val2)
        if np.sum(valid1) < 2 or np.sum(valid2) < 2:
            return float("nan")

        wl1, val1 = wl1[valid1], val1[valid1]
        wl2, val2 = wl2[valid2], val2[valid2]

        a1, b1 = np.polyfit(wl1, val1, 1)
        a2, b2 = np.polyfit(wl2, val2, 1)

        denom = a1 - a2
        if abs(denom) < 1e-15:
            return float("nan")

        return float((b2 - b1) / denom)

    def read_file_gpd(self, filepath, engine="fiona", **kwargs):
        try:
            return gpd.read_file(filepath, engine=engine, **kwargs)
        except Exception:
            with open(filepath, "rb") as f:
                file_buffer = io.BytesIO(f.read())
            return gpd.read_file(file_buffer, engine=engine, **kwargs)


class SlopeAbsorptionDialog(QDialog):
    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("Calculate Spectral Slope")

        self.default_csv_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "core",
            "hayabusa2_nirs3_wavelengths.csv",
        )

        self.output_type = "temporary"
        self.overwrite_layer_id = None
        self.progress_dialog = None

        self._setup_ui()

    def _setup_ui(self):
        main_grid = QGridLayout(self)

        title_label = QLabel("Calculate Spectral Slope")
        title_label.setStyleSheet("font-weight: bold;")
        main_grid.addWidget(title_label, 0, 0, 1, 2, alignment=Qt.AlignLeft)

        left_layout = QGridLayout()

        left_layout.addWidget(QLabel("Input layer:"), 0, 0)
        self.input_layer_combo = QComboBox()
        left_layout.addWidget(self.input_layer_combo, 0, 1, 1, 2)

        line_group = QGroupBox("Line Fitting Ranges")
        line_layout = QGridLayout()

        line_layout.addWidget(QLabel("Line 1: From:"), 0, 0)
        self.line1_from_input = QLineEdit()
        line_layout.addWidget(self.line1_from_input, 0, 1)
        line_layout.addWidget(QLabel("To:"), 0, 2)
        self.line1_to_input = QLineEdit()
        line_layout.addWidget(self.line1_to_input, 0, 3)

        line_layout.addWidget(QLabel("Line 2 (Optional): From:"), 1, 0)
        self.line2_from_input = QLineEdit()
        self.line2_from_input.setPlaceholderText("Optional")
        line_layout.addWidget(self.line2_from_input, 1, 1)
        line_layout.addWidget(QLabel("To:"), 1, 2)
        self.line2_to_input = QLineEdit()
        self.line2_to_input.setPlaceholderText("Optional")
        line_layout.addWidget(self.line2_to_input, 1, 3)

        line_group.setLayout(line_layout)
        left_layout.addWidget(line_group, 1, 0, 1, 3)

        left_layout.addWidget(QLabel("Output:"), 2, 0)
        self.output_path_line_edit = QLineEdit("[Save to temporary file]")
        self.output_path_line_edit.setReadOnly(True)
        left_layout.addWidget(self.output_path_line_edit, 2, 1)
        self.browse_button = QPushButton("…")
        self.browse_button.setFixedWidth(30)
        left_layout.addWidget(self.browse_button, 2, 2)

        self.retain_attributes_check_box = QCheckBox("Retain input attributes in output")
        self.retain_attributes_check_box.setChecked(True)
        left_layout.addWidget(self.retain_attributes_check_box, 3, 0, 1, 3)

        main_grid.addLayout(left_layout, 1, 0, alignment=Qt.AlignTop)

        right_layout = QGridLayout()

        norm_group = QGroupBox("Spectral Normalization")
        norm_layout = QVBoxLayout()
        self.enable_normalization_check_box = QCheckBox("Enable normalization")
        self.enable_normalization_check_box.setChecked(True)
        norm_layout.addWidget(self.enable_normalization_check_box)
        self.calculate_kink_check_box = QCheckBox("Calculate kink position")
        self.calculate_kink_check_box.setChecked(False)
        norm_layout.addWidget(self.calculate_kink_check_box)

        ref_layout = QHBoxLayout()
        ref_layout.addWidget(QLabel("Reference band:"))
        self.reference_band_combo_box = QComboBox()
        ref_layout.addWidget(self.reference_band_combo_box)
        norm_layout.addLayout(ref_layout)

        norm_group.setLayout(norm_layout)
        right_layout.addWidget(norm_group, 0, 0)

        wave_group = QGroupBox("Wavelength definition")
        wave_layout = QVBoxLayout()

        self.use_default_radio_button = QRadioButton("Hayabusa2 NIRS3 (default,㎛)")
        self.use_default_radio_button.setChecked(True)
        self.use_csv_radio_button = QRadioButton("From CSV file")

        wave_layout.addWidget(self.use_default_radio_button)
        wave_layout.addWidget(self.use_csv_radio_button)

        csv_layout = QHBoxLayout()
        self.wavelength_csv_path_line_edit = QLineEdit(self.default_csv_path)
        self.wavelength_csv_path_line_edit.setEnabled(False)
        csv_layout.addWidget(self.wavelength_csv_path_line_edit)

        self.csv_browser_button = QPushButton("Browse...")
        self.csv_browser_button.setEnabled(False)
        csv_layout.addWidget(self.csv_browser_button)

        wave_layout.addLayout(csv_layout)

        wave_group.setLayout(wave_layout)
        right_layout.addWidget(wave_group, 1, 0)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.button_box.button(QDialogButtonBox.Ok).setText("Run")
        self.button_box.button(QDialogButtonBox.Cancel).setText("Close")
        right_layout.addWidget(self.button_box, 2, 0, alignment=Qt.AlignBottom | Qt.AlignRight)

        main_grid.addLayout(right_layout, 1, 1, alignment=Qt.AlignTop)

        for layer in QgsProject.instance().mapLayers().values():
            if isinstance(layer, QgsVectorLayer) and layer.isValid():
                self.input_layer_combo.addItem(layer.name(), layer.id())

        self.input_layer_combo.currentIndexChanged.connect(self.populate_fields)
        self.browse_button.clicked.connect(self.show_output_menu)
        self.csv_browser_button.clicked.connect(self.browse_wavelength_csv)
        self.enable_normalization_check_box.stateChanged.connect(self.on_normalization_toggled)
        self.use_default_radio_button.toggled.connect(self.on_wavelength_source_changed)
        self.use_csv_radio_button.toggled.connect(self.on_wavelength_source_changed)
        self.button_box.rejected.connect(self.close)
        self.button_box.accepted.connect(self._run)

        self.populate_fields()

    def populate_fields(self):
        self.reference_band_combo_box.clear()

        layer_id = self.input_layer_combo.currentData()
        if not layer_id:
            return

        layer = QgsProject.instance().mapLayer(layer_id)
        if not layer:
            return

        if not (isinstance(layer, QgsVectorLayer) and layer.isValid()):
            return

        fields = layer.fields()
        for field in fields:
            fname = field.name()
            self.reference_band_combo_box.addItem(fname)

        if not self.line1_from_input.text().strip():
            self.line1_from_input.setText("1.24889017862")
        if not self.line1_to_input.text().strip():
            self.line1_to_input.setText("1.965059792")

    def show_output_menu(self):
        menu = QMenu(self)

        action_temp = QAction("Save to temporary file", self)
        action_temp.triggered.connect(self.set_temporary_file_output)
        menu.addAction(action_temp)

        action_file = QAction("Save to file", self)
        action_file.triggered.connect(self.choose_output_file)
        menu.addAction(action_file)

        overwrite_menu = QMenu("Overwrite existing layer", self)

        for lyr in QgsProject.instance().mapLayers().values():
            if isinstance(lyr, QgsVectorLayer) and lyr.isValid():
                uri = lyr.dataProvider().dataSourceUri().lower()
                if "gpkg" in uri:
                    act = overwrite_menu.addAction(lyr.name())
                    act.triggered.connect(lambda checked, layer=lyr: self.set_overwrite_layer(layer))

        menu.addMenu(overwrite_menu)
        menu.exec_(self.browse_button.mapToGlobal(self.browse_button.rect().bottomLeft()))

    def set_temporary_file_output(self):
        self.output_type = "temporary"
        self.overwrite_layer_id = None
        self.output_path_line_edit.setText("[Save to temporary file]")

    def choose_output_file(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Select Output File", "", "*.gpkg"
        )
        if filename:
            self.output_type = "file"
            self.overwrite_layer_id = None
            self.output_path_line_edit.setText(filename)

    def set_overwrite_layer(self, layer):
        self.output_type = "overwrite"
        self.overwrite_layer_id = layer.id()
        self.output_path_line_edit.setText(f"Layer: {layer.name()}")

    def browse_wavelength_csv(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select Wavelength CSV", "", "*.csv"
        )
        if filename:
            self.wavelength_csv_path_line_edit.setText(filename)

    def on_normalization_toggled(self, state):
        self.reference_band_combo_box.setEnabled(state == Qt.Checked)

    def on_wavelength_source_changed(self):
        if self.use_default_radio_button.isChecked():
            self.wavelength_csv_path_line_edit.setText(self.default_csv_path)
            self.wavelength_csv_path_line_edit.setEnabled(False)
            self.csv_browser_button.setEnabled(False)
        else:
            self.wavelength_csv_path_line_edit.setEnabled(True)
            self.csv_browser_button.setEnabled(True)

    def _run(self):
        self.progress_dialog = None
        try:
            layer_id = self.input_layer_combo.currentData()
            if not layer_id:
                raise ValueError("No input layer selected.")

            input_layer = QgsProject.instance().mapLayer(layer_id)
            if not input_layer:
                raise ValueError(
                    "The selected input layer is either no longer available in the project or invalid."
                )

            if not (isinstance(input_layer, QgsVectorLayer) and input_layer.isValid()):
                raise ValueError(
                    "The selected input layer is either no longer available in the project or invalid."
                )

            line1_from, line1_to = self._parse_required_range(
                self.line1_from_input.text(),
                self.line1_to_input.text(),
                "Line 1",
            )
            line2_from, line2_to = self._parse_optional_range(
                self.line2_from_input.text(),
                self.line2_to_input.text(),
                "Line 2",
            )
            if self.calculate_kink_check_box.isChecked() and (line2_from is None or line2_to is None):
                raise ValueError("Line 2 range is required when calculating kink position.")

            output_type = self.output_type
            overwrite_layer_id = self.overwrite_layer_id

            output_path = self.output_path_line_edit.text()
            if not output_path:
                raise ValueError("No output path specified.")

            do_normalize = self.enable_normalization_check_box.isChecked()
            reference_band = self.reference_band_combo_box.currentText() if do_normalize else None

            keep_attrs = self.retain_attributes_check_box.isChecked()
            calculate_kink = self.calculate_kink_check_box.isChecked()

            csv_path = (
                self.default_csv_path
                if self.use_default_radio_button.isChecked()
                else self.wavelength_csv_path_line_edit.text()
            )

            if not csv_path:
                raise ValueError("CSV file path is empty.")
            if not os.path.exists(csv_path):
                raise ValueError(f"CSV file not found: {csv_path}")

            QgsMessageLog.logMessage(f"Input Layer: {input_layer.name()}", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(
                f"Line 1 Range: {line1_from}-{line1_to}",
                "JAXA QGIS Plugin",
                Qgis.Info,
            )
            if line2_from is not None and line2_to is not None:
                QgsMessageLog.logMessage(
                    f"Line 2 Range: {line2_from}-{line2_to}",
                    "JAXA QGIS Plugin",
                    Qgis.Info,
                )
            else:
                QgsMessageLog.logMessage("Line 2 Range: not specified", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(f"Output Type: {output_type}", "JAXA QGIS Plugin", Qgis.Info)
            if output_type == "file":
                QgsMessageLog.logMessage(f"Output Path: {output_path}", "JAXA QGIS Plugin", Qgis.Info)
            elif output_type == "overwrite":
                QgsMessageLog.logMessage(f"Overwrite Layer ID: {overwrite_layer_id}", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(f"Normalize: {'Yes' if do_normalize else 'No'}", "JAXA QGIS Plugin", Qgis.Info)
            if do_normalize:
                QgsMessageLog.logMessage(f"Reference Band: {reference_band}", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(f"Retain Attributes: {'Yes' if keep_attrs else 'No'}", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(f"Calculate Kink: {'Yes' if calculate_kink else 'No'}", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(f"CSV Path: {csv_path}", "JAXA QGIS Plugin", Qgis.Info)

            self.progress_dialog = QProgressDialog("Calculating slope...", "Cancel", 0, 0, self.iface.mainWindow())
            self.progress_dialog.setWindowModality(Qt.WindowModal)
            self.progress_dialog.setWindowTitle("Processing")

            gpkg_path = self.get_data_source_path(input_layer)
            field_to_wl = self.load_field_wavelength_csv(csv_path)

            self.worker = CalculateWorker(
                gpkg_path,
                line1_from,
                line1_to,
                line2_from,
                line2_to,
                do_normalize,
                reference_band,
                field_to_wl,
                output_type,
                overwrite_layer_id,
                output_path,
                keep_attrs,
                calculate_kink,
            )

            self.thread = QThread(parent=self.iface.mainWindow())
            self.worker.moveToThread(self.thread)

            self.worker.progressChanged.connect(self.on_worker_progress_changed)
            self.worker.finished.connect(self.on_worker_finished)
            self.worker.errorOccurred.connect(self.on_worker_error)
            self.worker.canceled.connect(self.on_worker_canceled)

            self.progress_dialog.canceled.connect(self.on_progress_dialog_cancel_pressed)
            self.thread.started.connect(self.worker.run)

            self.thread.start()
            self.progress_dialog.show()

        except Exception as e:
            if self.progress_dialog:
                self.progress_dialog.close()

            stack_info = traceback.format_exc()
            QgsMessageLog.logMessage(stack_info, "JAXA QGIS Plugin", Qgis.Critical)
            QMessageBox.critical(
                self,
                "Error in Slope Calculation",
                f"An error occurred:\n\n{e}\n\nSee QGIS log for details.",
            )

    def get_data_source_path(self, layer):
        provider = layer.dataProvider()
        uri = provider.dataSourceUri()
        if "|" in uri:
            uri = uri.split("|")[0]
        return uri

    def load_field_wavelength_csv(self, csv_path):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        field_map = {}
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 2:
                    raise ValueError("Wavelength CSV row does not have enough columns (expected 2).")
                fname = row[0].strip()
                try:
                    wv = float(row[1].strip())
                except ValueError:
                    raise ValueError(f"Invalid wavelength value in row: {row}")
                field_map[fname] = wv

        if not field_map:
            raise ValueError("No valid rows in the CSV.")
        return field_map

    def _parse_required_range(self, from_text, to_text, label):
        if not from_text.strip() or not to_text.strip():
            raise ValueError(f"{label} range is required.")
        try:
            return float(from_text.strip()), float(to_text.strip())
        except ValueError:
            raise ValueError(f"{label} range must be numeric.")

    def _parse_optional_range(self, from_text, to_text, label):
        has_from = bool(from_text.strip())
        has_to = bool(to_text.strip())
        if not has_from and not has_to:
            return None, None
        if has_from != has_to:
            raise ValueError(f"{label} range must include both From and To.")
        try:
            return float(from_text.strip()), float(to_text.strip())
        except ValueError:
            raise ValueError(f"{label} range must be numeric.")

    def overwrite_existing_layer(
        self,
        overwrite_layer_id: str,
        properties: list[GeoPackageProperty],
        keep_attrs: bool,
    ) -> None:
        layer = QgsProject.instance().mapLayer(overwrite_layer_id)
        if layer is None:
            QgsMessageLog.logMessage(
                f"Layer with ID '{overwrite_layer_id}' not found.",
                "JAXA QGIS Plugin",
                level=Qgis.Warning,
            )
            return

        if layer.isEditable():
            if not layer.commitChanges():
                QgsMessageLog.logMessage(
                    "Could not commit current edits before modifying fields.",
                    "JAXA QGIS Plugin",
                    level=Qgis.Warning,
                )
                return

        if not keep_attrs:
            field_indices = [i for i in range(len(layer.fields())) if i != 0]
            if field_indices:
                if not layer.dataProvider().deleteAttributes(field_indices):
                    QgsMessageLog.logMessage(
                        "Failed to delete existing attributes.",
                        "JAXA QGIS Plugin",
                        level=Qgis.Warning,
                    )
            layer.updateFields()

        existing_field_names = [field.name() for field in layer.fields()]
        new_fields = []
        for prop in properties:
            if prop["name"] not in existing_field_names:
                np_dtype = prop["values"].dtype
                if np.issubdtype(np_dtype, np.integer):
                    qvariant_type = QVariant.Int
                elif np.issubdtype(np_dtype, np.floating):
                    qvariant_type = QVariant.Double
                else:
                    qvariant_type = QVariant.String
                new_field = QgsField(prop["name"], qvariant_type)
                new_fields.append(new_field)
        if new_fields:
            if not layer.dataProvider().addAttributes(new_fields):
                QgsMessageLog.logMessage(
                    "Failed to add new attributes.",
                    "JAXA QGIS Plugin",
                    level=Qgis.Warning,
                )
            layer.updateFields()

        if not layer.isEditable():
            layer.startEditing()

        features = list(layer.getFeatures())
        num_features = len(features)

        valid_properties = []
        for prop in properties:
            if len(prop["values"]) != num_features:
                QgsMessageLog.logMessage(
                    f"Length of values for attribute '{prop['name']}' ({len(prop['values'])}) "
                    f"does not match number of features ({num_features}). Skipping this property.",
                    "JAXA QGIS Plugin",
                    level=Qgis.Warning,
                )
            else:
                valid_properties.append(prop)

        for i, feature in enumerate(features):
            for prop in valid_properties:
                feature[prop["name"]] = prop["values"][i]
            layer.updateFeature(feature)

        if not layer.commitChanges():
            QgsMessageLog.logMessage(
                "Failed to commit changes to the layer.",
                "JAXA QGIS Plugin",
                level=Qgis.Info,
            )
        else:
            QgsMessageLog.logMessage(
                "Successfully overwrote layer attributes.",
                "JAXA QGIS Plugin",
                level=Qgis.Info,
            )

    def save_output_layer(
        self,
        input_gpkg,
        slopes,
        output_gpkg,
        slope_attr_name,
        keep_attrs,
        kink_wavelengths=None,
        kink_attr_name="kink_wavelength",
    ):
        if output_gpkg == "[Save to temporary file]":
            output_gpkg = QgsProcessingUtils.generateTempFilename("spectral_slope.gpkg")

        QgsMessageLog.logMessage(f"Output Gpkg path: {output_gpkg}", "JAXA QGIS Plugin", Qgis.Info)

        gdf = self.read_file_gpd(input_gpkg)
        if gdf.crs is None:
            raise ValueError("Input layer CRS is missing or unknown.")

        if keep_attrs:
            out_gdf = gdf.copy()
        else:
            out_gdf = gdf[["geometry"]].copy()
        out_gdf[slope_attr_name] = slopes
        if kink_wavelengths is not None:
            out_gdf[kink_attr_name] = kink_wavelengths

        out_gdf = out_gdf.set_crs(gdf.crs, allow_override=True)

        if fiona is not None:
            with fiona.Env(OSR_WKT_FORMAT="WKT2_2018"):
                out_gdf.to_file(output_gpkg, driver="GPKG", engine="fiona")
        else:
            out_gdf.to_file(output_gpkg, driver="GPKG")

        return output_gpkg

    def read_file_gpd(self, filepath, engine="fiona", **kwargs):
        try:
            return gpd.read_file(filepath, engine=engine, **kwargs)
        except Exception:
            with open(filepath, "rb") as f:
                file_buffer = io.BytesIO(f.read())
            return gpd.read_file(file_buffer, engine=engine, **kwargs)

    def on_worker_progress_changed(self, value, text):
        self.progress_dialog.setValue(value)
        self.progress_dialog.setLabelText(text)

    def on_worker_finished(self, values):
        self.thread.quit()
        self.thread.wait()

        slopes = values["slopes"]
        kink_wavelengths = values["kink_wavelengths"]
        slope_attr_name = values["slope_attr_name"]
        kink_attr_name = values["kink_attr_name"]
        output_type = values["output_type"]
        overwrite_layer_id = values["overwrite_layer_id"]
        keep_attrs = values["keep_attrs"]
        gpkg_path = values["gpkg_path"]
        output_path = values["output_path"]

        try:
            if output_type == "overwrite":
                layer = QgsProject.instance().mapLayer(overwrite_layer_id)
                if not layer:
                    raise RuntimeError(f"The layer with ID '{overwrite_layer_id}' is no longer available.")

                new_properties = [{"name": slope_attr_name, "values": slopes}]
                if kink_wavelengths is not None:
                    new_properties.append({"name": kink_attr_name, "values": kink_wavelengths})
                self.overwrite_existing_layer(overwrite_layer_id, new_properties, keep_attrs)
            else:
                exported_path = self.save_output_layer(
                    gpkg_path,
                    slopes,
                    output_path,
                    slope_attr_name,
                    keep_attrs,
                    kink_wavelengths,
                    kink_attr_name,
                )

                if os.path.exists(exported_path):
                    vlayer = QgsVectorLayer(exported_path, os.path.basename(exported_path), "ogr")
                    if not vlayer.isValid():
                        raise RuntimeError("Failed to load exported output layer.")

                    QgsProject.instance().addMapLayer(vlayer)

            self.progress_dialog.close()

            QMessageBox.information(
                None,
                "Calculation Complete",
                "Spectral slope calculation finished successfully!",
            )
        except Exception as e:
            if self.progress_dialog:
                self.progress_dialog.close()

            stack_info = traceback.format_exc()
            QgsMessageLog.logMessage(stack_info, "JAXA QGIS Plugin", Qgis.Critical)
            QMessageBox.critical(
                None,
                "Error in Slope Calculation",
                f"An error occurred:\n\n{e}\n\nSee QGIS log for details.",
            )

    def on_worker_error(self, error_msg):
        self.progress_dialog.close()
        self.thread.quit()
        self.thread.wait()
        QMessageBox.warning(None, "Output Error", f"Failed to process: {error_msg}")

    def on_worker_canceled(self):
        self.progress_dialog.close()
        self.thread.quit()
        self.thread.wait()

    def on_progress_dialog_cancel_pressed(self):
        QgsMessageLog.logMessage("Received CANCELED. Aborting...", "JAXA QGIS Plugin", Qgis.Info)
        self.worker.cancel()
