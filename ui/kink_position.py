"""Kink Position Calculation Dialog - Feature 10: Find kink position in spectral data."""

import os
import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QComboBox, QPushButton, QGroupBox, QMessageBox,
    QFileDialog, QLineEdit, QRadioButton, QButtonGroup
)
from PyQt5.QtCore import Qt, QVariant
from qgis.core import (
    QgsMapLayerProxyModel, QgsVectorLayer, QgsProject,
    QgsField, QgsVectorFileWriter
)
from qgis.gui import QgsMapLayerComboBox, QgsFileWidget


# Default Hayabusa2 NIRS3 wavelengths
_NIRS3_BAND_NUMBERS = np.arange(128) + 1
NIRS3_WAVELENGTHS = (1230.33 + 18.5651 * _NIRS3_BAND_NUMBERS - 0.00492138 * _NIRS3_BAND_NUMBERS**2) / 1e3


def _parse_wavelengths_csv(path):
    """Read wavelength values from a CSV file."""
    wls = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                wls.append(float(line.split(',')[0]))
            except ValueError:
                continue
    return np.array(wls)


def compute_kink_position(wl1, val1, wl2, val2):
    """Compute kink position as intersection of two linear fits.

    Parameters
    ----------
    wl1, val1 : arrays
        Wavelength and I/F values for the first line region.
    wl2, val2 : arrays
        Wavelength and I/F values for the second line region.

    Returns
    -------
    kink_wl : float or None
        Wavelength of the intersection (kink position).
    kink_val : float or None
        I/F value at the kink position.
    coeffs1 : tuple
        (slope, intercept) of line 1.
    coeffs2 : tuple
        (slope, intercept) of line 2.
    """
    coeffs1 = np.polyfit(wl1, val1, 1)
    coeffs2 = np.polyfit(wl2, val2, 1)

    a1, b1 = coeffs1
    a2, b2 = coeffs2

    if a1 == a2:
        return None, None, coeffs1, coeffs2

    kink_wl = (b2 - b1) / (a1 - a2)
    kink_val = a1 * kink_wl + b1

    return kink_wl, kink_val, coeffs1, coeffs2


class KinkPositionDialog(QDialog):
    """Dialog for computing kink position from spectral data."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("Kink Position Calculation")
        self.setMinimumSize(500, 550)
        self._setup_ui()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)

        title = QLabel("Kink Position Calculation")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        main_layout.addWidget(title)

        # --- Input ---
        input_group = QGroupBox("Input Data")
        input_form = QFormLayout()

        # Source selection: layer or file
        self.rb_layer = QRadioButton("From Layer")
        self.rb_file = QRadioButton("From File")
        self.rb_layer.setChecked(True)
        self.bg_source = QButtonGroup()
        self.bg_source.addButton(self.rb_layer)
        self.bg_source.addButton(self.rb_file)
        self.rb_layer.toggled.connect(self._toggle_source)

        source_layout = QHBoxLayout()
        source_layout.addWidget(self.rb_layer)
        source_layout.addWidget(self.rb_file)
        input_form.addRow("Source:", source_layout)

        self.cmb_layer = QgsMapLayerComboBox()
        self.cmb_layer.setFilters(QgsMapLayerProxyModel.VectorLayer)
        input_form.addRow("Layer:", self.cmb_layer)

        self.fw_input = QgsFileWidget()
        self.fw_input.setFilter("GeoPackage (*.gpkg);;All Files (*)")
        self.fw_input.setVisible(False)
        input_form.addRow("File:", self.fw_input)

        input_group.setLayout(input_form)
        main_layout.addWidget(input_group)

        # --- Line ranges ---
        line_group = QGroupBox("Line Fitting Ranges")
        line_form = QFormLayout()

        line1_layout = QHBoxLayout()
        self.le_line1_from = QLineEdit("wl1")
        self.le_line1_to = QLineEdit("wl40")
        line1_layout.addWidget(QLabel("From:"))
        line1_layout.addWidget(self.le_line1_from)
        line1_layout.addWidget(QLabel("To:"))
        line1_layout.addWidget(self.le_line1_to)
        line_form.addRow("Line 1:", line1_layout)

        line2_layout = QHBoxLayout()
        self.le_line2_from = QLineEdit("wl50")
        self.le_line2_to = QLineEdit("wl128")
        line2_layout.addWidget(QLabel("From:"))
        line2_layout.addWidget(self.le_line2_from)
        line2_layout.addWidget(QLabel("To:"))
        line2_layout.addWidget(self.le_line2_to)
        line_form.addRow("Line 2:", line2_layout)

        line_group.setLayout(line_form)
        main_layout.addWidget(line_group)

        # --- Wavelength definition ---
        wl_group = QGroupBox("Wavelength Definition")
        wl_layout = QVBoxLayout()
        self.rb_nirs3 = QRadioButton("Hayabusa2 NIRS3 (default,㎛)")
        self.rb_csv_wl = QRadioButton("From CSV file")
        self.rb_nirs3.setChecked(True)
        wl_layout.addWidget(self.rb_nirs3)

        csv_layout = QHBoxLayout()
        csv_layout.addWidget(self.rb_csv_wl)
        self.fw_wl_csv = QgsFileWidget()
        self.fw_wl_csv.setFilter("CSV Files (*.csv)")
        csv_layout.addWidget(self.fw_wl_csv)
        wl_layout.addLayout(csv_layout)

        wl_group.setLayout(wl_layout)
        main_layout.addWidget(wl_group)

        # --- Output ---
        out_group = QGroupBox("Output")
        out_form = QFormLayout()
        self.fw_output = QgsFileWidget()
        self.fw_output.setStorageMode(QgsFileWidget.SaveFile)
        self.fw_output.setFilter("GeoPackage (*.gpkg);;All Files (*)")
        out_form.addRow("Output:", self.fw_output)
        out_group.setLayout(out_form)
        main_layout.addWidget(out_group)

        # --- Buttons ---
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        self.btn_run = QPushButton("RUN")
        self.btn_run.clicked.connect(self._run)
        btn_layout.addWidget(self.btn_run)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        btn_layout.addWidget(self.btn_close)
        main_layout.addLayout(btn_layout)

    # ------------------------------------------------------------------
    def _toggle_source(self, checked):
        self.cmb_layer.setVisible(self.rb_layer.isChecked())
        self.fw_input.setVisible(self.rb_file.isChecked())

    def _get_layer(self):
        if self.rb_layer.isChecked():
            return self.cmb_layer.currentLayer()
        else:
            path = self.fw_input.filePath()
            if not path:
                return None
            name = os.path.splitext(os.path.basename(path))[0]
            layer = QgsVectorLayer(path, name, "ogr")
            if layer.isValid():
                QgsProject.instance().addMapLayer(layer)
                return layer
            return None

    def _get_wl_fields(self, layer):
        wl_fields = []
        for field in layer.fields():
            name = field.name().lower()
            if name.startswith("wl") and name[2:].isdigit():
                wl_fields.append(field.name())
        wl_fields.sort(key=lambda fn: int(fn.lower().replace("wl", "")))
        return wl_fields

    def _get_wavelengths(self):
        if self.rb_csv_wl.isChecked():
            csv_path = self.fw_wl_csv.filePath()
            if csv_path and os.path.exists(csv_path):
                return _parse_wavelengths_csv(csv_path)
        return NIRS3_WAVELENGTHS.copy()

    def _field_to_index(self, field_name):
        """Convert field name like 'wl20' to index."""
        if field_name.lower().startswith("wl"):
            try:
                return int(field_name[2:]) - 1  # 0-based
            except ValueError:
                pass
        return -1

    # ------------------------------------------------------------------
    def _run(self):
        layer = self._get_layer()
        if not layer or not isinstance(layer, QgsVectorLayer):
            QMessageBox.warning(self, "Warning", "Please select a valid input layer or file.")
            return

        try:
            self._process(layer)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _process(self, layer):
        wl_fields = self._get_wl_fields(layer)
        if not wl_fields:
            raise ValueError("No wavelength fields (wlN) found in the layer.")

        wavelengths = self._get_wavelengths()
        n_wl = min(len(wavelengths), len(wl_fields))
        wavelengths = wavelengths[:n_wl]
        wl_fields = wl_fields[:n_wl]

        # Parse line ranges
        l1_from = self._field_to_index(self.le_line1_from.text().strip())
        l1_to = self._field_to_index(self.le_line1_to.text().strip())
        l2_from = self._field_to_index(self.le_line2_from.text().strip())
        l2_to = self._field_to_index(self.le_line2_to.text().strip())

        # Clamp
        l1_from = max(0, min(l1_from, n_wl - 1))
        l1_to = max(0, min(l1_to, n_wl - 1))
        l2_from = max(0, min(l2_from, n_wl - 1))
        l2_to = max(0, min(l2_to, n_wl - 1))

        if l1_from > l1_to or l2_from > l2_to:
            raise ValueError("Invalid line ranges. 'From' must be <= 'To'.")

        # Add output fields
        layer.startEditing()
        kink_wl_field = "kink_wavelength"
        kink_val_field = "kink_value"

        for fname in [kink_wl_field, kink_val_field]:
            if layer.fields().indexOf(fname) < 0:
                layer.addAttribute(QgsField(fname, QVariant.Double))
        layer.updateFields()

        kink_wl_idx = layer.fields().indexOf(kink_wl_field)
        kink_val_idx = layer.fields().indexOf(kink_val_field)

        processed = 0
        for feat in layer.getFeatures():
            # Read spectrum
            values = []
            for fn in wl_fields:
                try:
                    values.append(float(feat[fn]))
                except (TypeError, ValueError):
                    values.append(float('nan'))
            values = np.array(values)

            # Extract line regions
            wl1_region = wavelengths[l1_from:l1_to+1]
            val1_region = values[l1_from:l1_to+1]
            wl2_region = wavelengths[l2_from:l2_to+1]
            val2_region = values[l2_from:l2_to+1]

            kink_wl, kink_val, _, _ = compute_kink_position(
                wl1_region, val1_region, wl2_region, val2_region
            )

            if kink_wl is not None:
                layer.changeAttributeValue(feat.id(), kink_wl_idx, float(kink_wl))
                layer.changeAttributeValue(feat.id(), kink_val_idx, float(kink_val))
                processed += 1

        layer.commitChanges()

        # Save to output file if specified
        output_path = self.fw_output.filePath()
        if output_path:
            QgsVectorFileWriter.writeAsVectorFormat(
                layer, output_path, "utf-8",
                layer.crs(), "GPKG"
            )

        QMessageBox.information(
            self, "Success",
            f"Kink position calculated for {processed} features.\n"
            f"Results stored in attributes: {kink_wl_field}, {kink_val_field}"
        )
