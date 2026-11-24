import os
import csv
import traceback
import sqlite3
import tempfile
from typing import TypedDict

import geopandas as gpd
import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_extension_array_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_string_dtype,
)

try:
    import fiona
    FIONA_AVAILABLE = True
except ImportError:
    FIONA_AVAILABLE = False

from qgis.PyQt.QtCore import Qt, QCoreApplication
from qgis.PyQt.QtWidgets import (
    QAction, QCheckBox, QDialog, QDialogButtonBox, QFileDialog,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMenu,
    QMessageBox, QPushButton, QProgressDialog, QRadioButton, QTabWidget,
    QVBoxLayout, QWidget,
)
from qgis.core import (
    Qgis, QgsField, QgsMapLayerProxyModel, QgsMessageLog, QgsProcessingUtils,
    QgsProject, QgsVectorLayer,
)
from qgis.PyQt.QtCore import QVariant
from qgis.gui import QgsMapLayerComboBox

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot, QThread

from ..core.spectral_calculations import (
    calculate_absorption_features,
    calculate_kink_positions,
    calculate_slope_polyfit,
    read_file_gpd,
    SpectralCalculationCanceled,
    check_spectral_canceled,
)
from ..utils.install_dialog import InstallDialog, getIsInstallLib


class GeoPackageProperty(TypedDict):
    name: str
    values: np.ndarray


def _spectral_output_basename(mode):
    if mode == "absorption":
        return "spectral_absorption.gpkg"
    if mode == "kink":
        return "spectral_kink.gpkg"
    return "spectral_slope.gpkg"


def _spectral_output_suffix(mode):
    if mode == "absorption":
        return "spectral_absorption"
    if mode == "kink":
        return "spectral_kink"
    return "spectral_slope"


def _resolve_spectral_output_path(mode, input_path, output_path, output_type):
    if output_type == "temporary" or output_path == "[Save to Temporary File]":
        return QgsProcessingUtils.generateTempFilename(_spectral_output_basename(mode))
    if output_type == "folder":
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        return os.path.join(output_path, f"{base_name}_{_spectral_output_suffix(mode)}.gpkg")
    return output_path


def export_spectral_output(input_df, properties, input_path, output_path, keep_attrs, output_type, mode,
                           canceled=None):
    check_spectral_canceled(canceled)
    output_gpkg = _resolve_spectral_output_path(mode, input_path, output_path, output_type)
    QgsMessageLog.logMessage(f"Output Gpkg path: {output_gpkg}", "JAXA QGIS Plugin", Qgis.Info)
    geometry_column = _geometry_column_name(input_df)
    if geometry_column is not None:
        if input_df.crs is None:
            raise ValueError("Input layer CRS is missing or unknown.")
        out_df = input_df.copy() if keep_attrs else input_df[[geometry_column]].copy()
    else:
        out_df = input_df.copy() if keep_attrs else pd.DataFrame(index=input_df.index)
    for prop in properties:
        check_spectral_canceled(canceled)
        out_df[prop["name"]] = prop["values"]
    if geometry_column is not None:
        out_df = _prepare_gdf_for_file_export(out_df.set_crs(input_df.crs, allow_override=True))
    else:
        out_df = _prepare_dataframe_for_table_export(out_df)

    # Publish only complete files; cancellation leaves the previous output intact.
    output_dir = os.path.dirname(os.path.abspath(output_gpkg))
    with tempfile.TemporaryDirectory(prefix=".spectral-", dir=output_dir) as staging_dir:
        staged_path = os.path.join(staging_dir, os.path.basename(output_gpkg))
        if os.path.isfile(output_gpkg):
            source = sqlite3.connect(output_gpkg)
            destination = sqlite3.connect(staged_path)
            try:
                source.backup(destination, pages=256,
                              progress=lambda *_: check_spectral_canceled(canceled))
            finally:
                destination.close()
                source.close()
        check_spectral_canceled(canceled)
        if geometry_column is not None:
            _write_spectral_vector(out_df, staged_path, canceled)
        else:
            _write_table_to_gpkg(out_df, staged_path, canceled)
        check_spectral_canceled(canceled)
        os.replace(staged_path, output_gpkg)
    return output_gpkg


def _write_spectral_vector(gdf, output_gpkg, canceled):
    layer_name = os.path.splitext(os.path.basename(output_gpkg))[0]
    options = {"layer": layer_name, "driver": "GPKG", "index": False}
    if FIONA_AVAILABLE:
        from geopandas.io.file import infer_schema
        options.update(engine="fiona", schema=infer_schema(gdf))
    for start in range(0, max(1, len(gdf)), 256):
        check_spectral_canceled(canceled)
        chunk = gdf.iloc[start:start + 256]
        write_mode = "w" if start == 0 else "a"
        if FIONA_AVAILABLE:
            with fiona.Env(OSR_WKT_FORMAT="WKT2_2018"):
                chunk.to_file(output_gpkg, mode=write_mode, **options)
        else:
            chunk.to_file(output_gpkg, mode=write_mode, **options)
        check_spectral_canceled(canceled)


def _apply_property_suffix(properties, suffix):
    suffix = suffix.strip().lstrip("_")
    if not suffix:
        return properties
    return [
        {
            "name": f"{prop['name']}_{suffix}",
            "values": prop["values"],
        }
        for prop in properties
    ]


def _geometry_column_name(df):
    if not isinstance(df, gpd.GeoDataFrame):
        return None
    try:
        geometry_column = df.geometry.name
    except (AttributeError, ValueError):
        return None
    if geometry_column not in df.columns:
        return None
    return geometry_column


def _prepare_gdf_for_file_export(gdf):
    export_gdf = gdf.copy()
    geometry_column = export_gdf.geometry.name
    for column in export_gdf.columns:
        if column == geometry_column:
            continue

        series = export_gdf[column]
        dtype = series.dtype
        if not is_extension_array_dtype(dtype):
            continue

        if is_string_dtype(dtype):
            export_gdf[column] = series.astype(object).where(series.notna(), None)
        elif is_integer_dtype(dtype):
            if series.isna().any():
                export_gdf[column] = series.astype("float64")
            else:
                export_gdf[column] = series.astype("int64")
        elif is_float_dtype(dtype):
            export_gdf[column] = series.astype("float64")
        elif is_bool_dtype(dtype):
            if series.isna().any():
                export_gdf[column] = series.astype(object).where(series.notna(), None)
            else:
                export_gdf[column] = series.astype(bool)
        else:
            export_gdf[column] = series.astype(object).where(series.notna(), None)

    return export_gdf


def _prepare_dataframe_for_table_export(df):
    export_df = df.copy()
    for column in export_df.columns:
        series = export_df[column]
        dtype = series.dtype
        if not is_extension_array_dtype(dtype):
            continue

        if is_string_dtype(dtype):
            export_df[column] = series.astype(object).where(series.notna(), None)
        elif is_integer_dtype(dtype):
            if series.isna().any():
                export_df[column] = series.astype("float64")
            else:
                export_df[column] = series.astype("int64")
        elif is_float_dtype(dtype):
            export_df[column] = series.astype("float64")
        elif is_bool_dtype(dtype):
            if series.isna().any():
                export_df[column] = series.astype(object).where(series.notna(), None)
            else:
                export_df[column] = series.astype(bool)
        else:
            export_df[column] = series.astype(object).where(series.notna(), None)

    return export_df


def _write_table_to_gpkg(df, output_gpkg, canceled=None):
    if not FIONA_AVAILABLE:
        raise RuntimeError("Fiona is required to write CSV/FITS results to GeoPackage.")

    layer_name = os.path.splitext(os.path.basename(output_gpkg))[0]
    schema = {
        "geometry": "None",
        "properties": {
            column: _fiona_property_type(df[column])
            for column in df.columns
        },
    }

    with fiona.Env(OSR_WKT_FORMAT="WKT2_2018"):
        with fiona.open(output_gpkg, "w", driver="GPKG", layer=layer_name, schema=schema) as collection:
            for _, row in df.iterrows():
                check_spectral_canceled(canceled)
                collection.write({
                    "geometry": None,
                    "properties": {
                        column: _table_record_value(row[column])
                        for column in df.columns
                    },
                })


def _fiona_property_type(series):
    dtype = series.dtype
    if is_integer_dtype(dtype):
        return "int"
    if is_float_dtype(dtype):
        return "float"
    if is_bool_dtype(dtype):
        return "int"
    return "str"


def _table_record_value(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple, np.ndarray)):
        return str(value)
    return value


class CalculateWorker(QObject):
    progressChanged = pyqtSignal(int, str)
    finished = pyqtSignal(QVariant)
    errorOccurred = pyqtSignal(str)
    canceled = pyqtSignal()

    def __init__(
        self,
        mode,
        gpkg_paths,
        lower_field,
        upper_field,
        range2_lower_field,
        range2_upper_field,
        target_from,
        target_to,
        use_fixed_position,
        polynomial_degree,
        use_mask,
        mask_wavelength,
        mask_threshold,
        do_normalize,
        reference_band,
        field_to_wl,
        output_type,
        overwrite_layer_id,
        output_path,
        keep_attrs,
        additional_suffix,
    ):
        super().__init__()
        self.mode = mode
        self.gpkg_paths = gpkg_paths
        self.lower_field = lower_field
        self.upper_field = upper_field
        self.range2_lower_field = range2_lower_field
        self.range2_upper_field = range2_upper_field
        self.target_from = target_from
        self.target_to = target_to
        self.use_fixed_position = use_fixed_position
        self.polynomial_degree = polynomial_degree
        self.use_mask = use_mask
        self.mask_wavelength = mask_wavelength
        self.mask_threshold = mask_threshold
        self.do_normalize = do_normalize
        self.reference_band = reference_band
        self.field_to_wl = field_to_wl
        self.output_type = output_type
        self.overwrite_layer_id = overwrite_layer_id
        self.output_path = output_path
        self.keep_attrs = keep_attrs
        self.additional_suffix = additional_suffix
        self._canceled = False

    def cancel(self):
        self._canceled = True

    @pyqtSlot()
    def run(self):
        try:
            results = []
            exported_paths = [] if self.output_type != "overwrite" else None
            total = len(self.gpkg_paths)
            for index, gpkg_path in enumerate(self.gpkg_paths, start=1):
                check_spectral_canceled(lambda: self._canceled)
                if self.mode == "absorption":
                    progress_text = "Calculating absorption..."
                elif self.mode == "kink":
                    progress_text = "Calculating kink..."
                else:
                    progress_text = "Calculating slope..."
                self.progressChanged.emit(index - 1, f"{progress_text} ({index}/{total})")
                input_df = self.read_file_gpd(gpkg_path)
                check_spectral_canceled(lambda: self._canceled)
                if self.mode == "absorption":
                    properties = self.calculate_absorption_features(
                        gpkg_path,
                        self.lower_field,
                        self.upper_field,
                        self.range2_lower_field,
                        self.range2_upper_field,
                        self.target_from,
                        self.target_to,
                        self.use_fixed_position,
                        self.polynomial_degree,
                        self.use_mask,
                        self.mask_wavelength,
                        self.mask_threshold,
                        self.do_normalize,
                        self.reference_band,
                        self.field_to_wl,
                        input_df,
                    )
                elif self.mode == "kink":
                    values, attr_properties = self.calculate_kink_positions(
                        gpkg_path,
                        self.lower_field,
                        self.upper_field,
                        self.range2_lower_field,
                        self.range2_upper_field,
                        self.do_normalize,
                        self.reference_band,
                        self.field_to_wl,
                        input_df,
                    )
                    properties = [{
                        "name": "kink",
                        "values": values,
                    }]
                    properties.extend(attr_properties)
                else:
                    values, attr_properties = self.calculate_slope_polyfit(
                        gpkg_path,
                        self.lower_field,
                        self.upper_field,
                        self.range2_lower_field,
                        self.range2_upper_field,
                        self.do_normalize,
                        self.reference_band,
                        self.field_to_wl,
                        input_df,
                    )
                    properties = [{
                        "name": "slope",
                        "values": values,
                    }]
                    properties.extend(attr_properties)

                check_spectral_canceled(lambda: self._canceled)

                if properties is None:
                    raise RuntimeError("Calculation returned None.")

                properties = _apply_property_suffix(properties, self.additional_suffix)
                results.append(
                    {
                        "properties": properties,
                        "gpkg_path": gpkg_path,
                    }
                )

                if exported_paths is not None:
                    check_spectral_canceled(lambda: self._canceled)
                    self.progressChanged.emit(index - 1, f"Exporting output... ({index}/{total})")
                    exported_path = export_spectral_output(
                        input_df,
                        properties,
                        gpkg_path,
                        self.output_path,
                        self.keep_attrs,
                        self.output_type,
                        self.mode,
                        canceled=lambda: self._canceled,
                    )
                    exported_paths.append(exported_path)
                    check_spectral_canceled(lambda: self._canceled)

            check_spectral_canceled(lambda: self._canceled)
            self.progressChanged.emit(total, "Finalizing...")
            self.finished.emit(
                {
                    "results": results,
                    "output_type": self.output_type,
                    "overwrite_layer_id": self.overwrite_layer_id,
                    "keep_attrs": self.keep_attrs,
                    "output_path": self.output_path,
                    "exported_paths": exported_paths,
                }
            )
        except SpectralCalculationCanceled:
            QgsMessageLog.logMessage("Spectral processing canceled.", "JAXA QGIS Plugin", Qgis.Info)
            self.canceled.emit()
        except Exception as e:
            self.errorOccurred.emit(str(e))

    def _resolve_reference_band_field(self, reference_band, field_to_wl, available_columns):
        if reference_band is None:
            return None

        reference_value = float(reference_band)
        candidates = [
            (field_name, float(wavelength))
            for field_name, wavelength in field_to_wl.items()
            if field_name in available_columns
        ]
        if not candidates:
            raise ValueError("No wavelength fields available for normalization.")

        resolved_field, _ = min(candidates, key=lambda item: abs(item[1] - reference_value))
        return resolved_field

    def _extract_range_pairs(self, valid_pairs, start_wavelength, end_wavelength, minimum_count=1):
        lower, upper = sorted((float(start_wavelength), float(end_wavelength)))
        pairs = [(column_name, wavelength) for column_name, wavelength in valid_pairs if lower <= wavelength <= upper]
        if not pairs:
            raise ValueError(f"No wavelength fields found in the selected range: {lower}-{upper}")
        if len(pairs) < minimum_count:
            raise ValueError("Selected range does not contain enough wavelength fields.")
        return pairs

    def _nearest_field_name(self, valid_pairs, wavelength):
        target = float(wavelength)
        field_name, _ = min(valid_pairs, key=lambda item: abs(item[1] - target))
        return field_name

    def calculate_slope_polyfit(
        self,
        gpkg_path,
        lower_field,
        upper_field,
        range2_lower_field,
        range2_upper_field,
        do_normalize,
        reference_band,
        field_to_wl,
        input_df,
    ):
        return calculate_slope_polyfit(
            gpkg_path,
            lower_field,
            upper_field,
            range2_lower_field,
            range2_upper_field,
            do_normalize,
            reference_band,
            field_to_wl,
            canceled=lambda: self._canceled,
            return_attr_properties=True,
            input_data=input_df,
        )

    def calculate_kink_positions(
        self,
        gpkg_path,
        range1_lower_field,
        range1_upper_field,
        range2_lower_field,
        range2_upper_field,
        do_normalize,
        reference_band,
        field_to_wl,
        input_df,
    ):
        return calculate_kink_positions(
            gpkg_path,
            range1_lower_field,
            range1_upper_field,
            range2_lower_field,
            range2_upper_field,
            do_normalize,
            reference_band,
            field_to_wl,
            canceled=lambda: self._canceled,
            return_attr_properties=True,
            input_data=input_df,
        )

    def calculate_absorption_features(
        self,
        gpkg_path,
        baseline1_from,
        baseline1_to,
        baseline2_from,
        baseline2_to,
        target_from,
        target_to,
        use_fixed_position,
        polynomial_degree,
        use_mask,
        mask_wavelength,
        mask_threshold,
        do_normalize,
        reference_band,
        field_to_wl,
        input_df,
    ):
        return calculate_absorption_features(
            gpkg_path,
            baseline1_from,
            baseline1_to,
            baseline2_from,
            baseline2_to,
            target_from,
            target_to,
            use_fixed_position,
            polynomial_degree,
            use_mask,
            mask_wavelength,
            mask_threshold,
            do_normalize,
            reference_band,
            field_to_wl,
            canceled=lambda: self._canceled,
            input_data=input_df,
        )

    def read_file_gpd(self, filepath, engine="fiona", **kwargs):
        return read_file_gpd(filepath, engine=engine, **kwargs)


class SpectralCharacteristicTab(QWidget):
    LABEL_COLUMN_MIN_WIDTH = 150
    RIGHT_LABEL_MIN_WIDTH = 130
    _saved_state_by_mode = {}

    def __init__(self, iface, mode="slope", close_callback=None, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.mode = mode
        self.close_callback = close_callback
        self.default_csv_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "core",
            "hayabusa2_nirs3_wavelengths.csv",
        )
        self.output_type = "temporary"
        self.overwrite_layer_id = None
        self.progress_dialog = None
        self.thread = None
        self.worker = None
        self._cancel_enabled = False
        self._processing = False
        self._setup_ui()

    def _prepare_form_layout(self, layout):
        layout.setColumnMinimumWidth(0, self.LABEL_COLUMN_MIN_WIDTH)
        layout.setHorizontalSpacing(10)
        layout.setContentsMargins(8, 8, 8, 8)

    def _create_form_label(self, text):
        label = QLabel(text)
        label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        return label

    def _create_right_label(self, text):
        label = QLabel(text)
        label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        label.setMinimumWidth(self.RIGHT_LABEL_MIN_WIDTH)
        return label

    def _setup_ui(self):
        main_grid = QGridLayout(self)
        main_grid.setColumnStretch(0, 1)
        main_grid.setColumnStretch(1, 1)
        main_grid.setColumnMinimumWidth(1, 340)
        main_grid.setHorizontalSpacing(12)
        main_grid.setContentsMargins(12, 12, 12, 12)

        title_label = QLabel(self._title_text())
        title_label.setStyleSheet("font-weight: bold;")
        main_grid.addWidget(title_label, 0, 0, 1, 2, alignment=Qt.AlignLeft)

        left_layout = QGridLayout()
        left_layout.setContentsMargins(4, 0, 6, 0)
        left_layout.setVerticalSpacing(12)

        left_layout.addWidget(QLabel("Input Data"), 0, 0)
        input_mode_layout = QHBoxLayout()
        self.input_layer_radio = QRadioButton("Layer")
        self.input_file_radio = QRadioButton("File")
        self.input_folder_radio = QRadioButton("Folder")
        self.input_layer_radio.setChecked(True)
        input_mode_layout.addWidget(self.input_layer_radio)
        input_mode_layout.addWidget(self.input_file_radio)
        input_mode_layout.addWidget(self.input_folder_radio)
        input_mode_layout.addStretch()
        left_layout.addLayout(input_mode_layout, 0, 1, 1, 2)

        self.input_layer_combo = QgsMapLayerComboBox()
        self.input_layer_combo.setFilters(QgsMapLayerProxyModel.VectorLayer)
        self.input_layer_combo.layerChanged.connect(lambda _layer: self.populate_fields())
        left_layout.addWidget(self.input_layer_combo, 1, 0, 1, 3)

        self.input_path_line_edit = QLineEdit()
        self.input_path_line_edit.setReadOnly(True)
        self.input_path_line_edit.setPlaceholderText("Input File Path...")
        left_layout.addWidget(self.input_path_line_edit, 2, 0, 1, 2)
        self.input_browse_button = QPushButton("Browse...")
        left_layout.addWidget(self.input_browse_button, 2, 2)

        if self.mode == "absorption":
            baseline_group = QGroupBox("Baseline Ranges")
            baseline_layout = QGridLayout()
            self._prepare_form_layout(baseline_layout)

            baseline1_from_label = self._create_form_label("Baseline 1 From")
            baseline_layout.addWidget(baseline1_from_label, 0, 0)
            self.lower_band_combo = QLineEdit()
            baseline_layout.addWidget(self.lower_band_combo, 0, 1)
            baseline1_to_label = self._create_form_label("To")
            baseline_layout.addWidget(baseline1_to_label, 0, 2)
            self.upper_band_combo = QLineEdit()
            baseline_layout.addWidget(self.upper_band_combo, 0, 3)

            baseline2_from_label = self._create_form_label("Baseline 2 From")
            baseline_layout.addWidget(baseline2_from_label, 1, 0)
            self.baseline2_from_combo = QLineEdit()
            baseline_layout.addWidget(self.baseline2_from_combo, 1, 1)
            baseline2_to_label = self._create_form_label("To")
            baseline_layout.addWidget(baseline2_to_label, 1, 2)
            self.baseline2_to_combo = QLineEdit()
            baseline_layout.addWidget(self.baseline2_to_combo, 1, 3)
            baseline_layout.setColumnStretch(0, 0)
            baseline_layout.setColumnStretch(1, 1)
            baseline_layout.setColumnStretch(2, 0)
            baseline_layout.setColumnStretch(3, 1)

            baseline_group.setLayout(baseline_layout)
            left_layout.addWidget(baseline_group, 3, 0, 2, 3)

            fitting_group = QGroupBox("Fitting Settings")
            fitting_layout = QGridLayout()
            self._prepare_form_layout(fitting_layout)
            fitting_layout.addWidget(self._create_form_label("Polynomial Order"), 0, 0)
            self.polynomial_degree_line_edit = QLineEdit("2")
            fitting_layout.addWidget(self.polynomial_degree_line_edit, 0, 1)
            fitting_layout.setColumnStretch(0, 0)
            fitting_layout.setColumnStretch(1, 1)
            fitting_group.setLayout(fitting_layout)
            left_layout.addWidget(fitting_group, 5, 0, 1, 3)

            absorption_group = QGroupBox("Absorption Position")
            absorption_layout = QGridLayout()
            self._prepare_form_layout(absorption_layout)

            mode_layout = QHBoxLayout()
            self.absorption_fixed_radio = QRadioButton("Fixed")
            self.absorption_auto_radio = QRadioButton("Auto")
            self.absorption_fixed_radio.setChecked(True)
            mode_layout.addWidget(self.absorption_fixed_radio)
            mode_layout.addWidget(self.absorption_auto_radio)
            mode_layout.addStretch()
            absorption_layout.addWidget(self._create_form_label("Mode"), 0, 0)
            absorption_layout.addLayout(mode_layout, 0, 1, 1, 3)

            absorption_layout.addWidget(self._create_form_label("Fixed Wavelength"), 1, 0)
            self.fixed_wavelength_combo = QLineEdit()
            absorption_layout.addWidget(self.fixed_wavelength_combo, 1, 1, 1, 3)

            search_range_from_label = self._create_form_label("Search Range From")
            absorption_layout.addWidget(search_range_from_label, 2, 0)
            self.search_range_from_combo = QLineEdit()
            absorption_layout.addWidget(self.search_range_from_combo, 2, 1)
            search_range_to_label = self._create_form_label("To")
            absorption_layout.addWidget(search_range_to_label, 2, 2)
            self.search_range_to_combo = QLineEdit()
            absorption_layout.addWidget(self.search_range_to_combo, 2, 3)
            absorption_layout.setColumnStretch(0, 0)
            absorption_layout.setColumnStretch(1, 1)
            absorption_layout.setColumnStretch(2, 0)
            absorption_layout.setColumnStretch(3, 1)

            absorption_group.setLayout(absorption_layout)
            left_layout.addWidget(absorption_group, 6, 0, 2, 3)
            output_row = 8
        elif self.mode == "kink":
            range_group = QGroupBox("Line Fitting Ranges")
            range_layout = QGridLayout()
            self._prepare_form_layout(range_layout)

            range_layout.addWidget(self._create_form_label("Range 1 From"), 0, 0)
            self.lower_band_combo = QLineEdit()
            range_layout.addWidget(self.lower_band_combo, 0, 1)
            range_layout.addWidget(self._create_form_label("To"), 0, 2)
            self.upper_band_combo = QLineEdit()
            range_layout.addWidget(self.upper_band_combo, 0, 3)

            range_layout.addWidget(self._create_form_label("Range 2 From"), 1, 0)
            self.range2_from_combo = QLineEdit()
            range_layout.addWidget(self.range2_from_combo, 1, 1)
            range_layout.addWidget(self._create_form_label("To"), 1, 2)
            self.range2_to_combo = QLineEdit()
            range_layout.addWidget(self.range2_to_combo, 1, 3)
            range_layout.setColumnStretch(0, 0)
            range_layout.setColumnStretch(1, 1)
            range_layout.setColumnStretch(2, 0)
            range_layout.setColumnStretch(3, 1)

            range_group.setLayout(range_layout)
            left_layout.addWidget(range_group, 3, 0, 2, 3)
            output_row = 5
        else:
            range_group = QGroupBox("Line Fitting Ranges")
            range_layout = QGridLayout()
            self._prepare_form_layout(range_layout)

            range_layout.addWidget(self._create_form_label("Range 1 From"), 0, 0)
            self.lower_band_combo = QLineEdit()
            range_layout.addWidget(self.lower_band_combo, 0, 1)
            range_layout.addWidget(self._create_form_label("To"), 0, 2)
            self.upper_band_combo = QLineEdit()
            range_layout.addWidget(self.upper_band_combo, 0, 3)

            range_layout.addWidget(self._create_form_label("Range 2 (Optional) From"), 1, 0)
            self.range2_from_combo = QLineEdit()
            self.range2_from_combo.setPlaceholderText("Optional")
            range_layout.addWidget(self.range2_from_combo, 1, 1)
            range_layout.addWidget(self._create_form_label("To"), 1, 2)
            self.range2_to_combo = QLineEdit()
            self.range2_to_combo.setPlaceholderText("Optional")
            range_layout.addWidget(self.range2_to_combo, 1, 3)
            range_layout.setColumnStretch(0, 0)
            range_layout.setColumnStretch(1, 1)
            range_layout.setColumnStretch(2, 0)
            range_layout.setColumnStretch(3, 1)

            range_group.setLayout(range_layout)
            left_layout.addWidget(range_group, 3, 0, 2, 3)
            output_row = 5

        left_layout.addWidget(QLabel("Output"), output_row, 0)
        self.output_path_line_edit = QLineEdit("[Save to Temporary File]")
        self.output_path_line_edit.setReadOnly(True)
        left_layout.addWidget(self.output_path_line_edit, output_row, 1)
        self.browse_button = QPushButton("…")
        self.browse_button.setFixedWidth(30)
        left_layout.addWidget(self.browse_button, output_row, 2)

        suffix_layout = QHBoxLayout()
        suffix_layout.setContentsMargins(0, 0, 0, 0)
        suffix_layout.addWidget(QLabel("Additional Suffix"))
        self.additional_suffix_line_edit = QLineEdit()
        suffix_layout.addWidget(self.additional_suffix_line_edit)
        left_layout.addLayout(suffix_layout, output_row + 1, 0, 1, 3)

        self.retain_attributes_check_box = QCheckBox("Retain Input Attributes")
        self.retain_attributes_check_box.setChecked(True)
        left_layout.addWidget(self.retain_attributes_check_box, output_row + 2, 0, 1, 3)

        main_grid.addLayout(left_layout, 1, 0, alignment=Qt.AlignTop)

        right_layout = QGridLayout()
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setVerticalSpacing(12)

        if self.mode == "absorption":
            mask_group = QGroupBox("Mask Settings")
            mask_layout = QGridLayout()
            self._prepare_form_layout(mask_layout)
            self.enable_mask_check_box = QCheckBox("Enable Mask")
            self.enable_mask_check_box.setChecked(False)
            mask_layout.addWidget(self.enable_mask_check_box, 0, 0, 1, 2)
            mask_layout.addWidget(self._create_right_label("Mask Wavelength"), 1, 0)
            self.mask_wavelength_line_edit = QLineEdit()
            self.mask_wavelength_line_edit.setEnabled(False)
            mask_layout.addWidget(self.mask_wavelength_line_edit, 1, 1)
            mask_layout.addWidget(self._create_right_label("Mask Threshold"), 2, 0)
            self.mask_threshold_line_edit = QLineEdit()
            self.mask_threshold_line_edit.setEnabled(False)
            mask_layout.addWidget(self.mask_threshold_line_edit, 2, 1)
            mask_group.setLayout(mask_layout)
            right_layout.addWidget(mask_group, 0, 0)

        norm_group = QGroupBox("Spectral Normalization")
        norm_layout = QVBoxLayout()
        norm_layout.setContentsMargins(8, 8, 8, 8)
        self.enable_normalization_check_box = QCheckBox("Enable Normalization")
        self.enable_normalization_check_box.setChecked(True)
        norm_layout.addWidget(self.enable_normalization_check_box)

        ref_layout = QHBoxLayout()
        ref_layout.setContentsMargins(0, 0, 0, 0)
        ref_layout.addWidget(self._create_right_label("Reference Wavelength"))
        self.reference_band_combo_box = QLineEdit()
        ref_layout.addWidget(self.reference_band_combo_box)
        norm_layout.addLayout(ref_layout)
        norm_group.setLayout(norm_layout)
        right_layout.addWidget(norm_group, 1 if self.mode == "absorption" else 0, 0)

        wave_group = QGroupBox("Wavelength Definition")
        wave_layout = QVBoxLayout()
        wave_layout.setContentsMargins(8, 8, 8, 8)
        self.use_default_radio_button = QRadioButton("Hayabusa2 NIRS3 (Default, μm)")
        self.use_default_radio_button.setChecked(True)
        self.use_csv_radio_button = QRadioButton("From CSV File")
        wave_layout.addWidget(self.use_default_radio_button)
        wave_layout.addWidget(self.use_csv_radio_button)

        csv_layout = QHBoxLayout()
        csv_layout.setContentsMargins(0, 0, 0, 0)
        self.wavelength_csv_path_line_edit = QLineEdit(self.default_csv_path)
        self.wavelength_csv_path_line_edit.setEnabled(False)
        self.wavelength_csv_path_line_edit.setCursorPosition(0)
        csv_layout.addWidget(self.wavelength_csv_path_line_edit)

        self.csv_browser_button = QPushButton("Browse…")
        self.csv_browser_button.setEnabled(False)
        csv_layout.addWidget(self.csv_browser_button)
        wave_layout.addLayout(csv_layout)
        wave_group.setLayout(wave_layout)
        wave_row = 2 if self.mode == "absorption" else 1
        right_layout.addWidget(wave_group, wave_row, 0)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.button_box.button(QDialogButtonBox.Ok).setText("Run")
        self.button_box.button(QDialogButtonBox.Cancel).setText("Close")
        button_row = wave_row + 2
        right_layout.setRowStretch(wave_row + 1, 1)
        right_layout.addWidget(self.button_box, button_row, 0, alignment=Qt.AlignBottom | Qt.AlignRight)

        main_grid.addLayout(right_layout, 1, 1, alignment=Qt.AlignTop)

        self.input_layer_radio.toggled.connect(self._on_input_mode_changed)
        self.input_file_radio.toggled.connect(self._on_input_mode_changed)
        self.input_browse_button.clicked.connect(self.browse_input_data)
        self.browse_button.clicked.connect(self.show_output_menu)
        self.csv_browser_button.clicked.connect(self.browse_wavelength_csv)
        self.enable_normalization_check_box.stateChanged.connect(self.on_normalization_toggled)
        self.use_default_radio_button.toggled.connect(self.on_wavelength_source_changed)
        self.use_csv_radio_button.toggled.connect(self.on_wavelength_source_changed)
        if self.mode == "absorption":
            self.absorption_fixed_radio.toggled.connect(self.on_absorption_mode_changed)
            self.enable_mask_check_box.toggled.connect(self.on_mask_toggled)
        self.button_box.rejected.connect(self._close_dialog)
        self.button_box.accepted.connect(self._run)

        self._on_input_mode_changed()
        if self.mode == "absorption":
            self.on_absorption_mode_changed()
        self._restore_state()

    def _close_dialog(self):
        self._save_state()
        if self.close_callback is not None:
            self.close_callback()

    def _save_state(self):
        layer = self.input_layer_combo.currentLayer()
        state = {
            "input_mode": self._input_mode(),
            "input_layer_id": layer.id() if isinstance(layer, QgsVectorLayer) else "",
            "input_path": self.input_path_line_edit.text(),
            "range1_from": self.lower_band_combo.text(),
            "range1_to": self.upper_band_combo.text(),
            "output_type": self.output_type,
            "overwrite_layer_id": self.overwrite_layer_id or "",
            "output_path": self.output_path_line_edit.text(),
            "retain_attributes": self.retain_attributes_check_box.isChecked(),
            "additional_suffix": self.additional_suffix_line_edit.text(),
            "enable_normalization": self.enable_normalization_check_box.isChecked(),
            "reference_band": self.reference_band_combo_box.text(),
            "use_default_wavelength": self.use_default_radio_button.isChecked(),
            "wavelength_csv_path": self.wavelength_csv_path_line_edit.text(),
        }

        if self.mode in {"slope", "kink"}:
            state.update({
                "range2_from": self.range2_from_combo.text(),
                "range2_to": self.range2_to_combo.text(),
            })
        elif self.mode == "absorption":
            state.update({
                "baseline2_from": self.baseline2_from_combo.text(),
                "baseline2_to": self.baseline2_to_combo.text(),
                "polynomial_degree": self.polynomial_degree_line_edit.text(),
                "use_fixed_position": self.absorption_fixed_radio.isChecked(),
                "fixed_wavelength": self.fixed_wavelength_combo.text(),
                "search_range_from": self.search_range_from_combo.text(),
                "search_range_to": self.search_range_to_combo.text(),
                "enable_mask": self.enable_mask_check_box.isChecked(),
                "mask_wavelength": self.mask_wavelength_line_edit.text(),
                "mask_threshold": self.mask_threshold_line_edit.text(),
            })

        self._saved_state_by_mode[self.mode] = state

    def _restore_state(self):
        state = self._saved_state_by_mode.get(self.mode)
        if not state:
            return

        input_mode = state.get("input_mode")
        if input_mode == "file":
            self.input_file_radio.setChecked(True)
        elif input_mode == "folder":
            self.input_folder_radio.setChecked(True)
        else:
            self.input_layer_radio.setChecked(True)

        layer_id = state.get("input_layer_id")
        if layer_id:
            layer = QgsProject.instance().mapLayer(layer_id)
            if isinstance(layer, QgsVectorLayer) and layer.isValid():
                self.input_layer_combo.setLayer(layer)

        self.input_path_line_edit.setText(state.get("input_path", ""))
        self.lower_band_combo.setText(state.get("range1_from", ""))
        self.upper_band_combo.setText(state.get("range1_to", ""))
        if self.mode in {"slope", "kink"}:
            self.range2_from_combo.setText(state.get("range2_from", ""))
            self.range2_to_combo.setText(state.get("range2_to", ""))
        elif self.mode == "absorption":
            self.baseline2_from_combo.setText(state.get("baseline2_from", ""))
            self.baseline2_to_combo.setText(state.get("baseline2_to", ""))
            self.polynomial_degree_line_edit.setText(state.get("polynomial_degree", "2"))
            if state.get("use_fixed_position", True):
                self.absorption_fixed_radio.setChecked(True)
            else:
                self.absorption_auto_radio.setChecked(True)
            self.fixed_wavelength_combo.setText(state.get("fixed_wavelength", ""))
            self.search_range_from_combo.setText(state.get("search_range_from", ""))
            self.search_range_to_combo.setText(state.get("search_range_to", ""))
            self.enable_mask_check_box.setChecked(state.get("enable_mask", False))
            self.mask_wavelength_line_edit.setText(state.get("mask_wavelength", ""))
            self.mask_threshold_line_edit.setText(state.get("mask_threshold", ""))
            self.on_absorption_mode_changed()
            self.on_mask_toggled(self.enable_mask_check_box.isChecked())

        self.output_type = state.get("output_type", "temporary")
        self.overwrite_layer_id = state.get("overwrite_layer_id") or None
        if self.output_type == "overwrite" and (
            not self.overwrite_layer_id
            or not QgsProject.instance().mapLayer(self.overwrite_layer_id)
        ):
            self.set_temporary_file_output()
        else:
            self.output_path_line_edit.setText(state.get("output_path", "[Save to Temporary File]"))

        self.retain_attributes_check_box.setChecked(state.get("retain_attributes", True))
        self.additional_suffix_line_edit.setText(state.get("additional_suffix", ""))
        self.enable_normalization_check_box.setChecked(state.get("enable_normalization", True))
        self.reference_band_combo_box.setText(state.get("reference_band", ""))

        if state.get("use_default_wavelength", True):
            self.use_default_radio_button.setChecked(True)
        else:
            self.use_csv_radio_button.setChecked(True)
            self.wavelength_csv_path_line_edit.setText(state.get("wavelength_csv_path", ""))
            self.wavelength_csv_path_line_edit.setCursorPosition(0)

    def _input_mode(self):
        if self.input_file_radio.isChecked():
            return "file"
        if self.input_folder_radio.isChecked():
            return "folder"
        return "layer"

    def populate_fields(self):
        if self.mode == "absorption":
            pass
        if self.mode == "kink":
            pass

        input_paths = self._collect_input_paths()
        field_names = []
        if self.input_layer_radio.isChecked():
            layer = self.input_layer_combo.currentLayer()
            if isinstance(layer, QgsVectorLayer) and layer.isValid():
                field_names = [field.name() for field in layer.fields()]
        else:
            if not input_paths:
                return
            field_names = self._load_input_field_names(input_paths[0])

        if self.mode in {"slope", "kink"}:
            return

        if self.mode == "absorption":
            return

        for field_name in field_names:
            self.lower_band_combo.addItem(field_name)
            self.upper_band_combo.addItem(field_name)

    def _on_input_mode_changed(self):
        is_layer = self.input_layer_radio.isChecked()
        self.input_layer_combo.setVisible(is_layer)
        self.input_path_line_edit.setVisible(not is_layer)
        self.input_browse_button.setVisible(not is_layer)

        if self.input_folder_radio.isChecked():
            self.input_path_line_edit.setPlaceholderText("Input Folder Path...")
            self.output_type = "temporary"
            self.overwrite_layer_id = None
            self.output_path_line_edit.setText("[Save to Temporary File]")
        elif self.input_file_radio.isChecked():
            self.input_path_line_edit.setPlaceholderText("Input File Path...")
        if not is_layer:
            self.input_path_line_edit.clear()
        self.populate_fields()

    def browse_input_data(self):
        if self.input_layer_radio.isChecked():
            return
        if self.input_folder_radio.isChecked():
            path = QFileDialog.getExistingDirectory(self, "Select Input Folder", "")
        else:
            file_filter = (
                "Supported files (*.gpkg *.csv *.fits *.fit *.shp *.geojson *.json);;"
                "GeoPackage (*.gpkg);;"
                "CSV files (*.csv);;"
                "FITS files (*.fits *.fit);;"
                "Vector files (*.shp *.geojson *.json);;"
                "All files (*)"
            )
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Select Input File",
                "",
                file_filter,
            )
        if path:
            self.input_path_line_edit.setText(path)
            self.populate_fields()

    def _supported_input_extensions(self):
        return (".gpkg", ".csv", ".fits", ".fit", ".shp", ".geojson", ".json")

    def _collect_input_paths(self):
        if self.input_layer_radio.isChecked():
            layer = self.input_layer_combo.currentLayer()
            if layer is None or not isinstance(layer, QgsVectorLayer) or not layer.isValid():
                return []
            uri = layer.dataProvider().dataSourceUri()
            if "|" in uri:
                uri = uri.split("|", 1)[0]
            return [uri] if uri else []

        input_path = self.input_path_line_edit.text().strip()
        if not input_path:
            return []

        if self.input_folder_radio.isChecked():
            if not os.path.isdir(input_path):
                return []
            supported_exts = self._supported_input_extensions()
            input_paths = []
            for entry in sorted(os.listdir(input_path)):
                candidate = os.path.join(input_path, entry)
                if os.path.isfile(candidate) and candidate.lower().endswith(supported_exts):
                    input_paths.append(candidate)
            return input_paths

        if os.path.isfile(input_path):
            return [input_path]
        return []

    def _load_input_field_names(self, input_path):
        suffix = os.path.splitext(input_path)[1].lower()
        if suffix == ".csv":
            return self._load_csv_field_names(input_path)
        if suffix in {".fits", ".fit"}:
            return self._load_fits_field_names(input_path)

        layer_name = os.path.splitext(os.path.basename(input_path))[0]
        layer = QgsVectorLayer(input_path, layer_name, "ogr")
        if not (isinstance(layer, QgsVectorLayer) and layer.isValid()):
            return []
        return [field.name() for field in layer.fields()]

    def _load_csv_field_names(self, input_path):
        with open(input_path, "r", encoding="utf-8-sig", newline="") as file_obj:
            reader = csv.reader(file_obj)
            header = next(reader, [])
        return [column.strip() for column in header if column.strip()]

    def _load_fits_field_names(self, input_path):
        try:
            df = read_file_gpd(input_path)
        except Exception:
            return []
        return [str(column) for column in df.columns if str(column).strip()]

    def _validate_folder_attribute_consistency(self, input_paths):
        if len(input_paths) < 2:
            return

        reference_file = input_paths[0]
        reference_fields = self._field_name_set_for_consistency(reference_file)
        for input_path in input_paths[1:]:
            current_fields = self._field_name_set_for_consistency(input_path)
            if current_fields == reference_fields:
                continue

            missing_fields = sorted(reference_fields - current_fields)
            extra_fields = sorted(current_fields - reference_fields)
            details = []
            if missing_fields:
                details.append(f"Missing: {', '.join(missing_fields)}")
            if extra_fields:
                details.append(f"Extra: {', '.join(extra_fields)}")

            raise ValueError(
                "Attribute mismatch detected between input files in the folder. "
                f"Reference: {os.path.basename(reference_file)}, "
                f"Mismatch: {os.path.basename(input_path)}"
                + (f" ({'; '.join(details)})" if details else "")
            )

    def _field_name_set_for_consistency(self, input_path):
        field_names = self._load_input_field_names(input_path)
        if not field_names:
            raise ValueError(f"Could not read attributes from input file: {os.path.basename(input_path)}")
        return set(field_names)

    def _title_text(self):
        if self.mode == "absorption":
            return "Calculate Absorption"
        if self.mode == "kink":
            return "Calculate Kink Position"
        return "Calculate Spectral Slope"

    def show_output_menu(self):
        menu = QMenu(self)

        action_temp = QAction("Save to Temporary File", self)
        action_temp.triggered.connect(self.set_temporary_file_output)
        menu.addAction(action_temp)

        if self.input_folder_radio.isChecked():
            action_folder = QAction("Save to Folder", self)
            action_folder.triggered.connect(self.choose_output_folder)
            menu.addAction(action_folder)
        else:
            action_file = QAction("Save to File", self)
            action_file.triggered.connect(self.choose_output_file)
            menu.addAction(action_file)

            overwrite_menu = QMenu("Overwrite Existing Layer", self)
            for layer in QgsProject.instance().mapLayers().values():
                if isinstance(layer, QgsVectorLayer) and layer.isValid():
                    uri = layer.dataProvider().dataSourceUri().lower()
                    if "gpkg" in uri:
                        action = overwrite_menu.addAction(layer.name())
                        action.triggered.connect(lambda checked, current_layer=layer: self.set_overwrite_layer(current_layer))

            menu.addMenu(overwrite_menu)
        menu.exec_(self.browse_button.mapToGlobal(self.browse_button.rect().bottomLeft()))

    def set_temporary_file_output(self):
        self.output_type = "temporary"
        self.overwrite_layer_id = None
        self.output_path_line_edit.setText("[Save to Temporary File]")

    def choose_output_file(self):
        filename, _ = QFileDialog.getSaveFileName(self, "Select Output File", "", "*.gpkg")
        if filename:
            self.output_type = "file"
            self.overwrite_layer_id = None
            self.output_path_line_edit.setText(filename)

    def choose_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder", "")
        if folder:
            self.output_type = "folder"
            self.overwrite_layer_id = None
            self.output_path_line_edit.setText(folder)

    def set_overwrite_layer(self, layer):
        self.output_type = "overwrite"
        self.overwrite_layer_id = layer.id()
        self.output_path_line_edit.setText(f"Layer: {layer.name()}")

    def browse_wavelength_csv(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Select Wavelength CSV", "", "*.csv")
        if filename:
            self.wavelength_csv_path_line_edit.setText(filename)
            self.wavelength_csv_path_line_edit.setCursorPosition(0)

    def on_normalization_toggled(self, state):
        self.reference_band_combo_box.setEnabled(state == Qt.Checked)

    def on_wavelength_source_changed(self):
        if self.use_default_radio_button.isChecked():
            self.wavelength_csv_path_line_edit.setText(self.default_csv_path)
            self.wavelength_csv_path_line_edit.setCursorPosition(0)
            self.wavelength_csv_path_line_edit.setEnabled(False)
            self.csv_browser_button.setEnabled(False)
        else:
            self.wavelength_csv_path_line_edit.setEnabled(True)
            self.csv_browser_button.setEnabled(True)

    def on_absorption_mode_changed(self):
        if self.mode != "absorption":
            return
        is_fixed = self.absorption_fixed_radio.isChecked()
        self.fixed_wavelength_combo.setEnabled(is_fixed)
        self.search_range_from_combo.setEnabled(not is_fixed)
        self.search_range_to_combo.setEnabled(not is_fixed)

    def on_mask_toggled(self, checked):
        if self.mode != "absorption":
            return
        self.mask_wavelength_line_edit.setEnabled(checked)
        self.mask_threshold_line_edit.setEnabled(checked)

    def _parse_numeric_value(self, text, label):
        normalized_text = str(text).strip().rstrip(",，、").strip()
        if not normalized_text:
            raise ValueError(f"{label} is required.")
        try:
            return float(normalized_text)
        except ValueError:
            raise ValueError(f"{label} must be numeric.")

    def _parse_required_numeric_range(self, from_text, to_text, label):
        if not str(from_text).strip() or not str(to_text).strip():
            raise ValueError(f"{label} is required.")
        return (
            self._parse_numeric_value(from_text, label),
            self._parse_numeric_value(to_text, label),
        )

    def _parse_optional_numeric_range(self, from_text, to_text, label):
        has_from = bool(str(from_text).strip())
        has_to = bool(str(to_text).strip())
        if not has_from and not has_to:
            return None, None
        if has_from != has_to:
            raise ValueError(f"{label} must include both From and To.")
        return (
            self._parse_numeric_value(from_text, label),
            self._parse_numeric_value(to_text, label),
        )

    def _run(self):
        if self._processing:
            return
        self.progress_dialog = None
        try:
            input_paths = self._collect_input_paths()
            if not input_paths:
                if self.input_folder_radio.isChecked():
                    raise ValueError("No supported input files were found in the selected folder.")
                raise ValueError("No input file selected.")
            if self.input_folder_radio.isChecked():
                self._validate_folder_attribute_consistency(input_paths)

            if self.mode in {"slope", "absorption", "kink"}:
                lower_field, upper_field = self._parse_required_numeric_range(
                    self.lower_band_combo.text(),
                    self.upper_band_combo.text(),
                    "Baseline 1" if self.mode == "absorption" else "Range 1",
                )
            range2_lower_field = None
            range2_upper_field = None
            target_from = None
            target_to = None
            use_fixed_position = False
            polynomial_degree = 2
            use_mask = False
            mask_wavelength = None
            mask_threshold = None
            if self.mode == "slope":
                range2_lower_field, range2_upper_field = self._parse_optional_numeric_range(
                    self.range2_from_combo.text(),
                    self.range2_to_combo.text(),
                    "Range 2",
                )
            if self.mode == "absorption":
                range2_lower_field, range2_upper_field = self._parse_optional_numeric_range(
                    self.baseline2_from_combo.text(),
                    self.baseline2_to_combo.text(),
                    "Baseline 2",
                )
                polynomial_text = self.polynomial_degree_line_edit.text().strip()
                if not polynomial_text:
                    raise ValueError("Polynomial Order is required.")
                try:
                    polynomial_degree = int(polynomial_text)
                except ValueError:
                    raise ValueError("Polynomial Order must be an integer.")
                if polynomial_degree < 1:
                    raise ValueError("Polynomial Order must be 1 or greater.")
                use_fixed_position = self.absorption_fixed_radio.isChecked()
                if use_fixed_position:
                    target_from, _ = self._parse_required_numeric_range(
                        self.fixed_wavelength_combo.text(),
                        self.fixed_wavelength_combo.text(),
                        "Fixed Wavelength",
                    )
                else:
                    target_from, target_to = self._parse_required_numeric_range(
                        self.search_range_from_combo.text(),
                        self.search_range_to_combo.text(),
                        "Search Range",
                    )
                use_mask = self.enable_mask_check_box.isChecked()
                if use_mask:
                    mask_wavelength, _ = self._parse_required_numeric_range(
                        self.mask_wavelength_line_edit.text(),
                        self.mask_wavelength_line_edit.text(),
                        "Mask Wavelength",
                    )
                    mask_threshold = self._parse_numeric_value(
                        self.mask_threshold_line_edit.text(),
                        "Mask Threshold",
                    )
            if self.mode == "kink":
                range2_lower_field, range2_upper_field = self._parse_required_numeric_range(
                    self.range2_from_combo.text(),
                    self.range2_to_combo.text(),
                    "Range 2",
                )

            output_type = self.output_type
            overwrite_layer_id = self.overwrite_layer_id
            output_path = self.output_path_line_edit.text()
            if not output_path:
                raise ValueError("No output path specified.")
            if self.input_folder_radio.isChecked() and output_type not in {"temporary", "folder"}:
                raise ValueError("Folder input supports temporary or folder output only.")

            do_normalize = self.enable_normalization_check_box.isChecked()
            reference_band = None
            if do_normalize:
                reference_text = self.reference_band_combo_box.text().strip()
                if not reference_text:
                    raise ValueError("Reference Wavelength is required when Enable Normalization is checked.")
                reference_band = self._parse_numeric_value(reference_text, "Reference Wavelength")
            keep_attrs = self.retain_attributes_check_box.isChecked()
            additional_suffix = self.additional_suffix_line_edit.text().strip()

            csv_path = (
                self.default_csv_path
                if self.use_default_radio_button.isChecked()
                else self.wavelength_csv_path_line_edit.text()
            )
            if not csv_path:
                raise ValueError("CSV file path is empty.")
            if not os.path.exists(csv_path):
                raise ValueError(f"CSV file not found: {csv_path}")

            QgsMessageLog.logMessage(f"Input count: {len(input_paths)}", "JAXA QGIS Plugin", Qgis.Info)
            if len(input_paths) == 1:
                QgsMessageLog.logMessage(f"Input file: {input_paths[0]}", "JAXA QGIS Plugin", Qgis.Info)
            else:
                QgsMessageLog.logMessage(f"Input folder: {self.input_path_line_edit.text().strip()}", "JAXA QGIS Plugin", Qgis.Info)
            if self.mode == "slope":
                QgsMessageLog.logMessage(f"Range 1 From: {lower_field}", "JAXA QGIS Plugin", Qgis.Info)
                QgsMessageLog.logMessage(f"Range 1 To: {upper_field}", "JAXA QGIS Plugin", Qgis.Info)
                if range2_lower_field is not None and range2_upper_field is not None:
                    QgsMessageLog.logMessage(f"Range 2 From: {range2_lower_field}", "JAXA QGIS Plugin", Qgis.Info)
                    QgsMessageLog.logMessage(f"Range 2 To: {range2_upper_field}", "JAXA QGIS Plugin", Qgis.Info)
                else:
                    QgsMessageLog.logMessage("Range 2: not specified", "JAXA QGIS Plugin", Qgis.Info)
            elif self.mode == "absorption":
                QgsMessageLog.logMessage(f"Baseline 1 From: {lower_field}", "JAXA QGIS Plugin", Qgis.Info)
                QgsMessageLog.logMessage(f"Baseline 1 To: {upper_field}", "JAXA QGIS Plugin", Qgis.Info)
                QgsMessageLog.logMessage(f"Baseline 2 From: {range2_lower_field}", "JAXA QGIS Plugin", Qgis.Info)
                QgsMessageLog.logMessage(f"Baseline 2 To: {range2_upper_field}", "JAXA QGIS Plugin", Qgis.Info)
                QgsMessageLog.logMessage(f"Polynomial Order: {polynomial_degree}", "JAXA QGIS Plugin", Qgis.Info)
                if use_fixed_position:
                    QgsMessageLog.logMessage(f"Fixed Band: {target_from}", "JAXA QGIS Plugin", Qgis.Info)
                else:
                    QgsMessageLog.logMessage(f"Search Range From: {target_from}", "JAXA QGIS Plugin", Qgis.Info)
                    QgsMessageLog.logMessage(f"Search Range To: {target_to}", "JAXA QGIS Plugin", Qgis.Info)
                QgsMessageLog.logMessage(f"Enable Mask: {'Yes' if use_mask else 'No'}", "JAXA QGIS Plugin", Qgis.Info)
                if use_mask:
                    QgsMessageLog.logMessage(f"Mask Wavelength: {mask_wavelength}", "JAXA QGIS Plugin", Qgis.Info)
                    QgsMessageLog.logMessage(f"Mask Threshold: {mask_threshold}", "JAXA QGIS Plugin", Qgis.Info)
            else:
                QgsMessageLog.logMessage(f"Lower Band: {lower_field}", "JAXA QGIS Plugin", Qgis.Info)
                QgsMessageLog.logMessage(f"Upper Band: {upper_field}", "JAXA QGIS Plugin", Qgis.Info)
            if self.mode == "kink":
                QgsMessageLog.logMessage(f"Range 2 From: {range2_lower_field}", "JAXA QGIS Plugin", Qgis.Info)
                QgsMessageLog.logMessage(f"Range 2 To: {range2_upper_field}", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(f"Output Type: {output_type}", "JAXA QGIS Plugin", Qgis.Info)
            if output_type in {"file", "folder"}:
                QgsMessageLog.logMessage(f"Output Path: {output_path}", "JAXA QGIS Plugin", Qgis.Info)
            elif output_type == "overwrite":
                QgsMessageLog.logMessage(f"Overwrite Layer ID: {overwrite_layer_id}", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(f"Normalize: {'Yes' if do_normalize else 'No'}", "JAXA QGIS Plugin", Qgis.Info)
            if do_normalize:
                QgsMessageLog.logMessage(f"Reference Band: {reference_band}", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(f"Retain Attributes: {'Yes' if keep_attrs else 'No'}", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(f"Additional Suffix: {additional_suffix if additional_suffix else 'not specified'}", "JAXA QGIS Plugin", Qgis.Info)
            QgsMessageLog.logMessage(f"CSV Path: {csv_path}", "JAXA QGIS Plugin", Qgis.Info)

            self._cancel_enabled = True
            progress_text = f"Calculating {self.mode}..."
            self.progress_dialog = QProgressDialog(progress_text, "Cancel", 0, 0, self.window())
            self.progress_dialog.setWindowModality(Qt.WindowModal)
            self.progress_dialog.setWindowTitle("Processing")
            self.progress_dialog.setAutoClose(False)
            self.progress_dialog.setAutoReset(False)

            field_to_wl = self.load_field_wavelength_csv(csv_path)

            self.worker = CalculateWorker(
                self.mode,
                input_paths,
                lower_field,
                upper_field,
                range2_lower_field,
                range2_upper_field,
                target_from,
                target_to,
                use_fixed_position,
                polynomial_degree,
                use_mask,
                mask_wavelength,
                mask_threshold,
                do_normalize,
                reference_band,
                field_to_wl,
                output_type,
                overwrite_layer_id,
                output_path,
                keep_attrs,
                additional_suffix,
            )

            self.thread = QThread(parent=self.iface.mainWindow())
            self.worker.moveToThread(self.thread)

            self.worker.progressChanged.connect(self.on_worker_progress_changed)
            self.worker.finished.connect(self.on_worker_finished)
            self.worker.errorOccurred.connect(self.on_worker_error)
            self.worker.canceled.connect(self.on_worker_canceled)
            self.progress_dialog.canceled.connect(self.on_progress_dialog_cancel_pressed)
            self.thread.started.connect(self.worker.run)

            self._processing = True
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

    def load_field_wavelength_csv(self, csv_path):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        field_map = {}
        with open(csv_path, "r", encoding="utf-8-sig") as file_obj:
            reader = csv.reader(file_obj)
            for row in reader:
                if len(row) < 2:
                    raise ValueError("Wavelength CSV row does not have enough columns (expected 2).")
                field_name = row[0].strip()
                try:
                    wavelength = float(row[1].strip())
                except ValueError:
                    raise ValueError(f"Invalid wavelength value in row: {row}")
                field_map[field_name] = wavelength

        if not field_map:
            raise ValueError("No valid rows in the CSV.")
        return field_map

    def overwrite_existing_layer(self, overwrite_layer_id: str, properties: list[GeoPackageProperty], keep_attrs: bool) -> None:
        layer = QgsProject.instance().mapLayer(overwrite_layer_id)
        if layer is None:
            raise RuntimeError(f"Layer with ID '{overwrite_layer_id}' not found.")
        canceled = lambda: self.worker is not None and self.worker._canceled
        check_spectral_canceled(canceled)
        if layer.isEditable() and not layer.commitChanges():
            raise RuntimeError("Could not commit current edits before modifying fields.")
        if not layer.startEditing():
            raise RuntimeError("Could not start editing the output layer.")

        was_enabled = self.isEnabled()
        self.setEnabled(False)
        try:
            num_features = layer.featureCount()
            for prop in properties:
                if len(prop["values"]) != num_features:
                    raise RuntimeError(f"Result count for '{prop['name']}' does not match the output layer.")
            if self.progress_dialog:
                self.progress_dialog.setRange(0, max(1, num_features))
                self.progress_dialog.setLabelText("Updating layer attributes...")
                self.progress_dialog.setValue(0)
            check_spectral_canceled(canceled)

            # Keep field changes in the edit buffer so cancellation restores them too.
            if not keep_attrs:
                for index in reversed(range(1, len(layer.fields()))):
                    check_spectral_canceled(canceled)
                    if not layer.deleteAttribute(index):
                        raise RuntimeError("Failed to remove existing attributes.")
            for prop in properties:
                if layer.fields().indexFromName(prop["name"]) < 0:
                    dtype = prop["values"].dtype
                    field_type = (QVariant.Int if np.issubdtype(dtype, np.integer) else
                                  QVariant.Double if np.issubdtype(dtype, np.floating) else QVariant.String)
                    if not layer.addAttribute(QgsField(prop["name"], field_type)):
                        raise RuntimeError(f"Failed to add attribute '{prop['name']}'.")
            field_indices = [layer.fields().indexFromName(prop["name"]) for prop in properties]
            for i, feature in enumerate(layer.getFeatures()):
                if i % 128 == 0:
                    if self.progress_dialog:
                        self.progress_dialog.setValue(i)
                    QCoreApplication.processEvents()
                check_spectral_canceled(canceled)
                values = {index: _table_record_value(prop["values"][i])
                          for index, prop in zip(field_indices, properties)}
                old_values = {index: feature[index] for index in field_indices}
                if not layer.changeAttributeValues(feature.id(), values, old_values, True):
                    raise RuntimeError(f"Failed to update attributes for feature {feature.id()}.")

            QCoreApplication.processEvents()
            check_spectral_canceled(canceled)
            # The final provider commit must finish without interruption.
            self._cancel_enabled = False
            if self.progress_dialog:
                self.progress_dialog.setCancelButton(None)
                self.progress_dialog.setLabelText("Saving layer changes...")
            if not layer.commitChanges():
                raise RuntimeError("Failed to save layer attributes: " + "; ".join(layer.commitErrors()))
            QgsMessageLog.logMessage("Successfully overwrote layer attributes.", "JAXA QGIS Plugin", Qgis.Info)
        except Exception:
            if layer.isEditable() and not layer.rollBack():
                raise RuntimeError("Could not roll back changes to the output layer.")
            raise
        finally:
            self.setEnabled(was_enabled)

    def on_worker_progress_changed(self, value, text):
        self.progress_dialog.setValue(value)
        self.progress_dialog.setLabelText(text)

    def on_worker_finished(self, values):
        self.thread.quit()
        self.thread.wait()

        results = values["results"]
        output_type = values["output_type"]
        overwrite_layer_id = values["overwrite_layer_id"]
        keep_attrs = values["keep_attrs"]
        exported_paths = values["exported_paths"]

        try:
            check_spectral_canceled(lambda: self.worker._canceled)
            if output_type == "overwrite":
                layer = QgsProject.instance().mapLayer(overwrite_layer_id)
                if not layer:
                    raise RuntimeError(f"The layer with ID '{overwrite_layer_id}' is no longer available.")
                new_properties = results[0]["properties"]
                self.overwrite_existing_layer(overwrite_layer_id, new_properties, keep_attrs)
            else:
                if exported_paths is None:
                    raise RuntimeError("Exported output paths were not returned.")

                for exported_path in exported_paths:
                    vector_layer = QgsVectorLayer(exported_path, os.path.basename(exported_path), "ogr")
                    if not vector_layer.isValid():
                        raise RuntimeError("Failed to load exported output layer.")
                    QgsProject.instance().addMapLayer(vector_layer)

            self._cancel_enabled = False
            self._processing = False
            self.progress_dialog.close()
            if self.mode == "absorption":
                message = "Absorption calculation finished successfully!"
            elif self.mode == "kink":
                message = "Spectral kink calculation finished successfully!"
            else:
                message = "Spectral slope calculation finished successfully!"
            QMessageBox.information(None, "Calculation Complete", message)
        except SpectralCalculationCanceled:
            self.on_worker_canceled()
        except Exception as e:
            self._processing = False
            self._cancel_enabled = False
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
        self._processing = False
        self._cancel_enabled = False
        self.progress_dialog.close()
        self.thread.quit()
        self.thread.wait()
        QMessageBox.warning(None, "Output Error", f"Failed to process: {error_msg}")

    def on_worker_canceled(self):
        self._processing = False
        self._cancel_enabled = False
        QgsMessageLog.logMessage("Spectral processing canceled; completed output files are retained.", "JAXA QGIS Plugin", Qgis.Info)
        self.progress_dialog.close()
        self.thread.quit()
        self.thread.wait()

    def on_progress_dialog_cancel_pressed(self):
        if not self._cancel_enabled or self.worker is None:
            return
        QgsMessageLog.logMessage("Received CANCELED. Aborting...", "JAXA QGIS Plugin", Qgis.Info)
        self.worker.cancel()


class SpectralCharacteristicsDialog(QDialog):
    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("Spectral Feature Analysis")
        self.resize(860, 520)
        self.setMinimumSize(840, 500)

        layout = QVBoxLayout(self)
        self.tab_widget = QTabWidget(self)
        layout.addWidget(self.tab_widget)

        self.tab_widget.addTab(
            SpectralCharacteristicTab(iface, mode="slope", close_callback=self.close, parent=self),
            "Slope Calculation",
        )
        self.tab_widget.addTab(
            SpectralCharacteristicTab(iface, mode="absorption", close_callback=self.close, parent=self),
            "Absorption Calculation",
        )
        self.tab_widget.addTab(
            SpectralCharacteristicTab(iface, mode="kink", close_callback=self.close, parent=self),
            "Kink Position Calculation",
        )

    def closeEvent(self, event):
        self._save_tab_states()
        super().closeEvent(event)

    def reject(self):
        self._save_tab_states()
        super().reject()

    def _save_tab_states(self):
        for index in range(self.tab_widget.count()):
            tab = self.tab_widget.widget(index)
            if isinstance(tab, SpectralCharacteristicTab):
                tab._save_state()


class SpectralCharacteristicsLauncher:
    def __init__(self, iface):
        self.iface = iface
        self.name = "Spectral Feature Analysis"
        self.description = "Spectral Feature Analysis"
        self.action = QAction(
            QCoreApplication.translate("SpectralCharacteristics", self.name),
            self.iface.mainWindow(),
        )
        self.action.triggered.connect(self.run)
        self.dlg = None
        self.install_lib_dlg = None

    def run(self):
        if getIsInstallLib():
            if not self.install_lib_dlg:
                self.install_lib_dlg = InstallDialog(self.iface)
            self.install_lib_dlg.show()
            return

        self.dlg = SpectralCharacteristicsDialog(self.iface)
        self.dlg.show()
