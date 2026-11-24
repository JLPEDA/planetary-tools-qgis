"""
PCA Analysis Module - Feature 12
Principal Component Analysis for raster and vector data.
"""

import datetime
import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from qgis.PyQt.QtWidgets import QApplication
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QComboBox,
    QPushButton, QGroupBox, QCheckBox, QGridLayout, QSpinBox, QDoubleSpinBox,
    QListWidget, QListWidgetItem, QAbstractItemView, QMessageBox,
    QTreeWidget, QTreeWidgetItem
)
from PyQt5.QtCore import Qt
from qgis.core import (
    QgsProject, QgsMapLayerProxyModel, QgsRasterLayer, QgsVectorLayer,
    QgsField, QgsFeature, QgsVectorFileWriter
)
from qgis.gui import QgsMapLayerComboBox, QgsFileWidget

from ..core.pca_analysis import perform_pca
from ..utils.sklearn_environment_dialog import ensure_sklearn_environment


class _BandAttributePickerDialog(QDialog):
    """Picker dialog that shows bands/attributes in a layer-tree style."""

    def __init__(self, input_layer, selected_values, parent=None):
        super().__init__(parent)
        self._input_layer = input_layer
        self._selected_values = selected_values
        self.setWindowTitle("Add Bands / Attributes")
        self.setMinimumWidth(460)
        self.setMinimumHeight(420)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.itemChanged.connect(self._on_tree_item_changed)
        layout.addWidget(self.tree)

        project = QgsProject.instance()
        if isinstance(self._input_layer, QgsRasterLayer):
            candidate_layers = [lyr for lyr in project.mapLayers().values() if isinstance(lyr, QgsRasterLayer)]
        else:
            candidate_layers = [self._input_layer]

        for layer in candidate_layers:
            layer_label = layer.name() or layer.id()
            root_item = QTreeWidgetItem([layer_label])
            root_item.setFlags((root_item.flags() & ~Qt.ItemIsSelectable) | Qt.ItemIsUserCheckable)
            root_item.setCheckState(0, Qt.Unchecked)
            self.tree.addTopLevelItem(root_item)

            if isinstance(layer, QgsRasterLayer):
                for i in range(1, layer.bandCount() + 1):
                    band_name = layer.bandName(i)
                    label = f"Band {i}: {band_name}"
                    value = (layer.id(), i)
                    child = QTreeWidgetItem([label])
                    child.setFlags(child.flags() | Qt.ItemIsUserCheckable)
                    child.setData(0, Qt.UserRole, value)
                    child.setCheckState(0, Qt.Checked if value in self._selected_values else Qt.Unchecked)
                    root_item.addChild(child)
            else:
                for field in layer.fields():
                    if not field.isNumeric():
                        continue
                    field_name = field.name()
                    label = f"Attribute: {field_name}"
                    value = (layer.id(), field_name)
                    child = QTreeWidgetItem([label])
                    child.setFlags(child.flags() | Qt.ItemIsUserCheckable)
                    child.setData(0, Qt.UserRole, value)
                    child.setCheckState(0, Qt.Checked if value in self._selected_values else Qt.Unchecked)
                    root_item.addChild(child)

            root_item.setExpanded(layer.id() == self._input_layer.id())

        selection_btn_layout = QHBoxLayout()
        self.check_selected_btn = QPushButton("Select")
        self.check_selected_btn.clicked.connect(lambda: self._set_selected_check_state(Qt.Checked))
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.clicked.connect(self._reset_all_checks)
        selection_btn_layout.addWidget(self.check_selected_btn)
        selection_btn_layout.addWidget(self.reset_btn)
        selection_btn_layout.addStretch()
        layout.addLayout(selection_btn_layout)

        btn_layout = QHBoxLayout()
        self.ok_btn = QPushButton("OK")
        self.ok_btn.clicked.connect(self.accept)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        btn_layout.addStretch()
        btn_layout.addWidget(self.ok_btn)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)

    def _on_tree_item_changed(self, item, column):
        if column != 0 or item.parent() is not None:
            return

        for i in range(item.childCount()):
            item.child(i).setCheckState(0, item.checkState(0))

    def _set_selected_check_state(self, state):
        for item in self.tree.selectedItems():
            if item.data(0, Qt.UserRole) is None:
                continue
            item.setCheckState(0, state)

    def _reset_all_checks(self):
        for i in range(self.tree.topLevelItemCount()):
            root = self.tree.topLevelItem(i)
            root.setCheckState(0, Qt.Unchecked)
            for j in range(root.childCount()):
                root.child(j).setCheckState(0, Qt.Unchecked)

    def get_checked_items(self):
        checked = []
        for i in range(self.tree.topLevelItemCount()):
            root = self.tree.topLevelItem(i)
            for j in range(root.childCount()):
                child = root.child(j)
                if child.checkState(0) != Qt.Checked:
                    continue
                value = child.data(0, Qt.UserRole)
                label = f"{root.text(0)} / {child.text(0)}"
                checked.append((value, label))
        return checked


class PcaAnalysisDialog(QDialog):
    """Dialog for Principal Component Analysis."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("Principal Component Analysis (PCA)")
        self.setMinimumWidth(760)
        self.setMinimumHeight(520)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        content_layout = QHBoxLayout()
        left_layout = QVBoxLayout()
        right_layout = QVBoxLayout()

        # --- Input layer selection ---
        input_group = QGroupBox("Input Data")
        input_layout = QVBoxLayout()

        # Layer selection
        layer_layout = QHBoxLayout()
        self.layer_combo = QgsMapLayerComboBox()
        self.layer_combo.setFilters(
            QgsMapLayerProxyModel.RasterLayer | QgsMapLayerProxyModel.VectorLayer
        )
        self.layer_combo.layerChanged.connect(self._on_layer_changed)
        layer_layout.addWidget(self.layer_combo)
        input_layout.addLayout(layer_layout)

        input_group.setLayout(input_layout)
        left_layout.addWidget(input_group)

        # --- Band / Attribute selection ---
        band_group = QGroupBox("Bands / Attributes for PCA")
        band_layout = QVBoxLayout()
        band_layout.addWidget(QLabel("Selected Bands or Attributes"))

        band_btn_layout = QHBoxLayout()
        self.add_band_btn = QPushButton("Add")
        self.add_band_btn.clicked.connect(self._open_band_attribute_picker)
        self.remove_band_btn = QPushButton("Remove")
        self.remove_band_btn.clicked.connect(self._remove_selected_items)
        band_btn_layout.addWidget(self.add_band_btn)
        band_btn_layout.addWidget(self.remove_band_btn)
        band_btn_layout.addStretch()
        band_layout.addLayout(band_btn_layout)

        self.selected_band_list = QListWidget()
        self.selected_band_list.setSelectionMode(QAbstractItemView.MultiSelection)
        band_layout.addWidget(self.selected_band_list)

        band_group.setLayout(band_layout)
        left_layout.addWidget(band_group)

        # --- PCA options ---
        options_group = QGroupBox("PCA Options")
        options_layout = QGridLayout()

        options_layout.addWidget(QLabel("Component Selection Mode"), 0, 0)
        self.n_components_mode_combo = QComboBox()
        for display, value in [
            ("Auto", "None"),
            ("Fixed Count", "int"),
            ("Variance Ratio", "float(0<n<1)"),
        ]:
            self.n_components_mode_combo.addItem(display, value)
        options_layout.addWidget(self.n_components_mode_combo, 0, 1)

        options_layout.addWidget(QLabel("Component Value"), 1, 0)
        self.n_components_value_edit = QLineEdit("0.95")
        self.n_components_value_edit.setPlaceholderText("Value")
        options_layout.addWidget(self.n_components_value_edit, 1, 1)

        self.standardize_check = QCheckBox("Enable Whiten")
        self.standardize_check.setChecked(False)
        options_layout.addWidget(self.standardize_check, 2, 0, 1, 2)

        options_layout.addWidget(QLabel("Copy Input Data"), 3, 0)
        self.copy_check = QCheckBox()
        self.copy_check.setChecked(True)
        options_layout.addWidget(self.copy_check, 3, 1)

        options_layout.addWidget(QLabel("SVD Solver"), 4, 0)
        self.svd_solver_combo = QComboBox()
        for display, value in [
            ("Auto", "auto"),
            ("Full SVD", "full"),
            ("Covariance Eigh", "covariance_eigh"),
            ("ARPACK", "arpack"),
            ("Randomized SVD", "randomized"),
        ]:
            self.svd_solver_combo.addItem(display, value)
        options_layout.addWidget(self.svd_solver_combo, 4, 1)

        options_layout.addWidget(QLabel("Tolerance"), 5, 0)
        self.tol_spin = QDoubleSpinBox()
        self.tol_spin.setDecimals(6)
        self.tol_spin.setRange(0.0, 999999.0)
        self.tol_spin.setValue(0.0)
        options_layout.addWidget(self.tol_spin, 5, 1)

        options_layout.addWidget(QLabel("Iterated Power"), 6, 0)
        self.iterated_power_edit = QLineEdit()
        options_layout.addWidget(self.iterated_power_edit, 6, 1)

        options_layout.addWidget(QLabel("Oversamples"), 7, 0)
        self.n_oversamples_spin = QSpinBox()
        self.n_oversamples_spin.setRange(1, 999999)
        self.n_oversamples_spin.setValue(10)
        options_layout.addWidget(self.n_oversamples_spin, 7, 1)

        options_layout.addWidget(QLabel("Power Iteration Normalizer"), 8, 0)
        self.power_iteration_normalizer_combo = QComboBox()
        for display, value in [
            ("Auto", "auto"),
            ("QR", "QR"),
            ("LU", "LU"),
            ("None", "none"),
        ]:
            self.power_iteration_normalizer_combo.addItem(display, value)
        options_layout.addWidget(self.power_iteration_normalizer_combo, 8, 1)

        options_layout.addWidget(QLabel("Random State"), 9, 0)
        self.random_state_spin = QSpinBox()
        self.random_state_spin.setRange(0, 999999)
        self.random_state_spin.setValue(0)
        options_layout.addWidget(self.random_state_spin, 9, 1)

        self.n_components_mode_combo.currentIndexChanged.connect(self._on_n_components_mode_changed)
        self.svd_solver_combo.currentIndexChanged.connect(self._update_solver_dependent_ui)

        options_group.setLayout(options_layout)
        right_layout.addWidget(options_group)

        resampling_group = QGroupBox("Raster Resampling")
        resampling_layout = QHBoxLayout()
        self.resampling_combo = QComboBox()
        self.resampling_combo.addItems(["Nearest Neighbor", "Bilinear", "Bicubic"])
        resampling_layout.addWidget(self.resampling_combo)
        resampling_group.setLayout(resampling_layout)
        right_layout.addWidget(resampling_group)
        self.resampling_group = resampling_group

        # --- Output settings ---
        output_group = QGroupBox("Output")
        output_layout = QVBoxLayout()

        out_file_layout = QHBoxLayout()
        self.output_file = QgsFileWidget()
        self.output_file.setStorageMode(QgsFileWidget.SaveFile)
        self.output_file.setFilter("GeoTIFF (*.tif);;GeoPackage (*.gpkg)")
        out_file_layout.addWidget(self.output_file)
        output_layout.addLayout(out_file_layout)

        output_group.setLayout(output_layout)
        left_layout.addWidget(output_group)

        additional_output_group = QGroupBox("Additional CSV Output")
        additional_output_layout = QVBoxLayout()

        self.include_components_check = QCheckBox("Output Components")
        self.include_components_check.setChecked(True)
        additional_output_layout.addWidget(self.include_components_check)

        self.include_mean_check = QCheckBox("Output Mean")
        self.include_mean_check.setChecked(True)
        additional_output_layout.addWidget(self.include_mean_check)

        additional_output_group.setLayout(additional_output_layout)
        left_layout.addWidget(additional_output_group)

        left_layout.addStretch()
        right_layout.addStretch()
        content_layout.addLayout(left_layout, 1)
        content_layout.addLayout(right_layout, 1)
        layout.addLayout(content_layout)

        # --- Buttons ---
        btn_layout = QHBoxLayout()
        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self._run)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        btn_layout.addStretch()
        btn_layout.addWidget(self.run_btn)
        btn_layout.addWidget(self.close_btn)
        layout.addLayout(btn_layout)

        # Initialize band list
        self._on_layer_changed(self.layer_combo.currentLayer())
        self._on_n_components_mode_changed(self.n_components_mode_combo.currentIndex())
        self._update_solver_dependent_ui()

    def _on_n_components_mode_changed(self, index):
        mode = self.n_components_mode_combo.currentData()
        needs_value = mode in ("int", "float(0<n<1)")
        self.n_components_value_edit.setEnabled(needs_value)
        if mode == "None":
            self.n_components_value_edit.clear()
        elif self.n_components_value_edit.text().strip() == "":
            self.n_components_value_edit.setText("0.95" if mode == "float(0<n<1)" else "1")

    def _update_solver_dependent_ui(self):
        solver = self.svd_solver_combo.currentData()
        is_arpack = solver == "arpack"
        is_randomized = solver == "randomized"
        self.tol_spin.setEnabled(is_arpack)
        self.iterated_power_edit.setEnabled(is_randomized)
        self.n_oversamples_spin.setEnabled(is_randomized)
        self.power_iteration_normalizer_combo.setEnabled(is_randomized)

    def _on_layer_changed(self, layer):
        self.selected_band_list.clear()
        self.resampling_group.setEnabled(isinstance(layer, QgsRasterLayer))
        self._update_output_file_filter(layer)

    def _update_output_file_filter(self, layer):
        output_filter, required_ext = self._output_file_spec(layer)
        self.output_file.setFilter(output_filter)

        output_path = self.output_file.filePath()
        if not output_path:
            return
        base, ext = os.path.splitext(output_path)
        if ext.lower() != required_ext:
            self.output_file.setFilePath(base + required_ext)

    def _get_selected_items(self):
        return [self.selected_band_list.item(i).data(Qt.UserRole) for i in range(self.selected_band_list.count())]

    def _get_selected_item_labels(self):
        return [self.selected_band_list.item(i).text() for i in range(self.selected_band_list.count())]

    def _open_band_attribute_picker(self):
        layer = self.layer_combo.currentLayer()
        if layer is None:
            QMessageBox.warning(self, "Warning", "Please select an input layer.")
            return

        already_selected = set(self._get_selected_items())
        dlg = _BandAttributePickerDialog(layer, already_selected, self)
        if dlg.exec_() != QDialog.Accepted:
            return

        self.selected_band_list.clear()
        for value, label in dlg.get_checked_items():
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, value)
            self.selected_band_list.addItem(item)

    def _remove_selected_items(self):
        rows = sorted((self.selected_band_list.row(item) for item in self.selected_band_list.selectedItems()), reverse=True)
        for row in rows:
            self.selected_band_list.takeItem(row)

    def _run(self):
        layer = self.layer_combo.currentLayer()
        if layer is None:
            QMessageBox.warning(self, "Warning", "Please select an input layer.")
            return

        selected = self._get_selected_items()
        if len(selected) < 2:
            QMessageBox.warning(self, "Warning", "Please select at least 2 bands or attributes for PCA.")
            return

        output_path = self.output_file.filePath()
        if not output_path:
            QMessageBox.warning(self, "Warning", "Please specify an output file.")
            return
        output_path = self._normalized_output_path(layer, output_path)
        self.output_file.setFilePath(output_path)
        log_path = self._log_file_path(output_path)

        if not ensure_sklearn_environment(self):
            return

        cursor_overridden = False
        QApplication.setOverrideCursor(Qt.WaitCursor)
        cursor_overridden = True

        def restore_cursor():
            nonlocal cursor_overridden
            if cursor_overridden:
                QApplication.restoreOverrideCursor()
                cursor_overridden = False

        try:
            n_components = self._parse_n_components()
            self._log_run_settings(layer, selected, output_path, n_components, log_path)

            if isinstance(layer, QgsRasterLayer):
                data, valid_mask = self._read_raster_data(layer, selected)
            else:
                data = self._read_vector_data(layer, selected)

            if data is None or len(data) == 0:
                QMessageBox.warning(self, "Warning", "No valid data found.")
                return

            scores, eigenvectors, mean_values, pca_model = self._perform_pca(data, n_components)

            if isinstance(layer, QgsRasterLayer):
                self._write_raster_output(layer, selected, scores, valid_mask, output_path)
            else:
                self._write_vector_output(layer, scores, output_path)
            
            csv_paths = []
            output_names = self._get_selected_output_names()
            if (
                self.include_components_check.isChecked()
                or self.include_mean_check.isChecked()
            ):
                csv_paths = self._write_additional_csv_output(
                    output_path,
                    output_names,
                    eigenvectors,
                    mean_values,
                )

            self._log_run_results(layer, output_path, csv_paths, pca_model, log_path)

            if isinstance(layer, QgsRasterLayer):
                self.iface.addRasterLayer(output_path, os.path.basename(output_path))
            else:
                self.iface.addVectorLayer(output_path, os.path.basename(output_path), "ogr")

            success_message = f"PCA complete.\nOutput: {output_path}\nLog: {log_path}"
            if csv_paths:
                success_message += "\nCSV Output:\n" + "\n".join(csv_paths)

            restore_cursor()
            QMessageBox.information(self, "Success", success_message)

        except ImportError as e:
            restore_cursor()
            QMessageBox.critical(self, "Error", f"Required library not found: {e}\n\n"
                                 "Please check the QGIS-side dependencies and the dedicated Python environment.")
        except Exception as e:
            restore_cursor()
            error_message = str(e)
            for parameter, label in (
                ("n_components", "Component Value"),
                ("svd_solver", "SVD Solver"),
                ("n_samples", "number of valid data samples"),
                ("n_features", "number of selected bands or attributes"),
            ):
                error_message = error_message.replace(parameter, label)
            QMessageBox.critical(self, "Error", f"PCA failed:\n{error_message}")
        finally:
            restore_cursor()

    def _normalized_output_path(self, layer, output_path):
        _output_filter, required_ext = self._output_file_spec(layer)
        base, ext = os.path.splitext(output_path)
        if ext.lower() == required_ext:
            return output_path
        return base + required_ext

    def _output_file_spec(self, layer):
        ext = self._layer_source_ext(layer)
        if isinstance(layer, QgsRasterLayer):
            required_ext = ext if ext else ".tif"
            return f"Same as input (*{required_ext})", required_ext
        if isinstance(layer, QgsVectorLayer) and ext == ".shp":
            return "ESRI Shapefile (*.shp)", ".shp"
        if isinstance(layer, QgsVectorLayer) and ext:
            return f"Same as input (*{ext})", ext
        return "GeoPackage (*.gpkg)", ".gpkg"

    def _layer_source_ext(self, layer):
        if layer is None:
            return ""
        uri = layer.dataProvider().dataSourceUri()
        if "|" in uri:
            uri = uri.split("|", 1)[0]
        return os.path.splitext(uri)[1].lower()

    def _log_file_path(self, output_path):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base_path = os.path.splitext(output_path)[0]
        return f"{base_path}_pca_log_{timestamp}.log"

    def _write_log(self, log_path, message, timestamp=False):
        if timestamp:
            message = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        with open(log_path, "a", encoding="utf-8") as file_obj:
            file_obj.write(message + "\n")

    def _log_run_settings(self, layer, selected, output_path, n_components, log_path):
        selected_names = self._get_selected_output_names()
        self._write_log(log_path, "=== Run started ===", timestamp=True)
        self._write_log(log_path, "--- Parameters ---")
        self._write_log(log_path, f"  n_components                 : {n_components}  # int=component count / float=explained variance ratio / None=all components")
        self._write_log(log_path, f"  whiten                       : {self.standardize_check.isChecked()}")
        self._write_log(log_path, f"  copy                         : {self.copy_check.isChecked()}")
        self._write_log(log_path, f"  svd_solver                   : {self.svd_solver_combo.currentData()}")
        self._write_log(log_path, f"  tol                          : {self.tol_spin.value()}  # used only for arpack")
        self._write_log(log_path, f"  iterated_power               : {self.iterated_power_edit.text().strip() or 'auto'}  # used only for randomized")
        self._write_log(log_path, f"  n_oversamples                : {self.n_oversamples_spin.value()}  # used only for randomized")
        self._write_log(log_path, f"  power_iteration_normalizer   : {self.power_iteration_normalizer_combo.currentData()}  # used only for randomized")
        self._write_log(log_path, f"  random_state                 : {self.random_state_spin.value()}")
        self._write_log(log_path, "")
        self._write_log(log_path, "  [Output options]")
        self._write_log(log_path, f"  output_components            : {self.include_components_check.isChecked()}  # principal component vectors")
        self._write_log(log_path, f"  output_mean                  : {self.include_mean_check.isChecked()}  # mean value for each band or attribute")
        self._write_log(log_path, "")
        self._write_log(log_path, "  [Input data]")
        if isinstance(layer, QgsRasterLayer):
            input_bands = [band_idx for _layer_id, band_idx in selected]
            self._write_log(log_path, f"  input_band                   : {input_bands}")
        else:
            self._write_log(log_path, f"  columns_to_use               : {selected_names}")
        self._write_log(log_path, "")

    def _log_run_results(self, layer, output_path, csv_paths, pca_model, log_path):
        cumulative = pca_model.explained_variance_ratio_.cumsum()
        self._write_log(log_path, "  [Results]")
        self._write_log(log_path, f"  PC count                     : {pca_model.n_components_}")
        self._write_log(log_path, f"  Cumulative explained variance: {cumulative[-1]:.4f}")
        output_label = "Raster output" if isinstance(layer, QgsRasterLayer) else "Vector output"
        self._write_log(log_path, f"  {output_label}                   : {output_path}")
        self._write_log(log_path, "")
        self._write_log(log_path, "  Statistics")
        self._write_log(log_path, f"  n_components_               : {pca_model.n_components_}")
        self._write_log(log_path, f"  noise_variance_             : {pca_model.noise_variance_:.6f}")
        self._write_log(log_path, "  [Explained variance by PC]")
        for i in range(pca_model.n_components_):
            self._write_log(
                log_path,
                f"    PC{i + 1:3d}: explained_variance_ratio={pca_model.explained_variance_ratio_[i]:.4f}  "
                f"cumulative={cumulative[i]:.4f}  variance={pca_model.explained_variance_[i]:.4f}  "
                f"singular_value={pca_model.singular_values_[i]:.4f}"
            )
        for csv_path in csv_paths:
            csv_name = os.path.basename(csv_path)
            if csv_name.endswith("_pca_components.csv"):
                self._write_log(log_path, f"  Principal component vectors  : {csv_path}")
            elif csv_name.endswith("_pca_mean.csv"):
                self._write_log(log_path, f"  Mean values                  : {csv_path}")
        self._write_log(log_path, "=" * 60)
        self._write_log(log_path, "Completed", timestamp=True)

    def _read_raster_data(self, input_layer, selected_specs):
        """Read selected raster bands and prepare valid pixel data for PCA."""
        base_path = self._raster_source_path(input_layer)
        if not base_path:
            raise RuntimeError(f"Raster source path is not available: {input_layer.name()}")
        with rasterio.open(base_path) as base_src:
            width = base_src.width
            height = base_src.height
            target_transform = base_src.transform
            target_crs = base_src.crs
            self._raster_nodata = base_src.nodata

        arrays = []
        for layer_id, band_idx in selected_specs:
            layer = QgsProject.instance().mapLayer(layer_id)
            if layer is None or not isinstance(layer, QgsRasterLayer):
                raise RuntimeError("Selected layer is not available as raster.")
            arr = self._read_raster_band_array(
                layer, band_idx, target_transform, target_crs, width, height
            )
            arrays.append(arr)

        data = np.column_stack(arrays)
        self._raster_shape = (height, width)

        valid_mask = ~np.any(np.isnan(data), axis=1)
        data_valid = data[valid_mask]

        return data_valid, valid_mask

    def _read_raster_band_array(self, layer, band_idx, target_transform, target_crs, target_width, target_height):
        """Align the band to the reference grid and read a flat array in native storage order.
        Reading with rasterio in native order, as in the reference notebook and clustering.py,
        preserves PCA sample order so mean_/components_ match the example. Invalid pixels are NaN. """
        source_path = self._raster_source_path(layer)
        if not source_path:
            raise RuntimeError(f"Raster source path is not available: {layer.name()}")

        resample_map = {
            "Nearest Neighbor": Resampling.nearest,
            "Bilinear": Resampling.bilinear,
            "Bicubic": Resampling.cubic,
        }

        with rasterio.open(source_path) as src:
            same_grid = (
                src.width == target_width
                and src.height == target_height
                and src.transform == target_transform
                and src.crs == target_crs
            )
            if same_grid:
                array = src.read(band_idx).astype(np.float32)
                if src.nodata is not None:
                    array[array == src.nodata] = np.nan
                return array.reshape(-1)

            destination = np.full((target_height, target_width), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(src, band_idx),
                destination=destination,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=target_transform,
                dst_crs=target_crs,
                dst_nodata=np.nan,
                resampling=resample_map[self.resampling_combo.currentText()],
            )
            return destination.reshape(-1)

    def _raster_source_path(self, layer):
        """Get the underlying file path of the raster layer."""
        source = layer.source()
        if "|" in source:
            source = source.split("|", 1)[0]
        return source if os.path.exists(source) else ""

    def _read_vector_data(self, input_layer, selected_specs):
        """Read selected numeric attributes and prepare data for PCA."""
        base_features = list(input_layer.getFeatures())
        n_features = len(base_features)
        columns = []

        for layer_id, field_name in selected_specs:
            layer = QgsProject.instance().mapLayer(layer_id)
            if layer_id != input_layer.id():
                raise RuntimeError(f"Selected attribute must belong to the input layer.")
            if layer is None or not isinstance(layer, QgsVectorLayer):
                raise RuntimeError("Selected attribute must belong to the input layer.")
            if layer.fields().indexFromName(field_name) < 0:
                raise RuntimeError(f"Field not found: {layer.name()} / {field_name}")

            layer_features = list(layer.getFeatures())
            col = np.zeros(n_features, dtype=float)
            for i, feat in enumerate(layer_features):
                val = feat[field_name]
                col[i] = np.nan if val is None else float(val)
            columns.append(col)

        data = np.column_stack(columns)
        return data

    def _parse_n_components(self):
        """Retrieve, validate, and return the specified n_components value."""
        mode = self.n_components_mode_combo.currentData()
        value_text = self.n_components_value_edit.text().strip()
        if mode == "None":
            return None
        if value_text == "":
            raise ValueError("Component Value is required.")
        if mode == "int":
            try:
                value = int(value_text)
            except ValueError as e:
                raise ValueError("Component Value must be an integer when Component Selection Mode is Fixed Count.") from e
            if value < 1:
                raise ValueError("Component Value must be at least 1 when Component Selection Mode is Fixed Count.")
            return value

        try:
            value = float(value_text)
        except ValueError as e:
            raise ValueError("Component Value must be numeric when Component Selection Mode is Variance Ratio.") from e
        if not (0.0 < value < 1.0):
            raise ValueError("Component Value must be greater than 0 and less than 1 when Component Selection Mode is Variance Ratio.")
        return value

    def _perform_pca(self, data, n_components):
        """Run PCA with the parameters from the UI."""
        iterated_power_text = self.iterated_power_edit.text().strip()
        iterated_power = "auto" if iterated_power_text == "" or iterated_power_text.lower() == "auto" else int(iterated_power_text)
        return perform_pca(
            data,
            {
                "n_components": n_components,
                "whiten": self.standardize_check.isChecked(),
                "copy": self.copy_check.isChecked(),
                "svd_solver": self.svd_solver_combo.currentData(),
                "tol": self.tol_spin.value(),
                "iterated_power": iterated_power,
                "n_oversamples": self.n_oversamples_spin.value(),
                "power_iteration_normalizer": self.power_iteration_normalizer_combo.currentData(),
                "random_state": self.random_state_spin.value(),
            },
        )

    def _write_raster_output(self, source_layer, band_indices, scores, valid_mask, output_path):
        """Export PCA scores as a multiband raster."""
        height, width = self._raster_shape
        n_pixels = height * width
        n_components = scores.shape[1]

        source_path = self._raster_source_path(source_layer)
        if not source_path:
            raise RuntimeError(f"Raster source path is not available: {source_layer.name()}")

        with rasterio.open(source_path) as src:
            profile = src.profile.copy()

        nodata = getattr(self, "_raster_nodata", None)
        fill_value = nodata if nodata is not None else np.nan
        # Input is read in native storage order with rasterio, so writing with its
        # original transform preserves orientation. Both south-up and north-up inputs
        # retain their order and transform, preventing a flip at latitude zero.
        profile.update(
            dtype="float32",
            count=n_components,
            height=height,
            width=width,
            nodata=nodata,
        )

        pc_arrays = []
        for comp in range(n_components):
            full_array = np.full(n_pixels, fill_value, dtype=np.float32)
            score_idx_arr = 0
            for i in range(n_pixels):
                if valid_mask[i]:
                    full_array[i] = scores[score_idx_arr, comp]
                    score_idx_arr += 1
            pc_arrays.append(full_array.reshape(height, width))

        with rasterio.open(output_path, "w", **profile) as dst:
            for comp, pc_array in enumerate(pc_arrays, start=1):
                dst.write(pc_array, comp)
                dst.set_band_description(comp, f"PC{comp}")

    def _write_vector_output(self, source_layer, scores, output_path):
        """Export PCA scores as a vector layer."""
        n_components = scores.shape[1]

        fields = source_layer.fields()
        for i in range(n_components):
            fields.append(QgsField(f"PC{i + 1}", 6))  # QVariant.Double = 6

        options = QgsVectorFileWriter.SaveVectorOptions()
        options.driverName = self._driver_name_for_vector_path(output_path)
        options.fileEncoding = "UTF-8"
        output_ext = os.path.splitext(output_path)[1].lower()
        if (
            output_ext == ".gpkg"
            and os.path.exists(output_path)
            and hasattr(QgsVectorFileWriter, "CreateOrOverwriteLayer")
        ):
            options.actionOnExistingFile = QgsVectorFileWriter.CreateOrOverwriteLayer
            options.layerName = os.path.splitext(os.path.basename(output_path))[0]
        elif hasattr(QgsVectorFileWriter, "CreateOrOverwriteFile"):
            options.actionOnExistingFile = QgsVectorFileWriter.CreateOrOverwriteFile

        transform_context = QgsProject.instance().transformContext()
        writer = QgsVectorFileWriter.create(
            output_path, fields, source_layer.wkbType(),
            source_layer.crs(), transform_context, options
        )

        for feature_index, feat in enumerate(source_layer.getFeatures()):
            new_feat = QgsFeature(fields)
            new_feat.setGeometry(feat.geometry())
            for field in source_layer.fields():
                new_feat[field.name()] = feat[field.name()]

            for i in range(n_components):
                new_feat[f"PC{i + 1}"] = float(scores[feature_index, i])

            writer.addFeature(new_feat)

        del writer

    def _driver_name_for_vector_path(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        if hasattr(QgsVectorFileWriter, "driverForExtension"):
            driver_name = QgsVectorFileWriter.driverForExtension(ext.lstrip("."))
            if driver_name:
                return driver_name

        driver_by_ext = {
            ".shp": "ESRI Shapefile",
            ".gpkg": "GPKG",
            ".geojson": "GeoJSON",
            ".json": "GeoJSON",
            ".sqlite": "SQLite",
            ".kml": "KML",
            ".tab": "MapInfo File",
        }
        return driver_by_ext.get(ext, "GPKG")

    def _get_selected_output_names(self):
        names = []
        for layer_id, item_value in self._get_selected_items():
            if isinstance(item_value, int):
                names.append(f"band{item_value}")
            else:
                names.append(str(item_value))
        return names

    def _write_additional_csv_output(self, output_path, selected_names, eigenvectors, mean_values):
        output_dir = os.path.dirname(output_path)
        output_name = os.path.splitext(os.path.basename(output_path))[0]
        csv_paths = []

        # Convert NumPy scalars directly with str(), retaining float32 for float32 input.
        # float() and f-string {value}/format() promote float32 to float64, producing
        # extra digits such as 0.24723215401172638 instead of 0.24723215, which differ
        # from the example's pandas to_csv output (the shortest round-trip form per dtype).
        if self.include_components_check.isChecked():
            components_path = os.path.join(output_dir, f"{output_name}_pca_components.csv")
            with open(components_path, "w") as f:
                f.write("," + ",".join(selected_names) + "\n")
                for i in range(eigenvectors.shape[0]):
                    values = ",".join(str(value) for value in eigenvectors[i])
                    f.write(f"PC{i + 1},{values}\n")
            csv_paths.append(components_path)

        if self.include_mean_check.isChecked():
            mean_path = os.path.join(output_dir, f"{output_name}_pca_mean.csv")
            with open(mean_path, "w") as f:
                f.write("band,mean\n")
                for item_name, value in zip(selected_names, mean_values):
                    f.write(f"{item_name},{str(value)}\n")
            csv_paths.append(mean_path)
        return csv_paths
