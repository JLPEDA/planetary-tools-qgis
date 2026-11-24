"""
Clustering Analysis Module - Feature 11
K-means, X-means, G-means clustering for raster and vector data.
"""

import csv
import datetime
import os
import numpy as np
import rasterio
from qgis.PyQt.QtWidgets import QApplication
from rasterio.enums import Resampling
from rasterio.warp import reproject
from ..utils.sklearn_runtime import standardize
from ..utils.sklearn_environment_dialog import ensure_sklearn_environment
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QSpinBox, QPushButton, QGroupBox, QCheckBox, QDoubleSpinBox,
    QListWidget, QListWidgetItem, QAbstractItemView, QMessageBox, QSizePolicy,
    QTreeWidget, QTreeWidgetItem, QTabWidget, QWidget, QLineEdit
)
from PyQt5.QtCore import Qt, QVariant
from qgis.core import (
    QgsProject, QgsMapLayerProxyModel, QgsRasterLayer, QgsVectorLayer,
    QgsField, QgsFeature, QgsVectorFileWriter,
)
from qgis.gui import QgsMapLayerComboBox, QgsFileWidget

from ..core.clustering_analysis import perform_clustering


class _BandAttributePickerDialog(QDialog):
    """Picker dialog that shows bands/attributes in a layer-tree style."""

    def __init__(self, input_layer, selected_values, parent=None):
        super().__init__(parent)
        self._input_layer = input_layer
        self._selected_values = selected_values
        self.setWindowTitle("Select Bands / Attributes")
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


class ClusteringDialog(QDialog):
    """Dialog for clustering analysis (K-means, X-means, G-means)."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("Cluster Analysis")
        self.setMinimumWidth(520)
        self.resize(920, 560)
        self.setMinimumHeight(380)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        self.algo_tabs = QTabWidget()
        self.tab_configs = {}
        for algo_name in ("K-means", "X-means", "G-means"):
            page = self._build_algo_page(algo_name)
            self.algo_tabs.addTab(page, algo_name)
        layout.addWidget(self.algo_tabs)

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

    def _build_algo_page(self, algo_name):
        page = QWidget()
        page_layout = QHBoxLayout(page)
        page_layout.setContentsMargins(8, 8, 8, 8)
        page_layout.setSpacing(8)

        left_layout = QVBoxLayout()
        left_layout.setAlignment(Qt.AlignTop)
        right_layout = QVBoxLayout()
        right_layout.setAlignment(Qt.AlignTop)

        input_group = QGroupBox("Input Data")
        input_layout = QVBoxLayout()
        layer_layout = QHBoxLayout()
        layer_combo = QgsMapLayerComboBox()
        layer_combo.setFilters(QgsMapLayerProxyModel.RasterLayer | QgsMapLayerProxyModel.VectorLayer)
        layer_combo.layerChanged.connect(lambda layer, name=algo_name: self._on_layer_changed(name, layer))
        layer_layout.addWidget(layer_combo)
        input_layout.addLayout(layer_layout)
        input_group.setLayout(input_layout)
        left_layout.addWidget(input_group)

        band_group = QGroupBox("Bands / Attributes")
        band_layout = QVBoxLayout()
        band_layout.addWidget(QLabel("Selected Bands or Attributes"))
        band_btn_layout = QHBoxLayout()
        add_band_btn = QPushButton("Add")
        add_band_btn.clicked.connect(lambda _checked=False, name=algo_name: self._open_band_attribute_picker(name))
        remove_band_btn = QPushButton("Remove")
        remove_band_btn.clicked.connect(lambda _checked=False, name=algo_name: self._remove_selected_items(name))
        band_btn_layout.addWidget(add_band_btn)
        band_btn_layout.addWidget(remove_band_btn)
        band_btn_layout.addStretch()
        band_layout.addLayout(band_btn_layout)
        selected_band_list = QListWidget()
        selected_band_list.setSelectionMode(QAbstractItemView.MultiSelection)
        selected_band_list.setFixedHeight(90)
        band_layout.addWidget(selected_band_list)
        band_layout.addStretch()
        band_group.setLayout(band_layout)
        band_group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        left_layout.addWidget(band_group)

        output_group = QGroupBox("Cluster Output")
        output_layout = QVBoxLayout()
        out_file_layout = QHBoxLayout()
        output_file = QgsFileWidget()
        output_file.setStorageMode(QgsFileWidget.SaveFile)
        output_line_edit = output_file.findChild(QLineEdit)
        if output_line_edit is not None:
            output_line_edit.setReadOnly(True)
        out_file_layout.addWidget(output_file)
        output_layout.addLayout(out_file_layout)
        output_group.setLayout(output_layout)
        left_layout.addWidget(output_group)

        resampling_group = QGroupBox("Raster Resampling")
        resampling_layout = QHBoxLayout()
        resampling_combo = QComboBox()
        resampling_combo.addItems(["Nearest Neighbor", "Bilinear", "Bicubic"])
        resampling_layout.addWidget(resampling_combo)
        resampling_group.setLayout(resampling_layout)
        left_layout.addWidget(resampling_group)

        settings_group = QGroupBox("Parameters")
        settings_layout = QVBoxLayout()
        use_scaler_check = QCheckBox("Enable Standardization")

        random_state_row = QHBoxLayout()
        random_state_row.addWidget(QLabel("Random State"))
        random_state_spin = QSpinBox()
        random_state_spin.setMinimum(-1)
        random_state_spin.setMaximum(999999)
        random_state_spin.setValue(0)
        random_state_spin.setSpecialValueText("None")
        random_state_row.addWidget(random_state_spin)

        candidates_row = QHBoxLayout()
        candidates_row.addWidget(QLabel("Candidates"))
        candidates_spin = QSpinBox()
        candidates_spin.setMinimum(1)
        candidates_spin.setMaximum(100)
        candidates_spin.setValue(1)
        candidates_row.addWidget(candidates_spin)

        ccore_check = QCheckBox("Use CCORE")
        ccore_check.setChecked(True)

        tolerance_row = QHBoxLayout()
        tolerance_row.addWidget(QLabel("Tolerance"))
        tolerance_spin = QDoubleSpinBox()
        tolerance_spin.setDecimals(6)
        tolerance_spin.setMinimum(0.0)
        tolerance_spin.setMaximum(1000.0)
        tolerance_spin.setSingleStep(0.01)
        tolerance_spin.setValue(0.25)
        tolerance_row.addWidget(tolerance_spin)
        ui = {
            "layer_combo": layer_combo,
            "selected_band_list": selected_band_list,
            "resampling_group": resampling_group,
            "resampling_combo": resampling_combo,
            "output_file": output_file,
            "use_scaler_check": use_scaler_check,
            "random_state_spin": random_state_spin,
            "candidates_spin": candidates_spin,
            "ccore_check": ccore_check,
            "tolerance_spin": tolerance_spin,
        }

        if algo_name == "K-means":
            cluster_row = QHBoxLayout()
            cluster_row.addWidget(QLabel("Cluster Count"))
            cluster_spin = QSpinBox()
            cluster_spin.setMinimum(2)
            cluster_spin.setMaximum(100)
            cluster_spin.setValue(15)
            cluster_row.addWidget(cluster_spin)
            settings_layout.addLayout(cluster_row)

            max_iter_row = QHBoxLayout()
            max_iter_row.addWidget(QLabel("Max Iterations"))
            max_iter_spin = QSpinBox()
            max_iter_spin.setMinimum(1)
            max_iter_spin.setMaximum(100000)
            max_iter_spin.setValue(10)
            max_iter_row.addWidget(max_iter_spin)
            settings_layout.addLayout(max_iter_row)

            settings_layout.addLayout(tolerance_row)
            settings_layout.addWidget(ccore_check)

            metric_row = QHBoxLayout()
            metric_row.addWidget(QLabel("Distance Metric"))
            metric_combo = QComboBox()
            for display, value in [
                ("Euclidean", "euclidean"),
                ("Squared Euclidean", "euclidean_square"),
                ("Manhattan", "manhattan"),
                ("Chebyshev", "chebyshev"),
                ("Minkowski", "minkowski"),
            ]:
                metric_combo.addItem(display, value)
            metric_combo.setCurrentIndex(metric_combo.findData("euclidean_square"))
            metric_row.addWidget(metric_combo)
            settings_layout.addLayout(metric_row)

            settings_layout.addWidget(use_scaler_check)
            settings_layout.addLayout(random_state_row)
            settings_layout.addLayout(candidates_row)

            output_evolution_check = QCheckBox("Export Cluster Centers")
            output_evolution_check.setChecked(True)
            settings_layout.addWidget(output_evolution_check)

            ui.update({
                "cluster_spin": cluster_spin,
                "max_iter_spin": max_iter_spin,
                "metric_combo": metric_combo,
                "output_evolution_check": output_evolution_check,
            })

        elif algo_name == "X-means":
            k_init_row = QHBoxLayout()
            k_init_row.addWidget(QLabel("Initial Cluster Count"))
            k_init_spin = QSpinBox()
            k_init_spin.setMinimum(1)
            k_init_spin.setMaximum(100)
            k_init_spin.setValue(2)
            k_init_row.addWidget(k_init_spin)
            settings_layout.addLayout(k_init_row)

            use_initial_centers_check = QCheckBox("Use Initial Centers")
            use_initial_centers_check.setChecked(True)
            settings_layout.addWidget(use_initial_centers_check)

            max_cluster_row = QHBoxLayout()
            max_cluster_row.addWidget(QLabel("Max Cluster Count"))
            max_cluster_spin = QSpinBox()
            max_cluster_spin.setMinimum(2)
            max_cluster_spin.setMaximum(100)
            max_cluster_spin.setValue(20)
            max_cluster_row.addWidget(max_cluster_spin)
            settings_layout.addLayout(max_cluster_row)

            settings_layout.addLayout(tolerance_row)
            settings_layout.addWidget(ccore_check)

            criterion_row = QHBoxLayout()
            criterion_row.addWidget(QLabel("Criterion Type"))
            criterion_combo = QComboBox()
            criterion_combo.addItems(["BIC", "MNDL"])
            criterion_combo.currentIndexChanged.connect(lambda index, name=algo_name: self._on_criterion_changed(name, index))
            criterion_row.addWidget(criterion_combo)
            settings_layout.addLayout(criterion_row)

            repeat_row = QHBoxLayout()
            repeat_row.addWidget(QLabel("Repeat"))
            repeat_spin = QSpinBox()
            repeat_spin.setMinimum(1)
            repeat_spin.setMaximum(100000)
            repeat_spin.setValue(1)
            repeat_row.addWidget(repeat_spin)
            settings_layout.addLayout(repeat_row)

            metric_row = QHBoxLayout()
            metric_row.addWidget(QLabel("Distance Metric"))
            metric_combo = QComboBox()
            for display, value in [
                ("Euclidean", "euclidean"),
                ("Squared Euclidean", "euclidean_square"),
                ("Manhattan", "manhattan"),
                ("Chebyshev", "chebyshev"),
                ("Minkowski", "minkowski"),
            ]:
                metric_combo.addItem(display, value)
            metric_combo.setCurrentIndex(metric_combo.findData("euclidean_square"))
            metric_row.addWidget(metric_combo)
            settings_layout.addLayout(metric_row)

            alpha_beta_row = QHBoxLayout()
            alpha_label = QLabel("Alpha")
            alpha_beta_row.addWidget(alpha_label)
            alpha_spin = QDoubleSpinBox()
            alpha_spin.setDecimals(6)
            alpha_spin.setMinimum(0.0)
            alpha_spin.setMaximum(10.0)
            alpha_spin.setSingleStep(0.1)
            alpha_spin.setValue(0.9)
            alpha_beta_row.addWidget(alpha_spin)
            beta_label = QLabel("Beta")
            alpha_beta_row.addWidget(beta_label)
            beta_spin = QDoubleSpinBox()
            beta_spin.setDecimals(6)
            beta_spin.setMinimum(0.0)
            beta_spin.setMaximum(10.0)
            beta_spin.setSingleStep(0.1)
            beta_spin.setValue(0.9)
            alpha_beta_row.addWidget(beta_spin)
            settings_layout.addLayout(alpha_beta_row)

            settings_layout.addWidget(use_scaler_check)
            settings_layout.addLayout(random_state_row)
            settings_layout.addLayout(candidates_row)

            ui.update({
                "k_init_spin": k_init_spin,
                "use_initial_centers_check": use_initial_centers_check,
                "max_cluster_spin": max_cluster_spin,
                "metric_combo": metric_combo,
                "criterion_combo": criterion_combo,
                "repeat_spin": repeat_spin,
                "alpha_label": alpha_label,
                "alpha_spin": alpha_spin,
                "beta_label": beta_label,
                "beta_spin": beta_spin,
            })

        else:
            max_cluster_row = QHBoxLayout()
            max_cluster_row.addWidget(QLabel("Max Cluster Count"))
            max_cluster_spin = QSpinBox()
            max_cluster_spin.setMinimum(2)
            max_cluster_spin.setMaximum(100)
            max_cluster_spin.setValue(10)
            max_cluster_row.addWidget(max_cluster_spin)
            settings_layout.addLayout(max_cluster_row)

            settings_layout.addLayout(tolerance_row)
            settings_layout.addWidget(ccore_check)

            repeat_row = QHBoxLayout()
            repeat_row.addWidget(QLabel("Repeat"))
            repeat_spin = QSpinBox()
            repeat_spin.setMinimum(1)
            repeat_spin.setMaximum(100000)
            repeat_spin.setValue(3)
            repeat_row.addWidget(repeat_spin)
            settings_layout.addLayout(repeat_row)

            settings_layout.addWidget(use_scaler_check)
            settings_layout.addLayout(random_state_row)
            settings_layout.addLayout(candidates_row)

            ui.update({
                "max_cluster_spin": max_cluster_spin,
                "repeat_spin": repeat_spin,
            })

        settings_layout.addStretch()
        settings_group.setLayout(settings_layout)
        right_layout.addWidget(settings_group)
        right_layout.addStretch()

        page_layout.addLayout(left_layout, 1)
        page_layout.addLayout(right_layout, 1)

        self.tab_configs[algo_name] = ui
        self._on_layer_changed(algo_name, layer_combo.currentLayer())
        if algo_name == "X-means":
            self._on_criterion_changed(algo_name, ui["criterion_combo"].currentIndex())
        return page

    def _current_algo_name(self):
        return self.algo_tabs.tabText(self.algo_tabs.currentIndex())

    def _current_ui(self):
        return self.tab_configs[self._current_algo_name()]

    def _on_layer_changed(self, algo_name, layer):
        ui = self.tab_configs[algo_name]
        ui["selected_band_list"].clear()
        ui["resampling_group"].setEnabled(isinstance(layer, QgsRasterLayer))
        self._update_output_file_filter(ui, layer)

    def _update_output_file_filter(self, ui, layer):
        output_file = ui["output_file"]
        output_filter, required_ext = self._output_file_spec(layer)
        output_file.setFilter(output_filter)

        output_path = output_file.filePath()
        if not output_path:
            return

        base, ext = os.path.splitext(output_path)
        if ext.lower() != required_ext:
            output_file.setFilePath(base + required_ext)

    def _on_criterion_changed(self, algo_name, _index):
        ui = self.tab_configs[algo_name]
        if "criterion_combo" not in ui:
            return
        use_mndl = ui["criterion_combo"].currentText() == "MNDL"
        ui["alpha_label"].setVisible(use_mndl)
        ui["alpha_spin"].setVisible(use_mndl)
        ui["beta_label"].setVisible(use_mndl)
        ui["beta_spin"].setVisible(use_mndl)

    def _get_selected_items(self, ui):
        return [ui["selected_band_list"].item(i).data(Qt.UserRole) for i in range(ui["selected_band_list"].count())]

    def _open_band_attribute_picker(self, algo_name):
        ui = self.tab_configs[algo_name]
        layer = ui["layer_combo"].currentLayer()
        if layer is None:
            QMessageBox.warning(self, "Warning", "Please select an input layer.")
            return

        already_selected = set(self._get_selected_items(ui))
        dlg = _BandAttributePickerDialog(layer, already_selected, self)
        if dlg.exec_() != QDialog.Accepted:
            return

        ui["selected_band_list"].clear()
        for value, label in dlg.get_checked_items():
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, value)
            ui["selected_band_list"].addItem(item)

    def _remove_selected_items(self, algo_name):
        ui = self.tab_configs[algo_name]
        rows = sorted((ui["selected_band_list"].row(item) for item in ui["selected_band_list"].selectedItems()), reverse=True)
        for row in rows:
            ui["selected_band_list"].takeItem(row)

    def _run(self):
        ui = self._current_ui()
        layer = ui["layer_combo"].currentLayer()
        if layer is None:
            QMessageBox.warning(self, "Warning", "Please select an input layer.")
            return

        selected = self._get_selected_items(ui)
        if not selected:
            QMessageBox.warning(self, "Warning", "Please select at least one band or attribute.")
            return

        output_path = ui["output_file"].filePath()
        if not output_path:
            QMessageBox.warning(self, "Warning", "Please specify an output file.")
            return
        supported, error_message = self._validate_supported_input_layer(layer)
        if not supported:
            QMessageBox.warning(self, "Warning", error_message)
            return
        output_path = self._normalized_output_path(layer, output_path)
        ui["output_file"].setFilePath(output_path)

        algo_name = self._current_algo_name()
        log_path = self._log_file_path(output_path, algo_name)

        if ui["use_scaler_check"].isChecked() and not ensure_sklearn_environment(self):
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
            self._log_run_settings(layer, selected, output_path, algo_name, ui, log_path)
            dimension_names = self._dimension_names(selected, isinstance(layer, QgsRasterLayer))

            if isinstance(layer, QgsRasterLayer):
                data = self._read_raster_data(layer, selected, ui["resampling_combo"].currentText())
            else:
                data = self._read_vector_data(layer, selected)

            if data is None or len(data) == 0:
                QMessageBox.warning(self, "Warning", "No valid data found in selection.")
                return

            if ui["use_scaler_check"].isChecked():
                data = standardize(data)

            labels, info = self._perform_clustering(data, algo_name, ui, log_path)
            info["dimension_names"] = dimension_names

            if isinstance(layer, QgsRasterLayer):
                self._write_raster_output(layer, selected, labels, output_path)
            else:
                self._write_vector_output(layer, labels, output_path)

            csv_outputs = self._write_fixed_csv_outputs(output_path, algo_name, info, ui, log_path)
            self._log_run_results(layer, selected, output_path, algo_name, ui, info, csv_outputs, log_path)

            result_layer = self.iface.addRasterLayer(output_path, os.path.basename(output_path)) \
                if isinstance(layer, QgsRasterLayer) else \
                self.iface.addVectorLayer(output_path, os.path.basename(output_path), "ogr")
            if not result_layer or not result_layer.isValid():
                raise RuntimeError(f"Failed to load clustering result layer: {output_path}")

            message_lines = [f"Clustering complete.", f"Output: {output_path}", f"Log: {log_path}"]
            if csv_outputs:
                message_lines.append("CSV:")
                message_lines.extend(csv_outputs)
            restore_cursor()
            QMessageBox.information(self, "Success", "\n".join(message_lines))

        except ImportError as e:
            restore_cursor()
            QMessageBox.critical(self, "Error", f"Required library not found: {e}\n\n"
                                 "Please check pyclustering and the other QGIS-side dependencies.")
        except Exception as e:
            restore_cursor()
            QMessageBox.critical(self, "Error", f"Clustering failed:\n{e}")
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

    def _validate_supported_input_layer(self, layer):
        if isinstance(layer, (QgsRasterLayer, QgsVectorLayer)):
            return True, ""
        return False, "Please select a raster or vector layer."

    def _layer_source_ext(self, layer):
        if layer is None:
            return ""
        uri = layer.dataProvider().dataSourceUri()
        if "|" in uri:
            uri = uri.split("|", 1)[0]
        return os.path.splitext(uri)[1].lower()

    def _log_file_path(self, output_path, algo_name):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        algo = algo_name.lower().replace("-", "").replace(" ", "_")
        base_path = os.path.splitext(output_path)[0]
        return f"{base_path}_{algo}_log_{timestamp}.log"

    def _write_log(self, log_path, message, timestamp=False):
        if timestamp:
            message = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        with open(log_path, "a", encoding="utf-8") as file_obj:
            file_obj.write(message + "\n")

    def _log_run_settings(self, layer, selected, output_path, algo_name, ui, log_path):
        random_state = self._random_state_value(ui)
        selected_values = self._selected_log_values(selected, isinstance(layer, QgsRasterLayer))

        if algo_name == "K-means":
            self._write_log(log_path, "=== Run Settings ===")
            self._write_log(log_path, f"n_clusters     : {ui['cluster_spin'].value()}")
            self._write_log(log_path, f"max_iter       : {ui['max_iter_spin'].value()}")
            self._write_log(log_path, f"tolerance      : {ui['tolerance_spin'].value()}")
            self._write_log(log_path, f"metric         : {ui['metric_combo'].currentData()}")
            self._write_log(log_path, f"use_scaler     : {ui['use_scaler_check'].isChecked()}")
            self._write_log(log_path, f"random_state   : {random_state}")
            self._write_log(log_path, f"candidates     : {ui['candidates_spin'].value()}")
            self._write_log(log_path, f"output_evol    : {ui['output_evolution_check'].isChecked()}")
            self._write_log(log_path, "")
            self._write_log(log_path, "  [Input Data]")
            self._write_input_selection_log(log_path, selected_values, isinstance(layer, QgsRasterLayer), width=15)
        elif algo_name == "X-means":
            self._write_log(log_path, "=== Run Start ===", timestamp=True)
            self._write_log(log_path, "--- Parameters ---")
            self._write_log(log_path, f"k_init              : {ui['k_init_spin'].value()}")
            self._write_log(log_path, f"use_initial_centers : {ui['use_initial_centers_check'].isChecked()}")
            self._write_log(log_path, f"kmax                : {ui['max_cluster_spin'].value()}")
            self._write_log(log_path, f"tolerance           : {ui['tolerance_spin'].value()}")
            self._write_log(log_path, f"criterion_type      : {ui['criterion_combo'].currentText()}")
            self._write_log(log_path, f"repeat              : {ui['repeat_spin'].value()}")
            self._write_log(log_path, f"metric              : {ui['metric_combo'].currentData()}")
            self._write_log(log_path, f"alpha               : {ui['alpha_spin'].value()}  (MNDL only)")
            self._write_log(log_path, f"beta                : {ui['beta_spin'].value()}  (MNDL only)")
            self._write_log(log_path, f"use_scaler          : {ui['use_scaler_check'].isChecked()}")
            self._write_log(log_path, f"random_state        : {random_state}")
            self._write_log(log_path, f"candidates          : {ui['candidates_spin'].value()}")
            self._write_log(log_path, "")
            self._write_log(log_path, "  [Input Data]")
            self._write_input_selection_log(log_path, selected_values, isinstance(layer, QgsRasterLayer), width=18)
            self._write_log(log_path, "")
        elif algo_name == "G-means":
            self._write_log(log_path, "=" * 60, timestamp=True)
            self._write_log(log_path, "G-means Clustering Start")
            self._write_log(log_path, "=" * 60)
            self._write_log(log_path, f"  kmax         : {ui['max_cluster_spin'].value()}")
            self._write_log(log_path, f"  tolerance    : {ui['tolerance_spin'].value()}")
            self._write_log(log_path, f"  ccore        : {ui['ccore_check'].isChecked()}")
            self._write_log(log_path, f"  repeat       : {ui['repeat_spin'].value()}")
            self._write_log(log_path, f"  use_scaler   : {ui['use_scaler_check'].isChecked()}")
            self._write_log(log_path, f"  random_state : {random_state}")
            self._write_log(log_path, f"  candidates   : {ui['candidates_spin'].value()}")
            self._write_log(log_path, "")
            self._write_log(log_path, "  [Input Data]")
            self._write_input_selection_log(log_path, selected_values, isinstance(layer, QgsRasterLayer), width=14, prefix="  ")
            self._write_log(log_path, "")

    def _selected_log_values(self, selected, is_raster):
        return [value for _layer_id, value in selected]

    def _write_input_selection_log(self, log_path, selected_values, is_raster, width=None, prefix=""):
        if is_raster:
            label = "input_band"
        else:
            label = "columns_to_use"
        if width:
            self._write_log(log_path, f"{prefix}{label:<{width}}: {selected_values}")
        else:
            self._write_log(log_path, f"{prefix}{label}     : {selected_values}")

    def _log_run_results(self, layer, selected, output_path, algo_name, ui, info, csv_outputs, log_path):
        is_raster = isinstance(layer, QgsRasterLayer)
        source_path = self._layer_source_path(layer)
        centers_path = csv_outputs[0] if csv_outputs else ""
        evolution_path = next((path for path in csv_outputs if os.path.basename(path).endswith("evolution_centers.csv")), "")
        selected_values = self._selected_log_values(selected, is_raster)

        if algo_name == "G-means" and info.get("warning"):
            self._write_log(
                log_path,
                f"Warning: Number of clusters ({info.get('n_clusters')}) exceeds kmax ({ui['max_cluster_spin'].value()}). This is a known library issue.",
            )

        if is_raster:
            profile = self._raster_profile_for_log(layer)
            if algo_name in ("K-means", "X-means"):
                self._write_log(log_path, f"Input raster : {source_path}")
                self._write_log(log_path, f"Profile      : {profile}")
            else:
                self._write_log(log_path, f"  Input file: {source_path}")
                self._write_log(log_path, f"  Profile   : {profile}")
        else:
            if algo_name == "K-means":
                self._write_log(log_path, f"Input vector         : {source_path}")
                self._write_log(log_path, f"Number of columns    : {len(selected_values)}")
            elif algo_name == "X-means":
                self._write_log(log_path, f"Input vector         : {source_path}")
                self._write_log(log_path, f"Number of columns    : {len(selected_values)}")
            else:
                self._write_log(log_path, f"  Input file      : {source_path}")
                self._write_log(log_path, f"  Columns used    : {selected_values}")
                self._write_log(log_path, f"  Number of columns: {len(selected_values)}")

        if algo_name == "K-means":
            if "iterations" in info:
                self._write_log(log_path, f"Iterations to convergence: {info['iterations']}")
            if "inertia" in info:
                self._write_log(log_path, f"SSE (clustering quality metric): {info['inertia']:.4f}")
            if centers_path:
                self._write_log(log_path, f"Centroid coordinates were saved to {centers_path}")
            if evolution_path:
                self._write_log(
                    log_path,
                    f"Centroid evolution was saved to {evolution_path}: {self._evolution_centers_shape(info)}",
                )
            self._write_log(log_path, f"Clustering result was saved to {output_path}.")
        elif algo_name == "X-means":
            self._write_log(log_path, f"Number of clusters: {info.get('n_clusters')}")
            if "inertia" in info:
                self._write_log(log_path, f"SSE (clustering quality metric): {info['inertia']:.4f}")
            if centers_path:
                self._write_log(log_path, f"Centroid coordinates were saved to {centers_path}")
            self._write_log(log_path, f"Clustering result was saved to {output_path}.")
        else:
            if is_raster:
                self._write_log(log_path, f"  Number of clusters: {info.get('n_clusters')}")
                if "inertia" in info:
                    self._write_log(log_path, f"  SSE (clustering quality metric): {info['inertia']:.4f}")
            if centers_path:
                self._write_log(log_path, f"  Centroid coordinates were saved to {centers_path}")
            self._write_log(log_path, f"  Clustering result was saved to {output_path}.")

        self._write_log(log_path, "=" * 60)
        self._write_log(log_path, "Complete", timestamp=True)
        self._write_log(log_path, "=" * 60)
        self._write_log(log_path, "")

    def _layer_source_path(self, layer):
        uri = layer.dataProvider().dataSourceUri()
        if "|" in uri:
            uri = uri.split("|", 1)[0]
        return uri

    def _raster_profile_for_log(self, layer):
        source_path = self._raster_source_path(layer)
        if not source_path:
            raise RuntimeError(f"Raster source path is not available: {layer.name()}")
        with rasterio.open(source_path) as src:
            return src.profile

    def _read_raster_data(self, input_layer, selected_specs, resampling_name):
        base_path = self._raster_source_path(input_layer)
        if not base_path:
            raise RuntimeError(f"Raster source path is not available: {input_layer.name()}")

        with rasterio.open(base_path) as base_src:
            width = base_src.width
            height = base_src.height
            target_transform = base_src.transform
            target_crs = base_src.crs

        arrays = []
        for layer_id, band_idx in selected_specs:
            layer = QgsProject.instance().mapLayer(layer_id)
            if layer is None or not isinstance(layer, QgsRasterLayer):
                raise RuntimeError("Selected layer is not available as raster.")

            arr = self._read_raster_band_array(
                layer, band_idx, target_transform, target_crs, width, height, resampling_name
            )
            arrays.append(arr)

        data = np.column_stack(arrays)
        self._raster_shape = (height, width)
        self._raster_valid_pixels = ~np.any(np.isnan(data), axis=1)
        return data[self._raster_valid_pixels]

    def _read_raster_band_array(self, layer, band_idx, target_transform, target_crs, target_width, target_height, resampling_name):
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
                resampling=resample_map[resampling_name],
            )
            return destination.reshape(-1)

    def _raster_source_path(self, layer):
        uri = layer.dataProvider().dataSourceUri()
        if "|" in uri:
            uri = uri.split("|", 1)[0]
        return uri

    def _read_vector_data(self, input_layer, selected_specs):
        columns = []

        for layer_id, field_name in selected_specs:
            if layer_id != input_layer.id():
                raise RuntimeError("Selected attribute must belong to the input layer.")
            if input_layer.fields().indexFromName(field_name) < 0:
                raise RuntimeError(f"Field not found: {input_layer.name()} / {field_name}")

            column = []
            for feat in input_layer.getFeatures():
                val = feat[field_name]
                column.append(float(val) if val is not None else np.nan)
            columns.append(np.array(column))

        return np.column_stack(columns)

    def _perform_clustering(self, data, algo_name, ui, log_path):
        params = {
            "random_state": self._random_state_value(ui),
            "candidates": ui["candidates_spin"].value(),
            "ccore": ui["ccore_check"].isChecked(),
            "tolerance": ui["tolerance_spin"].value(),
            "input_is_raster": isinstance(ui["layer_combo"].currentLayer(), QgsRasterLayer)
        }
        if algo_name == "K-means":
            params.update({
                "n_clusters": ui["cluster_spin"].value(),
                "max_iter": ui["max_iter_spin"].value(),
                "metric_name": ui["metric_combo"].currentData(),
                "output_evolution_centers": ui["output_evolution_check"].isChecked(),
            })
        elif algo_name == "X-means":
            params.update({
                "k_init": ui["k_init_spin"].value(),
                "use_initial_centers": ui["use_initial_centers_check"].isChecked(),
                "kmax": ui["max_cluster_spin"].value(),
                "criterion_type": ui["criterion_combo"].currentText(),
                "repeat": ui["repeat_spin"].value(),
                "metric_name": ui["metric_combo"].currentData(),
                "alpha": ui["alpha_spin"].value(),
                "beta": ui["beta_spin"].value(),
            })
        elif algo_name == "G-means":
            params.update({
                "kmax": ui["max_cluster_spin"].value(),
                "repeat": ui["repeat_spin"].value(),
            })
        labels, info = perform_clustering(data, algo_name, params)
        return labels, info

    def _random_state_value(self, ui):
        value = ui["random_state_spin"].value()
        return None if value < 0 else value

    def _dimension_names(self, selected_specs, is_raster):
        names = []
        for _layer_id, value in selected_specs:
            if is_raster:
                names.append(f"band{value}")
            else:
                names.append(str(value))
        return names

    def _write_raster_output(self, source_layer, band_indices, labels, output_path):
        """Write clustering result as a single-band raster."""
        height, width = self._raster_shape

        labels_full = np.full(height * width, -1, dtype=np.int32)
        valid_pixels = getattr(self, "_raster_valid_pixels", None)
        if valid_pixels is None:
            raise RuntimeError("Raster valid pixel mask is not available.")
        labels_full[valid_pixels] = labels.astype(np.int32) + 1
        label_grid = labels_full.reshape(height, width).astype(np.uint8)

        source_path = self._raster_source_path(source_layer)
        if not source_path:
            raise RuntimeError(f"Raster source path is not available: {source_layer.name()}")

        with rasterio.open(source_path) as src:
            profile = src.profile.copy() # Preserve the input format.

        profile.update(
            dtype="uint8",
            count=1,
            height=height,
            width=width,
        )
        profile.pop("nodata", None) # Remove nodata because it may be outside the uint8 range.

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(label_grid, 1)

    def _write_vector_output(self, source_layer, labels, output_path):
        """Write clustering result as vector with cluster attribute."""
        fields = source_layer.fields()
        fields.append(QgsField("cluster", QVariant.Int))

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

        for i, feat in enumerate(source_layer.getFeatures()):
            new_feat = QgsFeature(fields)
            new_feat.setGeometry(feat.geometry())
            for field in source_layer.fields():
                new_feat[field.name()] = feat[field.name()]
            new_feat["cluster"] = int(labels[i])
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

    def _write_fixed_csv_outputs(self, output_path, algo_name, info, ui, log_path):
        csv_paths = []
        centers_path = self._centers_csv_path(output_path, algo_name)
        self._write_centers_csv(centers_path, info)
        csv_paths.append(centers_path)

        if algo_name == "K-means" and ui.get("output_evolution_check") and ui["output_evolution_check"].isChecked():
            evolution_path = self._evolution_csv_path(output_path)
            self._write_evolution_centers_csv(evolution_path, info)
            csv_paths.append(evolution_path)
        return csv_paths

    def _evolution_centers_shape(self, info):
        evolution_centers = info.get("evolution_centers") or []
        row_count = sum(len(centers) for centers in evolution_centers)
        center_width = len(evolution_centers[0][0]) if evolution_centers and evolution_centers[0] else 0
        return (row_count, center_width + 2)

    def _centers_csv_path(self, output_path, algo_name):
        base_path = os.path.splitext(output_path)[0]
        algo = algo_name.lower().replace("-", "").replace(" ", "_")
        return f"{base_path}_{algo}_centers.csv"

    def _evolution_csv_path(self, output_path):
        base_path = os.path.splitext(output_path)[0]
        return f"{base_path}_evolution_centers.csv"

    def _write_centers_csv(self, output_path, info):
        centers = info.get("centers")
        dimension_names = info.get("dimension_names", [])
        if not centers:
            raise RuntimeError("No centroid data is available for export.")

        centroid_width = len(centers[0])
        if dimension_names and len(dimension_names) == centroid_width:
            header = ["cluster_id"] + dimension_names
        else:
            header = ["cluster_id"] + [f"value_{index + 1}" for index in range(centroid_width)]

        with open(output_path, "w", encoding="utf-8", newline="") as file_obj:
            writer = csv.writer(file_obj)
            writer.writerow(header)
            for index, center in enumerate(centers, start=1):
                row = [index]
                row.extend(list(center))
                writer.writerow(row)

    def _write_evolution_centers_csv(self, output_path, info):
        evolution_centers = info.get("evolution_centers")
        dimension_names = info.get("dimension_names", [])
        if not evolution_centers:
            raise RuntimeError("No evolution center data is available for export.")

        center_width = len(evolution_centers[0][0]) if evolution_centers[0] else 0
        if dimension_names and len(dimension_names) == center_width:
            value_headers = dimension_names
        else:
            value_headers = [f"value_{index + 1}" for index in range(center_width)]

        with open(output_path, "w", encoding="utf-8", newline="") as file_obj:
            writer = csv.writer(file_obj)
            writer.writerow(["iteration", "cluster_id"] + value_headers)
            for iteration_index, centers in enumerate(evolution_centers, start=1):
                for cluster_id, center in enumerate(centers, start=1):
                    row = [iteration_index, cluster_id]
                    row.extend(list(center))
                    writer.writerow(row)
