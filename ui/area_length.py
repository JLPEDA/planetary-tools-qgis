import csv
import os
from qgis.PyQt import QtWidgets, QtCore
from qgis.PyQt.QtWidgets import QFileDialog
from qgis.core import (
    QgsProject, QgsVectorFileWriter, QgsFeature, QgsGeometry, QgsPointXY,
    QgsField, QgsVectorLayer, QgsMessageLog, Qgis, QgsWkbTypes,
)
from qgis.PyQt.QtCore import QVariant
import pyvista as pv

from ..core.measurement import MeasurementMapTool
from ..core.measurement_batch import batch_field_names_for_geometry, measure_batch_feature
from ..core.mesh_projector import build_face_index


class BatchProcessingCancelled(Exception):
    pass


class AreaLengthDialog(QtWidgets.QDialog):
    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        # Set the window title specified in the UI design.
        self.setWindowTitle('Distance and Area Measurement')
        self.resize(900, 600)
        self._build_ui()  # Build the widgets.

        #Map tool
        self.map_tool = None
        self._activate_map_tool()
        self.result_map = []

    def _build_ui(self):
        l = QtWidgets.QVBoxLayout(self)
        l.setContentsMargins(12, 12, 12, 12)

        hl0 = QtWidgets.QHBoxLayout()
        hl0.addWidget(QtWidgets.QLabel('Measurement Type'))
        self.cmb_item = QtWidgets.QComboBox(self)
        self.cmb_item.addItems([
            'Surface Distance (Along a 3D Model Path)',
            'Euclidean Distance (Straight-Line Segments)',
            'Triangulated Surface Area',
        ])
        self.cmb_item.currentTextChanged.connect(self._reset_measurement_session)
        hl0.addWidget(self.cmb_item, 1)
        l.addLayout(hl0)

        self.content_tabs = QtWidgets.QTabWidget(self)
        l.addWidget(self.content_tabs)

        self._build_normal_measurement_tab()
        self._build_batch_processing_tab()

        self._update_3d_enabled()
        self._update_batch_output_settings()

    def _build_normal_measurement_tab(self):
        self.normal_tab = QtWidgets.QWidget(self)
        normal_layout = QtWidgets.QVBoxLayout(self.normal_tab)
        normal_layout.setContentsMargins(12, 12, 12, 12)

        self.result_table = QtWidgets.QTableWidget()
        self.result_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.result_table.setFrameShape(QtWidgets.QFrame.Box)
        self.result_table.setLineWidth(1)
        self.result_table.setStyleSheet(
            "QTableWidget { border: 1px solid palette(mid); }"
        )
        self.result_table.setColumnCount(7)
        self.result_table.setHorizontalHeaderLabels([
            "lon", "lat", "x", "y", "z", "Ellipsoidal Distance", "3D Model Distance"
        ])
        self.result_table.horizontalHeader().setSectionResizeMode(5, QtWidgets.QHeaderView.Stretch)
        self.result_table.horizontalHeader().setSectionResizeMode(6, QtWidgets.QHeaderView.Stretch)
        normal_layout.addWidget(self.result_table)

        grid = QtWidgets.QGridLayout()
        self.label_total_ellip = QtWidgets.QLabel("Total Distance (Ellipsoidal)")
        grid.addWidget(self.label_total_ellip, 0, 0)

        self.total_ellipsoid = QtWidgets.QLineEdit()
        self.total_ellipsoid.setReadOnly(True)
        self.total_ellipsoid.setAlignment(QtCore.Qt.AlignRight)
        grid.addWidget(self.total_ellipsoid, 0, 1)

        self.label_total_mesh = QtWidgets.QLabel("Total Distance (3D Model)")
        grid.addWidget(self.label_total_mesh, 1, 0)

        self.total_mesh = QtWidgets.QLineEdit()
        self.total_mesh.setReadOnly(True)
        self.total_mesh.setAlignment(QtCore.Qt.AlignRight)
        grid.addWidget(self.total_mesh, 1, 1)

        self.cmb_unit = QtWidgets.QComboBox(self)
        self.cmb_unit.addItems(['meters', 'kilometers'] if self._is_length_mode() else ['square meters', 'square kilometers'])
        self.cmb_item.currentTextChanged.connect(self._on_item_change)
        self.cmb_unit.currentTextChanged.connect(self._recalculate)
        grid.addWidget(self.cmb_unit, 1, 2)
        normal_layout.addLayout(grid)

        model_layout = QtWidgets.QHBoxLayout()
        normal_layout.addWidget(QtWidgets.QLabel('3D Model File (Optional)\nRecommended Format: .obj'))
        self.file_path = QtWidgets.QLineEdit(self)
        self.file_path.setReadOnly(True)
        self.btn_browse = QtWidgets.QPushButton('...')
        self.btn_browse.clicked.connect(self._browse_model)
        model_layout.addWidget(self.file_path)
        model_layout.addWidget(self.btn_browse)
        model_layout.addWidget(QtWidgets.QLabel('Model Unit'))
        self.model_unit = QtWidgets.QComboBox(self)
        self.model_unit.addItems(['meters', 'kilometers'])
        self.model_unit.setCurrentIndex(1)
        self.model_unit.currentTextChanged.connect(self._reset_results_for_new_model)
        model_layout.addWidget(self.model_unit)
        normal_layout.addLayout(model_layout)

        hl3 = QtWidgets.QHBoxLayout()
        self.new_btn = QtWidgets.QPushButton("New")
        self.new_btn.clicked.connect(self._reset_measurement_session)
        hl3.addWidget(self.new_btn)

        self.copy_btn = QtWidgets.QPushButton("Copy")
        self.copy_btn.clicked.connect(self._copy_to_clipboard)
        hl3.addWidget(self.copy_btn)

        self.export_btn = QtWidgets.QPushButton("Export GeoPackage")
        self.export_btn.clicked.connect(self._export_geopackage)
        hl3.addWidget(self.export_btn)

        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        hl3.addWidget(self.close_btn)
        normal_layout.addLayout(hl3)

        self.content_tabs.addTab(self.normal_tab, 'Manual Measurement')

    def _build_batch_processing_tab(self):
        self.batch_tab = QtWidgets.QWidget(self)
        batch_layout = QtWidgets.QVBoxLayout(self.batch_tab)
        batch_layout.setContentsMargins(12, 12, 12, 12)

        input_group = QtWidgets.QGroupBox('Batch Input')
        input_layout = QtWidgets.QVBoxLayout(input_group)

        batch_mode_layout = QtWidgets.QHBoxLayout()
        batch_mode_layout.addWidget(QtWidgets.QLabel('Input Method'))
        self.batch_file_radio = QtWidgets.QRadioButton("File")
        self.batch_folder_radio = QtWidgets.QRadioButton("Folder")
        self.batch_file_radio.setChecked(True)
        batch_mode_layout.addWidget(self.batch_file_radio)
        batch_mode_layout.addWidget(self.batch_folder_radio)
        batch_mode_layout.addStretch()
        input_layout.addLayout(batch_mode_layout)

        batch_input_layout = QtWidgets.QHBoxLayout()
        self.batch_input_path = QtWidgets.QLineEdit(self)
        self.batch_input_path.setReadOnly(True)
        self.batch_browse_btn = QtWidgets.QPushButton('Browse...')
        self.batch_browse_btn.clicked.connect(self._browse_batch_input)
        batch_input_layout.addWidget(self.batch_input_path)
        batch_input_layout.addWidget(self.batch_browse_btn)
        input_layout.addLayout(batch_input_layout)
        batch_layout.addWidget(input_group)

        batch_model_group = QtWidgets.QGroupBox('')
        batch_model_layout = QtWidgets.QVBoxLayout(batch_model_group)
        batch_model_layout.addWidget(QtWidgets.QLabel('3D Model File (Optional)\nRecommended Format: .obj'))
        batch_model_path_layout = QtWidgets.QHBoxLayout()
        self.batch_model_path = QtWidgets.QLineEdit(self)
        self.batch_model_path.setReadOnly(True)
        self.batch_model_browse_btn = QtWidgets.QPushButton('Browse...')
        self.batch_model_browse_btn.clicked.connect(self._browse_batch_model)
        batch_model_path_layout.addWidget(self.batch_model_path)
        batch_model_path_layout.addWidget(self.batch_model_browse_btn)
        batch_model_layout.addLayout(batch_model_path_layout)

        batch_model_unit_layout = QtWidgets.QHBoxLayout()
        batch_model_unit_layout.addWidget(QtWidgets.QLabel('Model Unit'))
        self.batch_model_unit = QtWidgets.QComboBox(self)
        self.batch_model_unit.addItems(['meters', 'kilometers'])
        self.batch_model_unit.setCurrentIndex(1)
        batch_model_unit_layout.addWidget(self.batch_model_unit)
        batch_model_unit_layout.addStretch()
        batch_model_layout.addLayout(batch_model_unit_layout)
        batch_layout.addWidget(batch_model_group)

        output_group = QtWidgets.QGroupBox('Output Settings')
        output_layout = QtWidgets.QFormLayout(output_group)
        self.batch_output_unit = QtWidgets.QComboBox(self)
        self.batch_output_unit_label = QtWidgets.QLabel('Output Unit')
        output_layout.addRow(self.batch_output_unit_label, self.batch_output_unit)

        output_folder_layout = QtWidgets.QHBoxLayout()
        self.batch_output_folder = QtWidgets.QLineEdit(self)
        self.batch_output_folder.setReadOnly(True)
        self.batch_output_folder_browse_btn = QtWidgets.QPushButton('Browse...')
        self.batch_output_folder_browse_btn.clicked.connect(self._browse_batch_output_folder)
        output_folder_layout.addWidget(self.batch_output_folder)
        output_folder_layout.addWidget(self.batch_output_folder_browse_btn)
        output_layout.addRow(QtWidgets.QLabel('Output Folder (Optional)'), output_folder_layout)

        self.batch_output_csv = QtWidgets.QCheckBox("Output CSV", self)
        output_csv_layout = QtWidgets.QHBoxLayout()
        output_csv_layout.addWidget(self.batch_output_csv)
        output_csv_layout.addStretch()
        output_layout.addRow(output_csv_layout)
        batch_layout.addWidget(output_group)

        action_layout = QtWidgets.QHBoxLayout()
        action_layout.addStretch()
        self.batch_run_btn = QtWidgets.QPushButton("Run Batch")
        self.batch_run_btn.clicked.connect(self._run_batch_from_input)
        action_layout.addWidget(self.batch_run_btn)
        batch_layout.addLayout(action_layout)
        batch_layout.addStretch()

        self.content_tabs.addTab(self.batch_tab, 'Batch Processing')

    def _is_length_mode(self):
        return self._current_mode() in ('length_surface', 'length_straight')
    
    def _current_mode(self):
        mode_text = self.cmb_item.currentText()
        if mode_text == 'Surface Distance (Along a 3D Model Path)':
            return 'length_surface'
        elif mode_text == 'Euclidean Distance (Straight-Line Segments)':
            return 'length_straight'
        elif mode_text == 'Triangulated Surface Area':
            return 'area'


    def _on_item_change(self, *_):
        """Update the available units when the measurement item changes."""
        self.cmb_unit.clear()
        if self._is_length_mode():
            self.cmb_unit.addItems(['meters', 'kilometers'])
            self.label_total_ellip.setText("Total Distance (Ellipsoidal)")
            self.label_total_mesh.setText("Total Distance (3D Model)")
        else:
            self.cmb_unit.addItems(['square meters', 'square kilometers'])
            self.label_total_ellip.setText("Total Area (Ellipsoidal)")
            self.label_total_mesh.setText("Total Area (3D Model)")
        self._update_batch_output_settings()

    def _update_batch_output_settings(self):
        """Rebuild the batch tab's Output Unit combo box for the measurement mode."""
        current_text = self.batch_output_unit.currentText()
        self.batch_output_unit.blockSignals(True)
        self.batch_output_unit.clear()
        if self._is_length_mode():
            self.batch_output_unit.addItems(['meters', 'kilometers'])
            default_text = current_text if current_text in ('meters', 'kilometers') else 'meters'
        else:
            self.batch_output_unit.addItems(['square meters', 'square kilometers'])
            default_text = current_text if current_text in ('square meters', 'square kilometers') else 'square meters'
        self.batch_output_unit.setCurrentText(default_text)
        self.batch_output_unit.blockSignals(False)
    
    def _display_unit_suffix(self):
        unit = self.cmb_unit.currentText()
        if unit == 'kilometers':
            return 'km'
        if unit == 'square kilometers':
            return 'km²'
        if unit == 'square meters':
            return 'm²'
        return 'm'

    def _update_3d_enabled(self):
        """Enable or disable 3D result fields depending on whether an OBJ is specified."""
        has_obj = bool(self.file_path.text().strip())
        self.label_total_mesh.setEnabled(has_obj)
    
    def _activate_map_tool(self):
        """Deactivate the current tool and activate the measurement tool."""
        if self.map_tool:
            self.iface.mapCanvas().unsetMapTool(self.map_tool)
        
        mode = self._current_mode()
        is_length = self._is_length_mode()
        
        model_path = self.file_path.text()
        
        self.map_tool = MeasurementMapTool(self.iface.mapCanvas(), mode, is_length, self.cmb_unit, self.model_unit, model_path)
        self.map_tool.point_added.connect(self._on_point_added)
        self.map_tool.measurement_started.connect(self._clear_measurement_state)
        self.iface.mapCanvas().setMapTool(self.map_tool)

    def _on_point_added(self, lon, lat, x, y, z, seg_ellip, seg_mesh):
        """Add a measurement result."""
        row = self.result_table.rowCount()
        self.result_table.insertRow(row)
        self.result_table.setItem(row, 0, QtWidgets.QTableWidgetItem(f"{lon:.3f}"))
        self.result_table.setItem(row, 1, QtWidgets.QTableWidgetItem(f"{lat:.3f}"))
        self.result_table.setItem(row, 2, QtWidgets.QTableWidgetItem(f"{x:.3f}"))
        self.result_table.setItem(row, 3, QtWidgets.QTableWidgetItem(f"{y:.3f}"))
        self.result_table.setItem(row, 4, QtWidgets.QTableWidgetItem(f"{z:.3f}"))
        seg_ellip_disp = self._convert_for_display(seg_ellip)
        seg_mesh_disp = self._convert_for_display(seg_mesh)
        self.result_table.setItem(row, 5, QtWidgets.QTableWidgetItem(f"{seg_ellip_disp:.3f}"))
        self.result_table.setItem(row, 6, QtWidgets.QTableWidgetItem(f"{seg_mesh_disp:.3f}"))

        self.result_map.append({
            "lon": lon,
            "lat": lat,
            "x": x,
            "y": y,
            "z": z,
            "seg_ellip": seg_ellip,
            "seg_mesh": seg_mesh
        })

        self._update_totals()

    def _update_totals(self):
        total_ellip = 0.0
        total_mesh = 0.0
        unit = self._display_unit_suffix()
        length  = len(self.result_map)
        if self._is_length_mode():
            for row in range(length):
                try:
                    total_ellip += float(self.result_map[row]["seg_ellip"])
                    total_mesh += float(self.result_map[row]["seg_mesh"])
                except Exception:  # nosec B110
                    pass
        else:
            if length > 0:
                total_ellip = self.result_map[-1]["seg_ellip"]
                total_mesh = self.result_map[-1]["seg_mesh"]

        self.display_ellip = self._convert_for_display(total_ellip)
        self.display_mesh = self._convert_for_display(total_mesh)
        self.total_ellipsoid.setText(f"{self.display_ellip:.3f} {unit}")
        self.total_mesh.setText(f"{self.display_mesh:.3f} {unit}")

    def _convert_for_display(self, value):
        unit = self.cmb_unit.currentText()
        if unit == 'kilometers':
            return value / 1000.0
        if unit == 'square kilometers':
            return value / (1000.0 * 1000.0)
        return value

    def _update_row_display(self, row):
        try:
            seg_ellip_raw = float(self.result_map[row]["seg_ellip"])
            seg_mesh_raw = float(self.result_map[row]["seg_mesh"])
        except Exception:
            return

        seg_ellip = self._convert_for_display(seg_ellip_raw)
        seg_mesh = self._convert_for_display(seg_mesh_raw)

        self.result_table.setItem(row, 5, QtWidgets.QTableWidgetItem(f"{seg_ellip:.3f}"))
        self.result_table.setItem(row, 6, QtWidgets.QTableWidgetItem(f"{seg_mesh:.3f}"))

    def _browse_model(self):
        """Handle 3D model selection."""
        path, _ = QFileDialog.getOpenFileName(self, 'Select 3D Model')
        if path:
            self.file_path.setText(path)
            try:
                mesh = pv.read(path)
                if mesh.volume <= 0.0 :
                    QtWidgets.QMessageBox.warning(self, 'Warning', 'The file does not contain a mesh.')
                    return None
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, 'Warning', f'Failed to read file.: {e}')
                return None
            
            self._reset_results_for_new_model()

    def _reset_results_for_new_model(self):
        """Handle a change to the 3D model."""
        path = self.file_path.text()

        if self.result_table.rowCount() > 0:
            self.result_table.setRowCount(0)
            self.result_table.clearContents()
            self.result_map.clear()
            self.total_ellipsoid.clear()
            self.total_mesh.clear()
            
        self._update_3d_enabled()
        self.map_tool.recalculate(path)

    def _clear_measurement_state(self):
        self.result_table.setRowCount(0)
        self.result_table.clearContents()
        self.result_map.clear()
        self.total_ellipsoid.clear()
        self.total_mesh.clear()
        if self.map_tool:
            self.map_tool.reset()

    def _copy_to_clipboard(self):
        text = ""
        headers = [self.result_table.horizontalHeaderItem(i).text() for i in range(self.result_table.columnCount())]
        text += "\t".join(headers) + "\n"

        for row in range(self.result_table.rowCount()):
            items = [self.result_table.item(row, col).text() if self.result_table.item(row, col) else "" for col in range(self.result_table.columnCount())]
            text += "\t".join(items) + "\n"
        
        QtWidgets.QApplication.clipboard().setText(text)
    
    def _export_geopackage(self):
        if self.result_table.rowCount() == 0:
            QtWidgets.QMessageBox.warning(self, "Warning", "No measurements to export.")
            return

        filename, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save GeoPackage", "", "GeoPackage (*.gpkg)")
        if not filename: return
        
        if not filename.lower().endswith('.gpkg'):
            filename += '.gpkg'

        output_dir = os.path.dirname(filename) or os.getcwd()
        if not os.path.isdir(output_dir):
            QtWidgets.QMessageBox.warning(self, "Warning", "Please specify a valid output folder.")
            return

        mode = 'length' if self._is_length_mode() else 'area'
        crs = self.iface.mapCanvas().mapSettings().destinationCrs()
        
        geom_type = "LineString" if mode == 'length' else "Polygon"
        
        vl = QgsVectorLayer(f"{geom_type}?crs={crs.authid()}", "measurement", "memory")
        pr = vl.dataProvider()

        if mode == 'length':
            fieldname = ("Total_Length_Ellipsoidal", "Total_Length_3D_Model")
        else:
            fieldname = ("Total_Area_Ellipsoidal", "Total_Area_3D_Model")
        
        pr.addAttributes([
            QgsField(fieldname[0], QVariant.Double),
            QgsField(fieldname[1], QVariant.Double),
        ])
        vl.updateFields()
        
        points = []
        for row in range(self.result_table.rowCount()):
            try:
                lon_item = self.result_table.item(row, 0)
                lat_item = self.result_table.item(row, 1)
                if lon_item and lat_item:
                    lon = float(lon_item.text())
                    lat = float(lat_item.text())
                    points.append(QgsPointXY(lon, lat))
            except (ValueError, AttributeError):
                continue
        
        if not points:
            QtWidgets.QMessageBox.warning(self, "Warning", "No valid points to export.")
            return

        feat = QgsFeature()
        valid_geom = False
        if mode == 'length':
            if len(points) >= 2:
                feat.setGeometry(QgsGeometry.fromPolylineXY(points))
                valid_geom = True
            else:
                QtWidgets.QMessageBox.warning(self, "Warning", "Not enough points for length measurement.")
                return
        else: # area
            if len(points) >= 3:
                feat.setGeometry(QgsGeometry.fromPolygonXY([points]))
                valid_geom = True
            else:
                QtWidgets.QMessageBox.warning(self, "Warning", "Not enough points for area measurement.")
                return
        
        if valid_geom:
            try:
                t_ellip = float(self.display_ellip)
            except: t_ellip = 0.0
            try:
                t_3d = float(self.display_mesh)
            except: t_3d = 0.0
                
            feat.setAttributes([t_ellip, t_3d])
            pr.addFeatures([feat])
            
            options = QgsVectorFileWriter.SaveVectorOptions()
            options.driverName = "GPKG"
            options.fileEncoding = "UTF-8"
            
            transform_context = QgsProject.instance().transformContext()
            try:
                error = QgsVectorFileWriter.writeAsVectorFormatV3(vl, filename, transform_context, options)
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Warning", f"Failed to save output file: {e}")
                return
            
            if error[0] == QgsVectorFileWriter.NoError:
                QtWidgets.QMessageBox.information(self, "Success", f"Saved to {filename}")
            else:
                QtWidgets.QMessageBox.warning(self, "Warning", f"Failed to save output file: {error[1]}")


    def _reset_measurement_session(self):
        self._clear_measurement_state()

        if self.file_path:
            self.file_path.clear()

        self._update_3d_enabled()
        self._activate_map_tool()

    def _recalculate(self):
        """Recalculate totals using the new units."""
        rows = min(self.result_table.rowCount(), len(self.result_map))
        for row in range(rows):
            self._update_row_display(row)
        self._update_totals()

    def _browse_batch_input(self):
        if self.batch_folder_radio.isChecked():
            path = QFileDialog.getExistingDirectory(self, "Select Input Folder", "")
        else:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Select Input Vector File",
                "",
                "Vector files (*.gpkg *.shp *.geojson *.json);;All files (*.*)",
            )
        if path:
            self.batch_input_path.setText(path)

    def _browse_batch_model(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Select 3D Model')
        if not path:
            return

        try:
            mesh = pv.read(path)
            if mesh.volume <= 0.0:
                QtWidgets.QMessageBox.warning(self, 'Warning', 'The file does not contain a mesh.')
                return
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Warning', f'Failed to read file.: {e}')
            return

        self.batch_model_path.setText(path)

    def _browse_batch_output_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select Output Folder", "")
        if path:
            self.batch_output_folder.setText(path)

    def _run_batch_from_input(self):

        mode = self._current_mode()

        input_path = self.batch_input_path.text().strip()
        if not input_path:
            QtWidgets.QMessageBox.warning(self, "Warning", "Please specify batch input.")
            return

        output_folder = self.batch_output_folder.text().strip()
        if output_folder and not os.path.isdir(output_folder):
            QtWidgets.QMessageBox.warning(self, "Warning", "Please specify a valid output folder.")
            return

        model_path = self.batch_model_path.text().strip()

        # Collect the files to process from the input path.
        try:
            input_files = self._collect_batch_input_files(input_path)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Warning", str(e))
            return
        if not input_files:
            QtWidgets.QMessageBox.warning(self, "Warning", "No valid input files were found.")
            return

        overwrite_paths = self._existing_batch_output_paths(input_files, output_folder)
        if overwrite_paths and not self._confirm_overwrite_paths(overwrite_paths):
            return
        
        # Create the progress dialog.
        progress = QtWidgets.QProgressDialog("Batch processing...", "Cancel", 0, len(input_files), self)
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.show()
        QtWidgets.QApplication.processEvents()
        
        mesh = None
        face_index = None

        if model_path:
            if not os.path.isfile(model_path):
                progress.close()
                QtWidgets.QMessageBox.warning(self, "Warning", "Please specify a valid 3D model file.")
                return
            try:
                progress.setLabelText("Loading 3D model...")
                QtWidgets.QApplication.processEvents()

                mesh = pv.read(model_path)
                if self.batch_model_unit.currentText() == "kilometers":
                    mesh.points *= 1000.0

                if progress.wasCanceled():
                    progress.close()
                    QtWidgets.QMessageBox.information(self, "Cancelled", "Batch processing was cancelled.")
                    return
                
                progress.setLabelText("Building 3D model index...")
                QtWidgets.QApplication.processEvents()
                face_index = build_face_index(mesh)

                if progress.wasCanceled():
                    progress.close()
                    QtWidgets.QMessageBox.information(self, "Cancelled", "Batch processing was cancelled.")
                    return

            except Exception as e:
                progress.close()
                QtWidgets.QMessageBox.warning(self, "Warning", f"Failed to load 3D model: {e}")
                return

        QgsMessageLog.logMessage(
            f"Batch measurement started. files={len(input_files)} model={'set' if mesh is not None else 'unset'}",
            "JAXA QGIS Plugin",
            Qgis.Info,
        )

        processed_files = 0
        failed_files = 0
        error_file_messages = []
        for i, file_path in enumerate(input_files, start=1):
            progress.setLabelText(f"Batch processing...\n{os.path.basename(file_path)}")
            progress.setValue(i - 1)
            QtWidgets.QApplication.processEvents()
            if progress.wasCanceled():
                QtWidgets.QMessageBox.information(self, "Cancelled", "Batch processing was cancelled.")
                return

            try:
                if output_folder:
                    process_path, field_names, result_rows, has_feature_errors = self._write_batch_output_file(
                        file_path, output_folder, mesh, face_index, mode, progress
                    )
                else:
                    process_path = file_path
                    field_names, result_rows, has_feature_errors = self._process_batch_layer(process_path, mesh, face_index, mode, progress)
                if has_feature_errors:
                    error_file_messages.append(f"{os.path.basename(file_path)}: Some features could not be measured.")
                # Export calculation results to CSV if CSV output is enabled.
                if self.batch_output_csv.isChecked():
                    self._write_batch_csv(process_path, field_names, result_rows)
                processed_files += 1
            except BatchProcessingCancelled:
                QtWidgets.QMessageBox.information(self, "Cancelled", "Batch processing was cancelled.")
                return
            except Exception as e:
                failed_files += 1
                error_file_messages.append(f"{os.path.basename(file_path)}: {e}")
                QgsMessageLog.logMessage(
                    f"Batch measurement skipped file={file_path}: {e}",
                    "JAXA QGIS Plugin",
                    Qgis.Warning,
                )

            progress.setValue(i)
            QtWidgets.QApplication.processEvents()

        QgsMessageLog.logMessage(
            f"Batch measurement completed. processed_files={processed_files} total_files={len(input_files)}",
            "JAXA QGIS Plugin",
            Qgis.Info,
        )
        message = f"Batch processing complete.\nProcessed files: {processed_files}/{len(input_files)}"
        if failed_files:
            message += f"\nFailed files: {failed_files}"
        if error_file_messages:
            message += f"\n\nFiles with errors: {len(error_file_messages)}\n"
            message += "\n".join(error_file_messages[:10])
            if len(error_file_messages) > 10:
                message += f"\nShowing 10 of {len(error_file_messages)} error files."
        if processed_files == 0:
            QtWidgets.QMessageBox.warning(self, "Warning", message)
        elif failed_files or error_file_messages:
            QtWidgets.QMessageBox.warning(self, "Warning", message)
        else:
            QtWidgets.QMessageBox.information(self, "Success", message)

    def _collect_batch_input_files(self, input_path):
        """Collect vector files for batch processing according to the input mode."""
        valid_extensions = (".gpkg", ".shp", ".geojson", ".json")
        if self.batch_folder_radio.isChecked():
            if not os.path.isdir(input_path):
                raise ValueError("Input folder does not exist.")
            candidates = []
            for name in sorted(os.listdir(input_path)): # Check file extensions.
                lower_name = name.lower()
                if lower_name.endswith(valid_extensions):
                    candidates.append(os.path.join(input_path, name))
            return candidates

        if not os.path.isfile(input_path):
            raise ValueError("Input file does not exist.")
        if not input_path.lower().endswith(valid_extensions):
            raise ValueError("Unsupported input file format.")
        return [input_path]

    def _build_batch_output_path(self, file_path, output_folder):
        """Build a path in the output folder using the original filename plus _output."""
        base_name = os.path.basename(file_path)
        name, ext = os.path.splitext(base_name)
        return os.path.join(output_folder, f"{name}_output{ext}")

    def _existing_batch_output_paths(self, input_files, output_folder):
        paths = []
        for file_path in input_files:
            vector_path = self._build_batch_output_path(file_path, output_folder) if output_folder else file_path
            if output_folder and os.path.exists(vector_path):
                paths.append(vector_path)
            if self.batch_output_csv.isChecked():
                csv_path = os.path.splitext(vector_path)[0] + ".csv"
                if os.path.exists(csv_path):
                    paths.append(csv_path)
        return paths

    def _confirm_overwrite_paths(self, file_paths):
        listed_paths = "\n".join(file_paths[:10])
        if len(file_paths) > 10:
            listed_paths += f"\n... and {len(file_paths) - 10} more files"
        reply = QtWidgets.QMessageBox.question(
            self,
            "Confirm Overwrite",
            f"The following output files already exist.\nDo you want to overwrite them?\n\n{listed_paths}",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        return reply == QtWidgets.QMessageBox.Yes

    def _driver_name_for_vector_path(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".shp":
            return "ESRI Shapefile"
        if ext in (".geojson", ".json"):
            return "GeoJSON"
        return "GPKG"

    def _batch_result_values_for_feature(self, layer, feat, geom_type, mesh, face_index, mode, field_names):
        try:
            values = measure_batch_feature(
                feat.id(),
                feat.geometry(),
                geom_type,
                layer.crs(),
                mesh,
                face_index,
                mode,
                length_divisor=self._batch_length_divisor(),
                area_divisor=self._batch_area_divisor(),
            )
            return {field_name: values.get(field_name) for field_name in field_names}, False
        except Exception as e:
            row_values = {field_name: None for field_name in field_names}
            if "fid" in field_names:
                row_values["fid"] = feat.id()
            QgsMessageLog.logMessage(
                f"Batch measurement skipped feature id={feat.id()}: {e}",
                "JAXA QGIS Plugin",
                Qgis.Warning,
            )
            return row_values, True

    def _raise_if_batch_canceled(self, progress):
        QtWidgets.QApplication.processEvents()
        if progress is not None and progress.wasCanceled():
            raise BatchProcessingCancelled()

    def _write_batch_output_file(self, file_path, output_folder, mesh, face_index, mode, progress):
        source_layer = QgsVectorLayer(file_path, "batch_source", "ogr")
        if not source_layer.isValid():
            raise ValueError("Invalid input vector file.")
        if QgsWkbTypes.isMultiType(source_layer.wkbType()):
            raise ValueError("Multipart geometry is not supported.")

        geom_type = source_layer.geometryType()
        field_names = batch_field_names_for_geometry(geom_type, mode)
        if not field_names:
            raise ValueError("Selected measurement item does not match input geometry type.")
        for feat in source_layer.getFeatures():
            if QgsWkbTypes.isMultiType(feat.geometry().wkbType()):
                raise ValueError("Multipart geometry is not supported.")

        output_path = self._build_batch_output_path(file_path, output_folder)

        fields = source_layer.fields()
        for field_name in field_names:
            if fields.indexFromName(field_name) < 0:
                field_type = QVariant.Int if field_name == "fid" else QVariant.Double
                fields.append(QgsField(field_name, field_type))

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
            output_path,
            fields,
            source_layer.wkbType(),
            source_layer.crs(),
            transform_context,
            options,
        )
        if writer.hasError() != QgsVectorFileWriter.NoError:
            error_message = writer.errorMessage()
            del writer
            raise ValueError(f"Failed to create output file: {error_message}")

        result_rows = []
        has_feature_errors = False
        feature_count = 0
        for feat in source_layer.getFeatures():
            self._raise_if_batch_canceled(progress)
            feature_count += 1
            row_values, has_error = self._batch_result_values_for_feature(
                source_layer, feat, geom_type, mesh, face_index, mode, field_names
            )
            has_feature_errors = has_feature_errors or has_error
            new_feat = QgsFeature(fields)
            new_feat.setGeometry(feat.geometry())
            new_feat.setAttributes(feat.attributes() + [None] * (len(fields) - len(source_layer.fields())))
            for field_name, value in row_values.items():
                new_feat[field_name] = value
            if not writer.addFeature(new_feat):
                del writer
                raise ValueError("Failed to write feature to output file.")
            result_rows.append(row_values)

        del writer

        if feature_count == 0:
            raise ValueError("No features found in input layer.")

        return output_path, field_names, result_rows, has_feature_errors

    def _process_batch_layer(self, file_path, mesh, face_index, mode, progress):
        """Measure each input vector feature and add or update its result attributes."""
        layer = QgsVectorLayer(file_path, "batch_input", "ogr") # Create a layer for processing.
        if not layer.isValid():
            raise ValueError("Invalid input vector file.")
        if QgsWkbTypes.isMultiType(layer.wkbType()):
            raise ValueError("Multipart geometry is not supported.")

        geom_type = layer.geometryType()
        field_names = batch_field_names_for_geometry(geom_type, mode) # Specify attribute columns.
        if not field_names:
            raise ValueError("Selected measurement item does not match input geometry type.")

        provider = layer.dataProvider()

        # Add column definitions.
        fields_to_add = []
        for field_name in field_names:
            if layer.fields().indexFromName(field_name) < 0:
                field_type = QVariant.Int if field_name == "fid" else QVariant.Double
                fields_to_add.append(QgsField(field_name, field_type))
        if fields_to_add:
            if not provider.addAttributes(fields_to_add): # Add attribute columns to the layer.
                raise ValueError("Failed to add result fields.")
            layer.updateFields()

        # Verify that the required result columns exist.
        field_indexes = {field_name: layer.fields().indexFromName(field_name) for field_name in field_names}
        if any(index < 0 for index in field_indexes.values()):
            raise ValueError("Result fields are not available.")

        if not layer.startEditing():
            raise ValueError("Failed to start editing input layer.")

        features = list(layer.getFeatures())
        total = len(features)
        if total == 0:
            layer.rollBack()
            raise ValueError("No features found in input layer.")
        for feat in features:
            if QgsWkbTypes.isMultiType(feat.geometry().wkbType()):
                layer.rollBack()
                raise ValueError("Multipart geometry is not supported.")

        result_rows = []
        has_feature_errors = False
        for feat in features:
            try:
                self._raise_if_batch_canceled(progress)
            except BatchProcessingCancelled:
                layer.rollBack()
                raise
            row_values, has_error = self._batch_result_values_for_feature(layer, feat, geom_type, mesh, face_index, mode, field_names)
            has_feature_errors = has_feature_errors or has_error
            for field_name, value in row_values.items():
                layer.changeAttributeValue(feat.id(), field_indexes[field_name], value)
            result_rows.append(row_values)

        if not layer.commitChanges():
            layer.rollBack()
            raise ValueError("Failed to save batch results to input file.")

        return field_names, result_rows, has_feature_errors

    def _write_batch_csv(self, vector_path, field_names, result_rows):
        csv_path = os.path.splitext(vector_path)[0] + ".csv"
        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=field_names)
                writer.writeheader()
                writer.writerows(result_rows)
        except OSError as e:
            raise ValueError(f"Failed to write CSV output: {e}") from e

    def _batch_length_divisor(self):
        return 1000.0 if self.batch_output_unit.currentText() in ('kilometers', 'square kilometers') else 1.0

    def _batch_area_divisor(self):
        return 1000000.0 if self.batch_output_unit.currentText() == 'square kilometers' else 1.0

    def closeEvent(self, event):
        if self.map_tool:
            self.iface.mapCanvas().unsetMapTool(self.map_tool)
        self._clear_measurement_state()
        event.accept()

def closeEvent(self, event):
    if self.map_tool:
        self.iface.mapCanvas().unsetMapTool(self.map_tool)
    self._clear_measurement_state()
    self.deleteLater()
    event.accept()
