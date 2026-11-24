"""TIR Temperature Compare Dialog - Feature 8: Compare temperature data with different emissivity."""

import os
import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QPushButton, QGroupBox, QMessageBox, QSizePolicy,
    QDoubleSpinBox, QFileDialog, QSlider, QWidget, QLineEdit, QRadioButton
)
from PyQt5.QtCore import Qt
from qgis.PyQt import QtWidgets, QtCore
from qgis.core import QgsMessageLog, Qgis

from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

from ..core.emissivity import (
    EmissivityCanceled,
    check_canceled,
    collect_input_files,
    detect_input_type,
    preview_fits,
    process_csv,
    process_fits,
    process_gpkg,
)


class TirCompareDialog(QDialog):
    """Dialog for TIR temperature comparison with different emissivity values."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("TIR Temperature Comparison")
        self.setMinimumSize(900, 700)
        self._data_orig = None
        self._data_new = None
        self._eps_1 = 0.9
        self._eps_2 = 0.5
        self._input_type = None  # 'fits', 'csv', 'gpkg'
        self._info_text = None
        self._table_path = None
        self._progress = None
        self._setup_ui()

    def _default_table_path(self):
        plugin_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(plugin_root, "assets", "temp_radiance_table.csv")

    def _resolve_table_path(self):
        if self._table_path:
            return self._table_path

        default_table_path = self._default_table_path()
        if os.path.isfile(default_table_path):
            self._table_path = default_table_path
            QgsMessageLog.logMessage(
                f"Using default TIR conversion table: {self._table_path}",
                "JAXA QGIS Plugin",
                Qgis.Info,
            )
            return self._table_path

        QMessageBox.warning(self, "Warning", "Default conversion table CSV was not found.")
        return None

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)

        # --- Input parameters ---
        input_group = QGroupBox("Input Parameters")
        form = QFormLayout()

        input_mode_layout = QHBoxLayout()
        self.radio_input_file = QRadioButton("File")
        self.radio_input_folder = QRadioButton("Folder")
        self.radio_input_file.setChecked(True)
        self.radio_input_file.toggled.connect(self._update_path_placeholders)
        self.radio_input_folder.toggled.connect(self._update_path_placeholders)
        input_mode_layout.addWidget(self.radio_input_file)
        input_mode_layout.addWidget(self.radio_input_folder)
        input_mode_layout.addStretch()
        form.addRow("Input Data", input_mode_layout)

        file_layout = QHBoxLayout()
        self.txt_input = QLineEdit()
        self.txt_input.setReadOnly(True)
        btn_browse = QPushButton("...")
        btn_browse.setFixedWidth(30)
        btn_browse.clicked.connect(self._browse_input)
        file_layout.addWidget(self.txt_input, 1)
        file_layout.addWidget(btn_browse)
        form.addRow("", file_layout)

        # Emissivity
        self.spin_emissivity_1 = QDoubleSpinBox()
        self.spin_emissivity_1.setRange(0.0, 1.0)
        self.spin_emissivity_1.setDecimals(3)
        self.spin_emissivity_1.setSingleStep(0.01)
        self.spin_emissivity_1.setValue(0.9)
        form.addRow("Emissivity 1", self.spin_emissivity_1)

        self.spin_emissivity_2 = QDoubleSpinBox()
        self.spin_emissivity_2.setRange(0.0, 1.0)
        self.spin_emissivity_2.setDecimals(3)
        self.spin_emissivity_2.setSingleStep(0.01)
        self.spin_emissivity_2.setValue(0.5)
        form.addRow("Emissivity 2", self.spin_emissivity_2)

        table_layout = QHBoxLayout()
        self.txt_table = QLineEdit()
        self.txt_table.setPlaceholderText("Temperature-Radiance Table CSV Path...")
        self.txt_table.setReadOnly(True)
        btn_table = QPushButton("...")
        btn_table.setFixedWidth(30)
        btn_table.clicked.connect(self._browse_table)
        table_layout.addWidget(self.txt_table, 1)
        table_layout.addWidget(btn_table)
        form.addRow("Conversion Table (Optional)", table_layout)

        # Output file (optional)
        out_layout = QHBoxLayout()
        self.txt_output = QLineEdit()
        self.txt_output.setReadOnly(True)
        btn_out = QPushButton("...")
        btn_out.setFixedWidth(30)
        btn_out.clicked.connect(self._browse_output)
        out_layout.addWidget(self.txt_output, 1)
        out_layout.addWidget(btn_out)
        form.addRow("Output", out_layout)

        # Action buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        self.btn_view = QPushButton("Preview")
        self.btn_view.setFixedWidth(120)
        self.btn_view.clicked.connect(self._view)
        btn_layout.addWidget(self.btn_view)
        self.btn_run = QPushButton("Run")
        self.btn_run.setFixedWidth(120)
        self.btn_run.clicked.connect(self._run)
        btn_layout.addWidget(self.btn_run)
        btn_layout.addStretch()
        form.addRow(btn_layout)

        input_group.setLayout(form)
        main_layout.addWidget(input_group)

        # --- Comparison view (for FITS) ---
        self.compare_widget = QWidget()
        compare_layout = QVBoxLayout(self.compare_widget)

        viewer_widget = QWidget()
        viewer_widget.setMaximumWidth(760)
        viewer_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        viewer_layout = QVBoxLayout(viewer_widget)
        viewer_layout.setContentsMargins(0, 0, 0, 0)

        # Slider for swipe position
        slider_layout = QHBoxLayout()
        slider_layout.addWidget(QLabel("Swipe Position"))
        self.slider_swipe = QSlider(Qt.Horizontal)
        self.slider_swipe.setRange(0, 100)
        self.slider_swipe.setValue(50)
        self.slider_swipe.valueChanged.connect(self._update_swipe)
        slider_layout.addWidget(self.slider_swipe)
        viewer_layout.addLayout(slider_layout)

        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)
        self.toolbar = NavigationToolbar(self.canvas, self)
        viewer_layout.addWidget(self.toolbar)
        viewer_layout.addWidget(self.canvas)

        viewer_row_layout = QHBoxLayout()
        viewer_row_layout.addStretch()
        viewer_row_layout.addWidget(viewer_widget)
        viewer_row_layout.addStretch()
        compare_layout.addLayout(viewer_row_layout, 1)

        main_layout.addWidget(self.compare_widget)
        self.compare_widget.setVisible(False)

        self.im = None
        self.vline = None
        self.label_left = None
        self.label_right = None
        self._input_path = None
        self._output_path = None
        self._update_path_placeholders()

    def _update_path_placeholders(self):
        if self.radio_input_folder.isChecked():
            self.txt_input.setPlaceholderText("Input Folder Path...")
            self.txt_output.setPlaceholderText("Output Folder Path...")
        else:
            self.txt_input.setPlaceholderText("Input File Path...")
            self.txt_output.setPlaceholderText("Output File Path...")

    # ------------------------------------------------------------------
    def _browse_input(self):
        if self.radio_input_folder.isChecked():
            path = QFileDialog.getExistingDirectory(self, "Select TIR Input Folder", "")
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select TIR Input File", "",
                "All Supported (*.fits *.fit *.csv *.gpkg);;FITS (*.fits *.fit);;CSV (*.csv);;GeoPackage (*.gpkg)"
            )
        if path:
            self._reset_compare_view()
            self._input_path = path
            self.txt_input.setText(path)
            self._output_path = None
            self.txt_output.setText("")
            if self.radio_input_folder.isChecked():
                self._input_type = 'folder'
            else:
                self._input_type = detect_input_type(path)

    def _browse_output(self):
        if self.radio_input_folder.isChecked():
            path = QFileDialog.getExistingDirectory(self, "Select Output Folder", "")
        else:
            if self._input_type == 'fits':
                flt = "FITS (*.fits *.fit);;All Files (*)"
            elif self._input_type == 'csv':
                flt = "CSV (*.csv);;All Files (*)"
            elif self._input_type == 'gpkg':
                flt = "GeoPackage (*.gpkg);;All Files (*)"
            else:
                flt = "CSV (*.csv);;FITS (*.fits *.fit);;All Files (*)"
            path, _ = QFileDialog.getSaveFileName(
                self, "Select Output File", "",
                flt
            )
        if path:
            if self._input_type == 'fits' and self._input_path:
                output_base, _ = os.path.splitext(path)
                _, input_ext = os.path.splitext(self._input_path)
                path = output_base + input_ext
                
            self._output_path = path
            self.txt_output.setText(path)

    def _browse_table(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Conversion Table CSV", "",
            "CSV (*.csv);;All Files (*)"
        )
        if path:
            self._reset_compare_view()
            self._table_path = path
            self.txt_table.setText(path)

    def _reset_compare_view(self):
        self._data_orig = None
        self._data_new = None
        self._info_text = None
        self.im = None
        self.vline = None
        self.label_left = None
        self.label_right = None
        self.slider_swipe.blockSignals(True)
        self.slider_swipe.setValue(50)
        self.slider_swipe.blockSignals(False)
        self.figure.clear()
        self.canvas.draw_idle()
        self.compare_widget.setVisible(False)

    # ------------------------------------------------------------------
    def _view(self):
        if not self._input_path:
            QMessageBox.warning(self, "Warning", "Please select an input file.")
            return
        if self._input_type != 'fits':
            QMessageBox.warning(self, "Warning", "View is only available for FITS input.")
            return
        table_path = self._resolve_table_path()
        if not table_path:
            return
        if not os.path.exists(table_path):
            QMessageBox.warning(self, "Warning", "Conversion table CSV was not found.")
            return

        eps_1 = self.spin_emissivity_1.value()
        eps_2 = self.spin_emissivity_2.value()
        if eps_1 <= 0.0 or eps_2 <= 0.0:
            QMessageBox.warning(self, "Warning", "Both emissivities must be greater than 0.")
            return

        try:
            self._preview_fits(eps_1, eps_2)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    # ------------------------------------------------------------------
    def _run(self):
        if self._progress is not None:
            return
        if not self._input_path:
            QMessageBox.warning(self, "Warning", "Please select an input file.")
            return
        table_path = self._resolve_table_path()
        if not table_path:
            return
        if not os.path.exists(table_path):
            QMessageBox.warning(self, "Warning", "Conversion table CSV was not found.")
            return
        if not self._output_path:
            QMessageBox.warning(self, "Warning", "Please select an output path.")
            return

        eps_1 = self.spin_emissivity_1.value()
        eps_2 = self.spin_emissivity_2.value()
        if eps_1 <= 0.0 or eps_2 <= 0.0:
            QMessageBox.warning(self, "Warning", "Both emissivities must be greater than 0.")
            return

        progress = None
        disabled_controls = []
        try:
            # Create the progress dialog.
            progress = QtWidgets.QProgressDialog("processing emissivity conversion...", "Cancel", 0, 100, self)
            progress.setWindowModality(QtCore.Qt.WindowModal)
            self._progress = progress
            progress.setMinimumDuration(0)
            progress.setAutoReset(False)
            disabled_controls = [
                (widget, widget.isEnabled())
                for widget in self.findChildren(QWidget, "", Qt.FindDirectChildrenOnly)
                if widget is not progress
            ]
            for widget, _ in disabled_controls:
                widget.setEnabled(False)
            progress.setValue(0)
            progress.show()
            QtWidgets.QApplication.processEvents()

            progress.setLabelText(f"Reading input data...")
            progress.setValue(10)
            QtWidgets.QApplication.processEvents()
            check_canceled(self._is_canceled)

            if self._input_type == 'folder':
                progress.setLabelText("Processing folder...")
                progress.setValue(0)
                QtWidgets.QApplication.processEvents()
                self._process_folder(eps_1, eps_2, progress)
            elif self._input_type == 'fits':
                progress.setLabelText("Processing FITS file...")
                progress.setValue(30)
                QtWidgets.QApplication.processEvents()
                self._process_fits(eps_1, eps_2)
            elif self._input_type == 'csv':
                progress.setLabelText("Processing CSV file...")
                progress.setValue(30)
                QtWidgets.QApplication.processEvents()
                self._process_csv(eps_1, eps_2)
            elif self._input_type == 'gpkg':
                progress.setLabelText("Processing GeoPackage file...")
                progress.setValue(30)
                QtWidgets.QApplication.processEvents()
                self._process_gpkg(eps_1, eps_2)
            else:
                QMessageBox.warning(self, "Warning", "Unsupported file format.")
            progress.setValue(100)
            QtWidgets.QApplication.processEvents()
        except EmissivityCanceled:
            QgsMessageLog.logMessage("Emissivity conversion cancelled.", "JAXA QGIS Plugin", Qgis.Info)
            QMessageBox.information(self, "Cancelled", "Processing was cancelled.")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
        finally:
            if progress is not None:
                progress.close()
            for widget, enabled in disabled_controls:
                widget.setEnabled(enabled)
            self._progress = None
            QtWidgets.QApplication.processEvents()

    def _is_canceled(self):
        if self._progress is None:
            return False
        QtWidgets.QApplication.processEvents()
        return self._progress.wasCanceled()

    def reject(self):
        if self._progress is not None:
            self._progress.cancel()
            return
        super().reject()

    def closeEvent(self, event):
        if self._progress is not None:
            self._progress.cancel()
            event.ignore()
            return
        super().closeEvent(event)

    # ------------------------------------------------------------------
    def _process_folder(self, eps_1, eps_2, progress):
        self.compare_widget.setVisible(False)
        self._data_orig = None
        self._data_new = None

        # Process the folder.
        self.input_files = collect_input_files(self._input_path)
        if not self.input_files:
            raise ValueError("No supported input files were found in the selected folder.")
        
        progress.setMaximum(len(self.input_files))
        progress.setValue(0)

        failed_files = []
        saved_paths = []
        for i, input_path in enumerate(self.input_files, start=1):
            progress.setLabelText(f"Processing folder...\n{os.path.basename(input_path)}")
            progress.setValue(i - 1)
            QtWidgets.QApplication.processEvents()

            check_canceled(self._is_canceled)
            try:
                input_type = detect_input_type(input_path)
                if input_type == "fits":
                    paths, _, _ = process_fits(input_path, self._table_path, self._output_path, eps_1, eps_2, canceled=self._is_canceled)
                    saved_paths.extend(paths)
                elif input_type == "csv":
                    saved_paths.extend(process_csv(input_path, self._table_path, self._output_path, eps_1, eps_2, canceled=self._is_canceled))
                elif input_type == "gpkg":
                    saved_paths.extend(process_gpkg(input_path, self._table_path, self._output_path, eps_1, eps_2, canceled=self._is_canceled))
            except EmissivityCanceled:
                raise
            except Exception as e:
                failed_files.append(f"{os.path.basename(input_path)}: {e}")
                QgsMessageLog.logMessage(
                    f"Emissivity correction skipped file={input_path}: {e}",
                    "JAXA QGIS Plugin",
                    Qgis.Warning,
                )
            progress.setValue(i)
            QtWidgets.QApplication.processEvents()

        check_canceled(self._is_canceled)
        message = f"Folder processing complete. \nOutput files: {len(saved_paths)}"

        if failed_files:
            message += f"\n\nFiles with errors: {len(failed_files)}\n"
            message += "\n".join(failed_files[:10])
            if len(failed_files) > 10:
                message += f"\nShowing 10 of {len(failed_files)} error files."

        if not saved_paths:
            QMessageBox.critical(self, "Error", message)
        elif failed_files:
            QMessageBox.warning(self, "Warning", message)
        else:
            QMessageBox.information(self, "Success", message)

    def _process_fits(self, eps_1, eps_2, input_path=None, show_compare=True, show_message=True):
        input_path = input_path or self._input_path
        saved_paths, temp1, temp2 = process_fits(input_path, self._table_path, self._output_path, eps_1, eps_2, canceled=self._is_canceled)
        self._data_orig = temp1
        self._data_new = temp2
        self._eps_1 = eps_1
        self._eps_2 = eps_2

        self.compare_widget.setVisible(show_compare)
        if show_compare:
            self._init_compare_view()

        if show_message:
            QMessageBox.information(self, "Success", "Output saved to:\n" + "\n".join(saved_paths))
        return saved_paths

    def _preview_fits(self, eps_1, eps_2):
        temp1, temp2 = preview_fits(self._input_path, self._table_path, eps_1, eps_2)
        self._data_orig = temp1
        self._data_new = temp2
        self._eps_1 = eps_1
        self._eps_2 = eps_2
        self.compare_widget.setVisible(True)
        self._init_compare_view()

    def _process_csv(self, eps_1, eps_2, input_path=None, show_message=True):
        input_path = input_path or self._input_path
        saved_paths = process_csv(input_path, self._table_path, self._output_path, eps_1, eps_2, canceled=self._is_canceled)
        self.compare_widget.setVisible(False)
        if show_message:
            QMessageBox.information(self, "Success", "Output saved to:\n" + "\n".join(saved_paths))
        return saved_paths

    def _process_gpkg(self, eps_1, eps_2, input_path=None, show_message=True):
        input_path = input_path or self._input_path
        saved_paths = process_gpkg(input_path, self._table_path, self._output_path, eps_1, eps_2, canceled=self._is_canceled)
        self.compare_widget.setVisible(False)
        if show_message:
            QMessageBox.information(self, "Success", "Output saved to:\n" + "\n".join(saved_paths))
        return saved_paths

    # ------------------------------------------------------------------
    # FITS comparison view
    # ------------------------------------------------------------------
    def _init_compare_view(self):
        if self._data_orig is None or self._data_new is None:
            return

        swipe_pct = self.slider_swipe.value() / 100.0
        _, cols = self._data_orig.shape
        split_col = int(cols * swipe_pct)

        composite = np.empty_like(self._data_orig)
        composite[:, :split_col] = self._data_orig[:, :split_col]
        composite[:, split_col:] = self._data_new[:, split_col:]

        vmin = min(np.nanmin(self._data_orig), np.nanmin(self._data_new))
        vmax = max(np.nanmax(self._data_orig), np.nanmax(self._data_new))

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        self.im = ax.imshow(composite, cmap='inferno', vmin=vmin, vmax=vmax, origin='upper')
        self.vline = ax.axvline(x=split_col, color='white', linewidth=2, linestyle='--')
        self.label_left = ax.text(
            max(split_col / 2, 5), 10, f"emissivity {self._eps_1}",
            color='white', fontsize=10, ha='center', va='top',
            bbox=dict(facecolor='black', alpha=0.5, boxstyle='round')
        )
        self.label_right = ax.text(
            split_col + (cols - split_col) / 2, 10, f"emissivity {self._eps_2}",
            color='white', fontsize=10, ha='center', va='top',
            bbox=dict(facecolor='black', alpha=0.5, boxstyle='round')
        )
        self._info_text = ax.text(0.05, 0.05, '', color='white', fontsize=11,
                        transform=ax.transAxes,
                        bbox=dict(facecolor='black', alpha=0.5, boxstyle='round'))
        ax.axis('off')
        ax.set_title("Temperature Comparison")
        self.figure.colorbar(self.im, ax=ax, label="Temperature (K)")
        self.figure.subplots_adjust(left=0.10, right=0.90, top=0.88, bottom=0.08)
        self.canvas.draw_idle()
    
    def _update_swipe(self):
        if self._data_orig is None or self._data_new is None:
            return
        if self.im is None:
            self._init_compare_view()
            return

        swipe_pct = self.slider_swipe.value() / 100.0
        _, cols = self._data_orig.shape
        split_col = int(cols * swipe_pct)

        composite = np.empty_like(self._data_orig)
        composite[:, :split_col] = self._data_orig[:, :split_col]
        composite[:, split_col:] = self._data_new[:, split_col:]

        self.im.set_data(composite)
        self.vline.set_xdata([split_col, split_col])

        self.label_left.set_position((max(split_col / 2, 5), 10))
        self.label_left.set_visible(split_col > 40)
        self.label_right.set_position((split_col + (cols - split_col) / 2, 10))
        self.label_right.set_visible(split_col < cols - 40)

        self.canvas.draw_idle()
        
    def _on_mouse_move(self, event):
        if self._info_text is None:
            return
        if event.xdata is None or event.ydata is None:
            self._info_text.set_text('')
            self.canvas.draw_idle()
            return
        if self._data_orig is None:
            return

        col = int(event.xdata + 0.5)
        row = int(event.ydata + 0.5)
        rows, cols = self._data_orig.shape
        if 0 <= row < rows and 0 <= col < cols:
            v_orig = self._data_orig[row, col]
            v_new = self._data_new[row, col]
            self._info_text.set_text(
                f"(x={col}, y={row})\n"
                f"emissivity {self._eps_1}: {v_orig:.2f} K\n"
                f"emissivity {self._eps_2}: {v_new:.2f} K"
            )
            self.canvas.draw_idle()
        else:
            self._info_text.set_text('')
            self.canvas.draw_idle()

    # ------------------------------------------------------------------
