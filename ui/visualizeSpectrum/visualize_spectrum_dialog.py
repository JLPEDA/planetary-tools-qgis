# -*- coding: utf-8 -*-

import os
import csv

from qgis.PyQt import uic
from qgis.PyQt import QtWidgets
from qgis.core import QgsProject, QgsMapLayer, QgsVectorLayer
from PyQt5.QtWidgets import QFileDialog, QDialogButtonBox, QMessageBox, QLineEdit, QPushButton
from qgis.gui import QgsProcessingMultipleSelectionDialog

# This loads your .ui file so that PyQt can populate your plugin with the elements from Qt Designer
FORM_CLASS, _ = uic.loadUiType(os.path.join(
    os.path.dirname(__file__), 'visualize_spectrum_dialog_base.ui'))


class VisualizeSpectrumDialog(QtWidgets.QDialog, FORM_CLASS):
    def __init__(self, parent=None):
        """Constructor."""
        super(VisualizeSpectrumDialog, self).__init__(parent)
        # Set up the user interface from Designer through FORM_CLASS.
        # After self.setupUi() you can access any designer object by doing
        # self.<objectname>, and you can use autoconnect slots - see
        # http://qt-project.org/doc/qt-4.8/designer-using-a-ui-file.html
        # #widgets-and-dialogs-with-auto-connect
        self.setupUi(self)

        # If you have a default CSV stored with your plugin:
        # e.g. "default_wavelengths.csv" in the same folder
        self.defaultCsvPath = os.path.join(
            os.path.dirname(__file__), 
            'hayabusa2_nirs3_wavelengths.csv'
        )

        self.l2drcCsvPath = os.path.join(
            os.path.dirname(__file__), 
            'hayabusa2_L2drc_wavelengths.csv'
        )

        self.inputLayer = None
        self.inputLayers = []
        self.wlFieldMap = None
        self.inputOncLayer = None
        self.l2drcWlFieldMap = None
        self.selectedInputLayerIds = []
        
        # Update the button labels.
        okButton = self.buttonBox.button(QDialogButtonBox.Ok)
        cancelButton = self.buttonBox.button(QDialogButtonBox.Cancel)
        okButton.setText("Select Point")  # Update the OK button label.
        cancelButton.setText("Close")  # Update the Cancel button label.

        # Connect the radio button change events.
        self.useDefaultRadioButton.toggled.connect(self._updateCsvInputState)

        # Connect the Browse button.
        self.browseCsvFileButton.clicked.connect(self._browseCsvFile)
        self._setup_input_layer_selector()
    
    def setup(self):
        # Set up the layer selector.
        self._populateLayers()

        # Set the initial state.
        self._updateCsvInputState()

        self.inputLayer = None
        self.inputLayers = []
        self.wlFieldMap = None
        self.inputOncLayer = None
        self.l2drcWlFieldMap = None
        self.selectedInputLayerIds = []
        self.inputLayerLineEdit.setText("0 Layers Selected")
    
    def accept(self):
        try:
            errorMsg = self._validateForm()
            if (errorMsg):
                raise ValueError(errorMsg)

            selected_layers = self._resolve_selected_input_layers()
            if not selected_layers:
                raise ValueError("Input layer does not exist.")
            self.inputLayers = selected_layers
            self.inputLayer = selected_layers[0]
        
            csvPath = self.defaultCsvPath
            if self.useCsvRadioButton.isChecked():
                csvPath = self.wavelengthCsvPathLineEdit.text().strip()
            self.wlFieldMap = self._loadFieldWavelengthCsv(csvPath)

            if self.displayOncSpectrumCheckBox.isChecked():
                self.inputOncLayer = QgsProject.instance().mapLayer(self.inputOncLayerComboBox.currentData())
                if not self.inputOncLayer:
                    raise ValueError("ONC layer does not exist.")
                
                if not os.path.exists(self.l2drcCsvPath):
                    raise ValueError("L2drc Wavelength CSV not found. Check plugin installation.")
                self.l2drcWlFieldMap = self._loadFieldWavelengthCsv(self.l2drcCsvPath)

            # Close the dialog.
            super().accept()
        except ValueError as e:
            self._showErrorMessage(str(e))

    def _populateLayers(self):
        """Retrieve all project layers and populate the combo boxes."""
        self.inputOncLayerComboBox.clear()
        self._input_layer_options = []
        layers = QgsProject.instance().mapLayers().values()  # Retrieve all layers.
        for layer in layers:
            if layer.type() == QgsMapLayer.VectorLayer:
                option = f"{layer.name()} ({layer.id()})"
                self._input_layer_options.append((option, layer.id()))
            elif layer.type() == QgsMapLayer.RasterLayer:
                self.inputOncLayerComboBox.addItem(layer.name(), layer.id())  # Only raster layers are available for ONC.

    def _setup_input_layer_selector(self):
        self.inputLayerComboBox.hide()
        self.inputLayerLineEdit = QLineEdit(self)
        self.inputLayerLineEdit.setReadOnly(True)
        self.inputLayerLineEdit.setText("0 Layers Selected")
        self.inputLayerSelectButton = QPushButton("...", self)
        self.inputLayerSelectButton.clicked.connect(self._select_input_layers)

        parent_layout = self.gridLayout
        parent_layout.addWidget(self.inputLayerLineEdit, 0, 1)
        parent_layout.addWidget(self.inputLayerSelectButton, 0, 2)

    def _select_input_layers(self):
        layer_options = []
        option_to_id = {}
        for option, layer_id in self._input_layer_options:
            layer_options.append(option)
            option_to_id[option] = layer_id

        selected_options = []
        selected_set = set(self.selectedInputLayerIds)
        for opt in layer_options:
            if option_to_id[opt] in selected_set:
                selected_options.append(opt)

        dialog = QgsProcessingMultipleSelectionDialog(
            availableOptions=layer_options,
            selectedOptions=selected_options,
            parent=self,
        )
        if dialog.exec_() == dialog.Accepted:
            picked = dialog.selectedOptions()
            self.selectedInputLayerIds = [option_to_id[p] for p in picked if p in option_to_id]
            self.inputLayerLineEdit.setText(f"{len(self.selectedInputLayerIds)} Layers Selected")
    
    def _updateCsvInputState(self):
        """Enable or disable CSV input according to the radio button state."""
        isDefault = self.useDefaultRadioButton.isChecked()
        self.wavelengthCsvPathLineEdit.setEnabled(not isDefault)
        self.browseCsvFileButton.setEnabled(not isDefault)

    def _browseCsvFile(self):
        """Show a file selection dialog to obtain the CSV path."""
        csvFile, _ = QFileDialog.getOpenFileName(self, "Select Wavelength CSV", "", "CSV Files (*.csv)")
        if csvFile:  # Set the text box path if a file was selected.
            self.wavelengthCsvPathLineEdit.setText(csvFile)
    
    def _validateForm(self):
        """
        Validate the dialog inputs. Return a string error message if invalid.
        Otherwise return empty/None if all good.
        """
        # Input layer
        if not self.selectedInputLayerIds:
            return "No input layer selected."

        # CSV
        if self.useCsvRadioButton.isChecked():
            csvPath = self.wavelengthCsvPathLineEdit.text().strip()
            if not csvPath or not os.path.exists(csvPath):
                return "CSV path does not exist."
        else:
            # default CSV also should exist
            if not os.path.exists(self.defaultCsvPath):
                return "Default CSV not found. Check plugin installation."

        # ONC input layer
        if self.displayOncSpectrumCheckBox.isChecked():
            inputOncLayer = self.inputOncLayerComboBox.currentData()
            if not inputOncLayer:
                return "No onc input layer selected."

        return None

    def _resolve_selected_input_layers(self):
        layers = []
        if self.selectedInputLayerIds:
            for layer_id in self.selectedInputLayerIds:
                layer = QgsProject.instance().mapLayer(layer_id)
                if layer and isinstance(layer, QgsVectorLayer):
                    layers.append(layer)
        return layers

    def _loadFieldWavelengthCsv(self, csvPath):
        """
        Reads a CSV without headers.
        Assumes:
          - First column is `field_name`
          - Second column is `wavelength`
        Returns:
          A dict { field_name: float(wavelength) }
        """
        if not os.path.exists(csvPath):
            raise FileNotFoundError(f"CSV not found: {csvPath}")
        
        fieldMap = {}
        with open(csvPath, "r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 2:
                    raise ValueError("Wavelength CSV row does not have enough columns (expected 2).")
                fname = row[0].strip()
                try:
                    wv = float(row[1].strip())
                except ValueError:
                    raise ValueError(f"Could not read the wavelength CSV. Invalid wavelength value in row: {row}")
                fieldMap[fname] = wv

        if not fieldMap:
            raise ValueError("No valid rows in the CSV.")
        return fieldMap


    def _showErrorMessage(self, message):
        """Display an error message."""
        QMessageBox.critical(self, "Error", message)  # Display a critical error message.
    
