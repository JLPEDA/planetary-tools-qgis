# -*- coding: utf-8 -*-

import csv
import os
import traceback
import numpy as np

from qgis.PyQt import QtWidgets, uic
from qgis.PyQt.QtCore import pyqtSignal, QUrl, QObject, pyqtProperty, QVariant

from qgis.core import (
    QgsFeatureRequest,
    QgsGeometry,
    QgsSpatialIndex,
    QgsRectangle,
    QgsPointXY,
    QgsWkbTypes,
    QgsMessageLog,
    Qgis,
    QgsProject,
    QgsVectorLayer,
)
from qgis.analysis import QgsZonalStatistics
from qgis.gui import QgsMapTool, QgsRubberBand
from qgis.gui import QgsProcessingMultipleSelectionDialog

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMessageBox, QFileDialog, QLabel, QLineEdit, QPushButton
from PyQt5.QtGui import QColor
from ...utils.webengine_macos import ensure_webengine_frameworks

try:
    from PyQt5.QtWebEngineWidgets import QWebEngineView, QWebEnginePage
    from PyQt5.QtWebChannel import QWebChannel

    webengineAvailable = True
except ImportError:
    webengineAvailable = False

FORM_CLASS, _ = uic.loadUiType(
    os.path.join(os.path.dirname(__file__), "visualize_spectrum_dockwidget_base.ui")
)


class VisualizeSpectrumDockWidget(QtWidgets.QDockWidget, FORM_CLASS):
    closingPlugin = pyqtSignal()

    def __init__(self, parent=None):
        super(VisualizeSpectrumDockWidget, self).__init__(parent)
        self.setupUi(self)

        self.canvas = None
        self.inputLayer = None
        self.inputLayers = []
        self.wlFieldMap = None
        self.inputOncLayer = None
        self.l2drcWlFieldMap = None

        self.browser = None
        self.webManager = None
        self.mapTool = None
        self.last_export_rows = []
        self.selectedInputLayerIds = []
        self._input_layer_options = []

        self._build_controls()

        if webengineAvailable:
            try:
                ensure_webengine_frameworks()
            except (RuntimeError, OSError) as exc:
                QgsMessageLog.logMessage(str(exc), "JAXA QGIS Plugin", Qgis.Critical)
                QMessageBox.critical(self, "Spectrum display setup failed", str(exc))
                return
            self.browser = QWebEngineView(self)
            self.page = QWebEnginePage(self)
            self.browser.setPage(self.page)
            self.browser.load(
                QUrl.fromLocalFile(
                    os.path.join(os.path.abspath(os.path.dirname(__file__)), "html/graphViewer.html")
                )
            )
            self.gridLayout.addWidget(self.browser, 1, 0)

            self.channel = QWebChannel()
            self.webManager = WebManager(self)
            self.channel.registerObject("backend", self.webManager)
            self.page.setWebChannel(self.channel)

    def _build_controls(self):
        controls = QtWidgets.QWidget(self)
        root = QtWidgets.QVBoxLayout(controls)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        dataset_row = QtWidgets.QHBoxLayout()
        dataset_row.addWidget(QLabel("Input Layer"))
        self.inputLayerLineEdit = QLineEdit(self)
        self.inputLayerLineEdit.setReadOnly(True)
        dataset_row.addWidget(self.inputLayerLineEdit, 1)
        self.inputLayerSelectButton = QPushButton("...", self)
        self.inputLayerSelectButton.clicked.connect(self._select_input_layers)
        dataset_row.addWidget(self.inputLayerSelectButton)

        self.exportCsvButton = QPushButton("Export CSV", self)
        self.exportCsvButton.clicked.connect(self._export_spectrum_csv)
        dataset_row.addWidget(self.exportCsvButton)
        root.addLayout(dataset_row)

        axis_row = QtWidgets.QHBoxLayout()
        axis_row.addWidget(QLabel("X min"))
        self.xMinEdit = QLineEdit(self)
        self.xMinEdit.setFixedWidth(70)
        axis_row.addWidget(self.xMinEdit)
        axis_row.addWidget(QLabel("X max"))
        self.xMaxEdit = QLineEdit(self)
        self.xMaxEdit.setFixedWidth(70)
        axis_row.addWidget(self.xMaxEdit)

        axis_row.addWidget(QLabel("Y min"))
        self.yMinEdit = QLineEdit(self)
        self.yMinEdit.setFixedWidth(70)
        axis_row.addWidget(self.yMinEdit)
        axis_row.addWidget(QLabel("Y max"))
        self.yMaxEdit = QLineEdit(self)
        self.yMaxEdit.setFixedWidth(70)
        axis_row.addWidget(self.yMaxEdit)

        self.applyAxisButton = QPushButton("Apply Axis", self)
        self.applyAxisButton.clicked.connect(self._apply_axis_range)
        axis_row.addWidget(self.applyAxisButton)
        root.addLayout(axis_row)

        self.gridLayout.addWidget(controls, 0, 0)
        self.gridLayout.setRowStretch(0, 0)
        self.gridLayout.setRowStretch(1, 1)
        self.gridLayout.setVerticalSpacing(4)

    def setup(self, canvas, inputLayer, wlFieldMap, inputOncLayer=None, l2drcWlFieldMap=None, inputLayers=None):
        self.canvas = canvas
        self.inputLayer = inputLayer
        self.inputLayers = inputLayers[:] if inputLayers else ([inputLayer] if inputLayer else [])
        self.wlFieldMap = wlFieldMap
        self.inputOncLayer = inputOncLayer
        self.l2drcWlFieldMap = l2drcWlFieldMap
        self.mapTool = None
        self.selectedInputLayerIds = [lyr.id() for lyr in self.inputLayers if lyr]
        self._populate_input_layer_options()
        self._update_input_layer_text()

    def closeEvent(self, event):
        if self.mapTool:
            self.canvas.unsetMapTool(self.mapTool)
            self.mapTool.clearSelection()
            self.mapTool = None

        if self.browser:
            self.browser.page().runJavaScript("clearChart()")
            self.browser.page().runJavaScript("clearChartZoom()")
        self.closingPlugin.emit()
        event.accept()

    def setMapTool(self):
        try:
            return self._activate_map_tool()
        except ValueError as e:
            self._showErrorMessage(str(e))
            self.close()
            return False

    def _activate_map_tool(self):
        if not self.inputLayers:
            raise ValueError("Input layer is not set.")

        if self.mapTool:
            self.canvas.unsetMapTool(self.mapTool)
            self.mapTool.clearSelection()
            self.mapTool = None

        self.mapTool = PolygonSelectionTool(self.canvas, self)
        self.canvas.setMapTool(self.mapTool)
        return True

    def _populate_input_layer_options(self):
        self._input_layer_options = []
        for layer in QgsProject.instance().mapLayers().values():
            if isinstance(layer, QgsVectorLayer):
                option = f"{layer.name()} ({layer.id()})"
                self._input_layer_options.append((option, layer.id()))

    def _update_input_layer_text(self):
        self.inputLayerLineEdit.setText(f"{len(self.selectedInputLayerIds)} Layers Selected")

    def _select_input_layers(self):
        layer_options = [option for option, _ in self._input_layer_options]
        option_to_id = {option: layer_id for option, layer_id in self._input_layer_options}
        selected_options = [option for option, layer_id in self._input_layer_options if layer_id in set(self.selectedInputLayerIds)]

        dialog = QgsProcessingMultipleSelectionDialog(
            availableOptions=layer_options,
            selectedOptions=selected_options,
            parent=self,
        )
        if dialog.exec_() != dialog.Accepted:
            return

        picked = dialog.selectedOptions()
        self.selectedInputLayerIds = [option_to_id[p] for p in picked if p in option_to_id]
        self.inputLayers = self._resolve_selected_input_layers()
        self.inputLayer = self.inputLayers[0] if self.inputLayers else None
        self._update_input_layer_text()
        if self.browser:
            self.browser.page().runJavaScript("clearChart()")
            self.browser.page().runJavaScript("clearChartZoom()")
        self.last_export_rows = []
        try:
            self._activate_map_tool()
        except ValueError as e:
            self._showErrorMessage(str(e))

    def _resolve_selected_input_layers(self):
        layers = []
        for layer_id in self.selectedInputLayerIds:
            layer = QgsProject.instance().mapLayer(layer_id)
            if layer and isinstance(layer, QgsVectorLayer):
                layers.append(layer)
        return layers

    def _apply_axis_range(self):
        if not self.browser:
            return

        def _num_or_null(text):
            t = text.strip()
            if t == "":
                return "null"
            try:
                float(t)
            except ValueError:
                raise ValueError("Axis values must be numeric.")
            return t

        try:
            x_min = _num_or_null(self.xMinEdit.text())
            x_max = _num_or_null(self.xMaxEdit.text())
            y_min = _num_or_null(self.yMinEdit.text())
            y_max = _num_or_null(self.yMaxEdit.text())
            script = f"setAxisRange({x_min}, {x_max}, {y_min}, {y_max});"
            self.browser.page().runJavaScript(script)
        except ValueError as e:
            self._showErrorMessage(str(e))

    def _export_spectrum_csv(self):
        rows = self.last_export_rows if self.last_export_rows else []
        if not rows:
            QMessageBox.information(self, "Info", "No spectrum data to export.")
            return

        out_path, _ = QFileDialog.getSaveFileName(self, "Export Spectrum CSV", "", "CSV Files (*.csv)")
        if not out_path:
            return

        if not out_path.lower().endswith(".csv"):
            out_path += ".csv"

        base_fieldnames = ["source_type", "dataset", "feature_id", "click_x", "click_y"]
        spectrum_fieldnames = []
        if self.wlFieldMap:
            spectrum_fieldnames.extend(self.wlFieldMap.keys())
        if self.l2drcWlFieldMap:
            for field_name in self.l2drcWlFieldMap.keys():
                if field_name not in spectrum_fieldnames:
                    spectrum_fieldnames.append(field_name)
        ordered_fieldnames = base_fieldnames + spectrum_fieldnames
        extra_fieldnames = sorted({k for r in rows for k in r.keys()} - set(ordered_fieldnames))
        fieldnames = ordered_fieldnames + extra_fieldnames
        with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        QMessageBox.information(self, "Success", f"CSV exported:\n{out_path}")

    def _showErrorMessage(self, message):
        QMessageBox.critical(self, "Error", message)


class PolygonSelectionTool(QgsMapTool):
    def __init__(self, canvas, mainWindow):
        super().__init__(canvas)
        self.mainWindow = mainWindow
        self.webManager = self.mainWindow.webManager
        self.canvas = self.mainWindow.canvas
        self.vectorLayers = self.mainWindow.inputLayers[:] if self.mainWindow.inputLayers else ([self.mainWindow.inputLayer] if self.mainWindow.inputLayer else [])
        self.wlFieldMap = self.mainWindow.wlFieldMap
        self.rasterLayer = self.mainWindow.inputOncLayer
        self.l2drcWlFieldMap = self.mainWindow.l2drcWlFieldMap
        self.layerContexts = []

        self.selectedIds = []
        self.rubberBands = []

        self.pointCount = 0
        self.spectrumData = []
        self.spectrumDataMulti = []

        self.defaultNameFiled = "fid"
        for vectorLayer in self.vectorLayers:
            fields = [field.name() for field in vectorLayer.fields()]
            nameField = self.defaultNameFiled
            if self.defaultNameFiled not in fields:
                pkIndexes = vectorLayer.primaryKeyAttributes()
                if len(pkIndexes) == 0:
                    nameField = None
                else:
                    nameField = fields[pkIndexes[0]]
            for wlFieldName in self.wlFieldMap.keys():
                if wlFieldName not in fields:
                    raise ValueError(f"Vector layer does not have required field: {wlFieldName} ({vectorLayer.name()})")
            self.layerContexts.append(
                {
                    "layer": vectorLayer,
                    "fields": fields,
                    "spatial_index": QgsSpatialIndex(vectorLayer.getFeatures()),
                    "nameField": nameField
                }
            )

        if self.rasterLayer and self.l2drcWlFieldMap:
            if self.rasterLayer.bandCount() != len(self.l2drcWlFieldMap):
                raise ValueError(f"ONC layer must have {len(self.l2drcWlFieldMap)} bands.")

        self.colors = [
            "#F3C300", "#875692", "#F38400", "#A1CAF1", "#BE0032", "#C2B280",
            "#848482", "#008856", "#E68FAC", "#0067A5", "#F99379", "#604E97",
            "#F6A600", "#B3446C", "#DCD300", "#882D17", "#8DB600", "#654522",
            "#E25822", "#2B3D26",
        ]

    def canvasReleaseEvent(self, event):
        try:
            point = self.canvas.getCoordinateTransform().toMapCoordinates(event.pos().x(), event.pos().y())
            pointGeometry = QgsGeometry.fromPointXY(QgsPointXY(point))
            clickCoordinates = [point.y(), point.x()]
            all_features = []
            feature_groups = []
            for context in self.layerContexts:
                layer = context["layer"]
                candidate_ids = context["spatial_index"].intersects(QgsRectangle(point, point))
                nameField = context["nameField"]
                features = []
                for feature in layer.getFeatures(QgsFeatureRequest(candidate_ids)):
                    if feature.geometry().contains(pointGeometry):
                        features.append(feature)
                if features:
                    feature_groups.append((layer, context["fields"], features, nameField))
                    all_features.extend(features)

            if all_features:
                featureIds = [f.id() for f in all_features]
                append_export_rows = bool(event.modifiers() & Qt.ShiftModifier and self.pointCount > 0)
                if event.modifiers() & Qt.ShiftModifier:
                    self.pointCount += 1
                else:
                    self.clearSelection()
                    self.pointCount = 1
                self.selectedIds.append(featureIds)

                color = self.colors[(self.pointCount - 1) % len(self.colors)]

                spectrumValue = []
                spectrumValueArray = []
                export_rows = []
                feature_color_index = 0
                for layer, fields, features, nameField in feature_groups:
                    for f in features:
                        attributes = f.attributes()
                        if nameField is not None:
                            featureName = attributes[fields.index(nameField)]
                        else:
                            featureName = f.id()
                        displayName = f"{layer.name()} / {featureName}"
                        subSpectrumValue = []
                        subSpectrumValueArray = []
                        base_row = {
                            "source_type": "vector",
                            "dataset": layer.name(),
                            "feature_id": featureName,
                            "click_x": point.x(),
                            "click_y": point.y(),
                        }

                        for k, v in self.wlFieldMap.items():
                            val = attributes[fields.index(k)]
                            subSpectrumValue.append({"wavelength": v, "value": val})
                            subSpectrumValueArray.append(val)
                            base_row[k] = val
                        export_rows.append(base_row)

                        spectrumValue.append(
                            {
                                "name": displayName,
                                "data": subSpectrumValue,
                                "color": self.colors[feature_color_index % len(self.colors)],
                            }
                        )
                        spectrumValueArray.append(subSpectrumValueArray)
                        feature_color_index += 1

                spectrumValueNpArray = np.array(spectrumValueArray)
                spectrumMedian = np.median(spectrumValueNpArray, axis=0)
                spectrumMean = np.mean(spectrumValueNpArray, axis=0)
                spectrumStd = np.std(spectrumValueNpArray, axis=0)

                multiSpectrumValue = []
                for i, v in enumerate(self.wlFieldMap.values()):
                    multiSpectrumValue.append(
                        {
                            "wavelength": v,
                            "value": float(spectrumMedian[i]),
                            "lowerError": float(spectrumMean[i] - spectrumStd[i]),
                            "upperError": float(spectrumMean[i] + spectrumStd[i]),
                        }
                    )
                self.spectrumDataMulti.append(
                    {
                        "name": f"({clickCoordinates[0]:3g}, {clickCoordinates[1]:3g})",
                        "data": multiSpectrumValue,
                        "color": color,
                    }
                )

                if self.rasterLayer and self.l2drcWlFieldMap:
                    combinedGeometry = QgsGeometry.unaryUnion([f.geometry() for f in all_features])
                    rasterValue = []
                    raster_export_row = {
                        "source_type": "onc",
                        "dataset": self.rasterLayer.name(),
                        "feature_id": "",
                        "click_x": point.x(),
                        "click_y": point.y(),
                    }
                    try:
                        for i, (k, v) in enumerate(self.l2drcWlFieldMap.items()):
                            bandValue = self.processRasterValues(combinedGeometry, i + 1)
                            median_value = bandValue[QgsZonalStatistics.Median]
                            rasterValue.append(
                                {
                                    "wavelength": v,
                                    "value": median_value,
                                    "lowerError": bandValue[QgsZonalStatistics.Mean] - bandValue[QgsZonalStatistics.StDev],
                                    "upperError": bandValue[QgsZonalStatistics.Mean] + bandValue[QgsZonalStatistics.StDev],
                                }
                            )
                            raster_export_row[k] = median_value
                    except KeyError:
                        rasterValue = []
                        raster_export_row = None

                    if raster_export_row is not None:
                        export_rows.append(raster_export_row)

                    spectrumValue.append(
                        {
                            "name": "onc",
                            "data": rasterValue,
                            "color": self.colors[len(all_features) % len(self.colors)],
                            "onc": True,
                        }
                    )
                    self.spectrumDataMulti.append(
                        {
                            "name": f"({clickCoordinates[0]:3g}, {clickCoordinates[1]:3g}) onc",
                            "data": rasterValue,
                            "color": color,
                            "onc": True,
                        }
                    )

                self.spectrumData = spectrumValue
                if append_export_rows:
                    self.mainWindow.last_export_rows.extend(export_rows)
                else:
                    self.mainWindow.last_export_rows = export_rows

                if self.webManager:
                    if self.pointCount >= 2:
                        if self.pointCount == 2:
                            self.webManager.spectrumData = {"multi": True, "data": self.spectrumDataMulti}
                        else:
                            if self.rasterLayer and self.l2drcWlFieldMap:
                                self.webManager.spectrumData = {"multi": True, "data": self.spectrumDataMulti[-2:]}
                            else:
                                self.webManager.spectrumData = {"multi": True, "data": self.spectrumDataMulti[-1:]}
                    else:
                        self.webManager.spectrumData = {"multi": False, "data": self.spectrumData}

                self.updateHighlight(all_features, color)

        except Exception as e:
            QMessageBox.critical(None, "Error", f"An unexpected error occurred: {str(e)}")
            QgsMessageLog.logMessage(
                f"An unexpected error occured: {traceback.format_exc()}",
                "JAXA QGIS Plugin",
                Qgis.Critical,
            )
            self.mainWindow.close()

    def updateHighlight(self, features, color):
        for feature in features:
            rubberBand = QgsRubberBand(self.canvas, QgsWkbTypes.PolygonGeometry)
            rubberBand.setColor(QColor(color))
            rubberBand.setWidth(2)
            fillColor = QColor(color)
            fillColor.setAlphaF(0.7)
            rubberBand.setFillColor(fillColor)
            geom = feature.geometry()
            if geom.isMultipart():
                for poly in geom.asMultiPolygon():
                    for ring in poly:
                        for point in ring:
                            rubberBand.addPoint(point)
            else:
                for ring in geom.asPolygon():
                    for point in ring:
                        rubberBand.addPoint(point)

            self.rubberBands.append(rubberBand)
        self.canvas.refresh()

    def clearSelection(self):
        self.pointCount = 0
        self.spectrumData.clear()
        self.spectrumDataMulti.clear()
        self.mainWindow.last_export_rows = []

        for rb in self.rubberBands:
            rb.reset(QgsWkbTypes.PolygonGeometry)
        self.rubberBands.clear()
        self.canvas.refresh()

    def processRasterValues(self, geometry, band=1):
        provider = self.rasterLayer.dataProvider()
        return QgsZonalStatistics.calculateStatistics(
            provider,
            geometry,
            self.rasterLayer.rasterUnitsPerPixelX(),
            self.rasterLayer.rasterUnitsPerPixelY(),
            band,
            QgsZonalStatistics.Median | QgsZonalStatistics.Mean | QgsZonalStatistics.StDev,
        )


class WebManager(QObject):
    spectrumDataChanged = pyqtSignal(QVariant)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._spectrumData = {}

    @pyqtProperty(QVariant, notify=spectrumDataChanged)
    def spectrumData(self):
        return self._spectrumData

    @spectrumData.setter
    def spectrumData(self, value):
        self._spectrumData = value
        self.spectrumDataChanged.emit(value)
