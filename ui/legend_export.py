"""
Legend Export Module - Feature 14
Export map view with legend as image (eps, png, jpeg, tiff).
Uses QgsLayout API.
"""

import os
import shutil
import subprocess  # nosec B404
import tempfile
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QPushButton, QGroupBox, QMessageBox,
    QDoubleSpinBox, QSpinBox, QRadioButton, QButtonGroup, QListWidget,
    QListWidgetItem, QAbstractItemView
)
from PyQt5.QtCore import Qt, QSize, QRect, QRectF, QModelIndex
from PyQt5.QtGui import QFontMetricsF, QImage, QPainter
from PyQt5.QtSvg import QSvgGenerator
from qgis.core import (
    QgsProject, QgsRectangle,
    QgsLayoutItemLegend, QgsLayoutItemMap, QgsLayoutItemPicture,
    QgsLayoutExporter, QgsLayoutSize, QgsLayoutPoint,
    QgsUnitTypes, QgsLayerTree, QgsLegendStyle,
    QgsMapSettings, QgsPrintLayout,
    QgsRenderContext, QgsCoordinateTransform, QgsFeatureRequest,
    QgsMapLayer, QgsMessageLog, Qgis
)
from qgis.gui import QgsFileWidget


OUTPUT_FORMAT_EXTENSIONS = {
    "PNG": (".png",),
    "JPEG": (".jpeg", ".jpg"),
    "TIFF": (".tiff", ".tif"),
    "EPS": (".eps",),
}


class LegendExportDialog(QDialog):
    """Dialog for exporting map with legend as image."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("Legend Export")
        self.setMinimumWidth(520)
        self.setMinimumHeight(620)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # --- Layer Selection ---
        layer_group = QGroupBox("Target Layers")
        layer_layout = QVBoxLayout()
        layer_layout.addWidget(QLabel("Select Layers to Include in Legend"))

        self.layer_list = QListWidget()
        self.layer_list.setSelectionMode(QAbstractItemView.NoSelection)
        layer_layout.addWidget(self.layer_list)

        layer_group.setLayout(layer_layout)
        layout.addWidget(layer_group)

        # --- Output Extent ---
        extent_group = QGroupBox("Output Extent")
        extent_layout = QVBoxLayout()

        self.extent_btn_group = QButtonGroup(self)
        self.rb_current_view = QRadioButton("Current View Extent")
        self.rb_manual_extent = QRadioButton("Specify Extent (Lon/Lat)")
        self.rb_current_view.setChecked(True)

        self.extent_btn_group.addButton(self.rb_current_view, 0)
        self.extent_btn_group.addButton(self.rb_manual_extent, 1)
        self.extent_btn_group.buttonClicked.connect(self._on_extent_mode_changed)

        extent_layout.addWidget(self.rb_current_view)
        extent_layout.addWidget(self.rb_manual_extent)

        # Manual extent inputs
        self.manual_extent_group = QGroupBox()
        manual_layout = QVBoxLayout()

        lon_layout = QHBoxLayout()
        lon_layout.addWidget(QLabel("Lon Min"))
        self.lon_min_spin = QDoubleSpinBox()
        self.lon_min_spin.setRange(-360, 360)
        self.lon_min_spin.setDecimals(6)
        lon_layout.addWidget(self.lon_min_spin)
        lon_layout.addWidget(QLabel("Lon Max"))
        self.lon_max_spin = QDoubleSpinBox()
        self.lon_max_spin.setRange(-360, 360)
        self.lon_max_spin.setDecimals(6)
        lon_layout.addWidget(self.lon_max_spin)
        manual_layout.addLayout(lon_layout)

        lat_layout = QHBoxLayout()
        lat_layout.addWidget(QLabel("Lat Min"))
        self.lat_min_spin = QDoubleSpinBox()
        self.lat_min_spin.setRange(-90, 90)
        self.lat_min_spin.setDecimals(6)
        lat_layout.addWidget(self.lat_min_spin)
        lat_layout.addWidget(QLabel("Lat Max"))
        self.lat_max_spin = QDoubleSpinBox()
        self.lat_max_spin.setRange(-90, 90)
        self.lat_max_spin.setDecimals(6)
        lat_layout.addWidget(self.lat_max_spin)
        manual_layout.addLayout(lat_layout)

        self.manual_extent_group.setLayout(manual_layout)
        self.manual_extent_group.setVisible(False)
        extent_layout.addWidget(self.manual_extent_group)

        extent_group.setLayout(extent_layout)
        layout.addWidget(extent_group)

        # --- Legend Orientation ---
        orient_group = QGroupBox("Legend Orientation")
        orient_layout = QHBoxLayout()

        self.orient_btn_group = QButtonGroup(self)
        self.rb_vertical = QRadioButton("Vertical")
        self.rb_horizontal = QRadioButton("Horizontal")
        self.rb_vertical.setChecked(True)

        self.orient_btn_group.addButton(self.rb_vertical, 0)
        self.orient_btn_group.addButton(self.rb_horizontal, 1)

        orient_layout.addWidget(self.rb_vertical)
        orient_layout.addWidget(self.rb_horizontal)

        orient_group.setLayout(orient_layout)
        layout.addWidget(orient_group)

        # --- Output Format ---
        format_group = QGroupBox("Output")
        format_layout = QVBoxLayout()

        fmt_layout = QHBoxLayout()
        fmt_layout.addWidget(QLabel("Format"))
        self.format_combo = QComboBox()
        self.format_combo.addItems(["PNG", "JPEG", "TIFF", "EPS"])
        fmt_layout.addWidget(self.format_combo)
        format_layout.addLayout(fmt_layout)

        dpi_layout = QHBoxLayout()
        dpi_layout.addWidget(QLabel("DPI"))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(1, 2400)
        self.dpi_spin.setValue(300)
        dpi_layout.addWidget(self.dpi_spin)
        format_layout.addLayout(dpi_layout)

        out_file_layout = QHBoxLayout()
        out_file_layout.addWidget(QLabel("Output File"))
        self.output_file = QgsFileWidget()
        self.output_file.setStorageMode(QgsFileWidget.SaveFile)
        self.format_combo.currentTextChanged.connect(self._update_output_filter)
        self._update_output_filter(self.format_combo.currentText())
        out_file_layout.addWidget(self.output_file)
        format_layout.addLayout(out_file_layout)

        format_group.setLayout(format_layout)
        layout.addWidget(format_group)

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

        # Initialize
        self._refresh_layers()

    def _update_output_filter(self, fmt):
        patterns = " ".join(f"*{ext}" for ext in OUTPUT_FORMAT_EXTENSIONS[fmt])
        self.output_file.setFilter(f"{fmt} ({patterns})")
        output_path = self.output_file.filePath()
        if output_path:
            self.output_file.setFilePath(self._output_path_for_format(output_path, fmt))

    @staticmethod
    def _output_path_for_format(output_path, fmt):
        extensions = OUTPUT_FORMAT_EXTENSIONS[fmt]
        base_path, current_ext = os.path.splitext(output_path)
        if current_ext.lower() not in extensions:
            known_extensions = {ext for values in OUTPUT_FORMAT_EXTENSIONS.values() for ext in values}
            if current_ext.lower() in known_extensions:
                output_path = base_path
            output_path += extensions[0]
        return output_path

    def _refresh_layers(self):
        """Populate layer list with checkboxes, in the QGIS Layers panel order."""
        self.layer_list.clear()
        project = QgsProject.instance()
        # Iterate the layer tree (Layers panel) top-to-bottom so the legend and
        # map honour the same order as QGIS, instead of the unordered
        # project.mapLayers() hash.
        for tree_layer in project.layerTreeRoot().findLayers():
            layer = tree_layer.layer()
            if layer is None:
                continue
            item = QListWidgetItem(layer.name())
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, layer.id())
            self.layer_list.addItem(item)

    def _on_extent_mode_changed(self, button):
        self.manual_extent_group.setVisible(self.rb_manual_extent.isChecked())

    def _get_selected_layer_ids(self):
        """Get IDs of checked layers."""
        layer_ids = []
        for i in range(self.layer_list.count()):
            item = self.layer_list.item(i)
            if item.checkState() == Qt.Checked:
                layer_ids.append(item.data(Qt.UserRole))
        return layer_ids

    def _get_extent(self):
        """Get the output extent."""
        if self.rb_current_view.isChecked():
            return self.iface.mapCanvas().mapSettings().visibleExtent()
        else:
            return QgsRectangle(
                self.lon_min_spin.value(), self.lat_min_spin.value(),
                self.lon_max_spin.value(), self.lat_max_spin.value()
            )

    def _map_layers_in_canvas_order(self, layer_ids):
        project = QgsProject.instance()
        selected_id_set = set(layer_ids)
        selected_layers = [project.mapLayer(lid) for lid in layer_ids if project.mapLayer(lid)]
        ordered_layers = [
            layer for layer in self.iface.mapCanvas().mapSettings().layers()
            if layer and layer.id() in selected_id_set
        ]
        ordered_id_set = {layer.id() for layer in ordered_layers}
        ordered_layers.extend(
            layer for layer in selected_layers if layer.id() not in ordered_id_set
        )
        return ordered_layers

    def _extent_in_layer_crs(self, extent, layer):
        source_crs = self.iface.mapCanvas().mapSettings().destinationCrs()
        layer_crs = layer.crs()
        if (
            source_crs and layer_crs
            and source_crs.isValid() and layer_crs.isValid()
            and source_crs != layer_crs
        ):
            transform = QgsCoordinateTransform(
                source_crs,
                layer_crs,
                QgsProject.instance().transformContext()
            )
            return transform.transformBoundingBox(extent)
        return QgsRectangle(extent)

    def _layer_has_content_in_extent(self, layer, extent):
        if layer is None or not layer.isValid():
            return False

        scale = self.iface.mapCanvas().mapSettings().scale()
        if layer.hasScaleBasedVisibility() and not layer.isInScaleRange(scale):
            return False

        layer_extent = self._extent_in_layer_crs(extent, layer)
        if not layer.extent().intersects(layer_extent):
            return False

        if layer.type() != QgsMapLayer.VectorLayer:
            return True

        request = QgsFeatureRequest()
        request.setFilterRect(layer_extent)
        request.setNoAttributes()
        for _feature in layer.getFeatures(request):
            return True
        return False

    def _visible_layers_in_extent(self, layers, extent):
        visible_layers = []
        for layer in layers:
            try:
                if self._layer_has_content_in_extent(layer, extent):
                    visible_layers.append(layer)
            except Exception as e:
                layer_name = layer.name() if layer else "Unknown"
                QgsMessageLog.logMessage(
                    f"Failed to check legend visibility for layer '{layer_name}': {e}",
                    "JAXA QGIS Plugin",
                    Qgis.Warning
                )
                continue
        return visible_layers

    def _run(self):
        selected_ids = self._get_selected_layer_ids()
        if not selected_ids:
            QMessageBox.warning(self, "Warning", "Please select at least one layer.")
            return

        output_path = self.output_file.filePath()
        if not output_path:
            QMessageBox.warning(self, "Warning", "Please specify an output file.")
            return

        fmt = self.format_combo.currentText()

        output_path = self._output_path_for_format(output_path, fmt)
        self.output_file.setFilePath(output_path)

        try:
            self._export_layout(selected_ids, output_path, fmt)
            QMessageBox.information(self, "Success",
                                    f"Legend export complete.\nOutput: {output_path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed:\n{e}")

    def _export_layout(self, layer_ids, output_path, fmt):
        """Create a QgsLayout with map + legend and export to image."""
        project = QgsProject.instance()

        layout = QgsPrintLayout(project)
        layout.initializeDefaults()  # A4 page

        page = layout.pageCollection().pages()[0]
        page_width = page.pageSize().width()
        page_height = page.pageSize().height()

        # Determine legend orientation
        is_horizontal = self.rb_horizontal.isChecked()

        if is_horizontal:
            max_map_width = page_width - 20
            max_map_height = page_height - 60
        else:
            max_map_width = page_width - 70
            max_map_height = page_height - 20

        extent = self._get_extent()
        map_width, map_height = self._fit_map_size_to_extent(
            max_map_width, max_map_height, extent
        )

        layers = [project.mapLayer(lid) for lid in layer_ids if project.mapLayer(lid)]
        map_layers = self._map_layers_in_canvas_order(layer_ids)
        dpi = self.dpi_spin.value()
        visible_legend_layers = self._visible_layers_in_extent(layers, extent)
        if not visible_legend_layers:
            raise ValueError("No selected target layers are visible within the output extent.")

        map_item = QgsLayoutItemMap(layout)
        layout.addLayoutItem(map_item)
        map_item.attemptSetSceneRect(QRectF(10, 10, map_width, map_height))
        set_follow_visibility_preset = getattr(map_item, "setFollowVisibilityPreset", None)
        if set_follow_visibility_preset:
            set_follow_visibility_preset(False)
        map_item.setKeepLayerSet(True)
        map_item.setLayers(map_layers)
        set_crs = getattr(map_item, "setCrs", None)
        if set_crs:
            set_crs(self.iface.mapCanvas().mapSettings().destinationCrs())
        map_item.setExtent(extent)
        map_item.refresh()

        decoration_svg_path = self._render_decoration_svg(map_layers, extent, map_width, map_height, dpi)
        try:
            if decoration_svg_path:
                decoration_item = QgsLayoutItemPicture(layout)
                decoration_item.setPicturePath(decoration_svg_path)
                set_background_enabled = getattr(decoration_item, "setBackgroundEnabled", None)
                if set_background_enabled:
                    set_background_enabled(False)
                set_frame_enabled = getattr(decoration_item, "setFrameEnabled", None)
                if set_frame_enabled:
                    set_frame_enabled(False)
                decoration_item.attemptResize(
                    QgsLayoutSize(map_width, map_height, QgsUnitTypes.LayoutMillimeters)
                )
                decoration_item.attemptMove(
                    QgsLayoutPoint(10, 10, QgsUnitTypes.LayoutMillimeters)
                )
                layout.addLayoutItem(decoration_item)

            legend_item = QgsLayoutItemLegend(layout)
            legend_item.setAutoUpdateModel(False)
            # Size the legend to its contents and keep symbols compact. Long
            # labels are handled by shrinking the fonts (see _fit_legend_fonts
            # below) instead of wrapping, which previously made the legend tall.
            legend_item.setResizeToContents(True)
            legend_item.setSymbolWidth(4.0)
            legend_item.setSymbolHeight(2.5)

            legend_root = QgsLayerTree()
            for layer in visible_legend_layers:
                legend_root.addLayer(layer)
            legend_model = legend_item.model()
            legend_model.setRootGroup(legend_root)

            # QGIS legends have no dedicated "horizontal" mode. To flow the
            # legend left-to-right we give it one column per layer; with
            # splitLayer disabled each layer keeps its own entries (e.g. band
            # 1/2/3) stacked vertically within its column instead of spreading
            # across separate columns.
            legend_item.setSplitLayer(False)
            legend_item.setEqualColumnWidth(False)
            if is_horizontal:
                legend_item.setColumnCount(max(1, len(visible_legend_layers)))
            else:
                legend_item.setColumnCount(1)
            # Anchor the legend's top-left next to the map (vertical) or below
            # it (horizontal), then shrink the fonts so the content fits the
            # remaining space. Anchoring the top-left -- instead of deriving the
            # position from the measured size -- guarantees the legend never
            # slides off the right or bottom edge of the page.
            if is_horizontal:
                legend_x = 10
                legend_y = 10 + map_height + 2
                avail_w = page_width - 20
                avail_h = page_height - legend_y - 5
            else:
                legend_x = 10 + map_width + 2
                legend_y = 10
                avail_w = page_width - legend_x - 5
                avail_h = map_height

            # The legend must belong to the layout before its content size can
            # be measured reliably by _fit_legend_fonts().
            layout.addLayoutItem(legend_item)
            _fit_legend_fonts(legend_item, avail_w, avail_h)
            legend_item.attemptMove(
                QgsLayoutPoint(legend_x, legend_y, QgsUnitTypes.LayoutMillimeters)
            )

            exporter = QgsLayoutExporter(layout)

            if fmt in ("PNG", "JPEG", "TIFF"):
                settings = QgsLayoutExporter.ImageExportSettings()
                settings.dpi = dpi
                result = exporter.exportToImage(output_path, settings)
            elif fmt == "EPS":
                result = self._export_eps(exporter, output_path, dpi)
            else:
                raise ValueError(f"Unsupported output format: {fmt}")
        finally:
            if decoration_svg_path and os.path.exists(decoration_svg_path):
                os.remove(decoration_svg_path)

        if result != QgsLayoutExporter.Success:
            raise RuntimeError(f"Export failed with error code: {result}")
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError(f"Export produced no valid output file: {output_path}")

    def _render_decoration_svg(self, layers, extent, width_mm, height_mm, dpi):
        decorations = list(self.iface.activeDecorations())
        if not decorations:
            return None

        px_per_mm = dpi / 25.4
        image_size = QSize(
            max(1, int(round(width_mm * px_per_mm))),
            max(1, int(round(height_mm * px_per_mm))),
        )

        fd, svg_path = tempfile.mkstemp(suffix=".svg")
        os.close(fd)

        try:
            canvas_settings = self.iface.mapCanvas().mapSettings()
            map_settings = QgsMapSettings()
            map_settings.setLayers(layers)
            map_settings.setExtent(extent)
            map_settings.setOutputSize(image_size)
            map_settings.setOutputDpi(dpi)
            map_settings.setDestinationCrs(canvas_settings.destinationCrs())
            map_settings.setTransformContext(QgsProject.instance().transformContext())
            map_settings.setBackgroundColor(canvas_settings.backgroundColor())
            map_settings.setFlags(canvas_settings.flags())
            map_settings.setExpressionContext(canvas_settings.expressionContext())

            generator = QSvgGenerator()
            generator.setFileName(svg_path)
            generator.setSize(image_size)
            generator.setViewBox(QRect(0, 0, image_size.width(), image_size.height()))
            generator.setResolution(dpi)

            painter = QPainter(generator)
            try:
                painter.setRenderHint(QPainter.Antialiasing, True)
                context = QgsRenderContext.fromMapSettings(map_settings)
                context.setPainter(painter)
                for decoration in decorations:
                    decoration.render(map_settings, context)
            finally:
                painter.end()

            if not os.path.exists(svg_path) or os.path.getsize(svg_path) == 0:
                raise RuntimeError("Decoration rendering did not create an SVG.")
            return svg_path
        except Exception:
            if os.path.exists(svg_path):
                os.remove(svg_path)
            raise

    def _fit_map_size_to_extent(self, max_width_mm, max_height_mm, extent):
        extent_width = abs(extent.width())
        extent_height = abs(extent.height())
        if extent_width <= 0 or extent_height <= 0:
            return max_width_mm, max_height_mm

        extent_ratio = extent_width / extent_height
        box_ratio = max_width_mm / max_height_mm
        if extent_ratio >= box_ratio:
            return max_width_mm, max_width_mm / extent_ratio
        return max_height_mm * extent_ratio, max_height_mm

    def _export_eps(self, exporter, output_path, dpi):
        """Export the layout to EPS.

        QGIS has no native EPS writer, so the layout is first exported to SVG
        (or PDF) and converted with Inkscape or Ghostscript. When no converter
        is available a clear error is raised instead of renaming the
        intermediate SVG to ``.eps`` (which produced an invalid file and hid
        the failure from the success check).
        """
        def _non_empty(path):
            return os.path.exists(path) and os.path.getsize(path) > 0

        def _stderr(err):
            data = err.stderr or b""
            if isinstance(data, bytes):
                data = data.decode("utf-8", "replace")
            return data.strip()

        svg_fd, svg_path = tempfile.mkstemp(suffix=".svg")
        os.close(svg_fd)
        out_dir = os.path.dirname(os.path.abspath(output_path))
        eps_fd, tmp_eps = tempfile.mkstemp(suffix=".eps", dir=out_dir)
        os.close(eps_fd)
        os.remove(tmp_eps)
        pdf_path = None
        errors = []

        try:
            svg_settings = QgsLayoutExporter.SvgExportSettings()
            svg_settings.dpi = dpi
            svg_result = exporter.exportToSvg(svg_path, svg_settings)
            if svg_result != QgsLayoutExporter.Success or not _non_empty(svg_path):
                raise RuntimeError(f"SVG export failed with error code: {svg_result}")

            inkscape = shutil.which("inkscape")
            if inkscape:
                commands = [
                    # Inkscape >= 1.0
                    [inkscape, svg_path, "--export-type=eps",
                     f"--export-filename={tmp_eps}"],
                    # Inkscape 0.92
                    [inkscape, f"--export-eps={tmp_eps}", svg_path],
                ]
                for cmd in commands:
                    if os.path.exists(tmp_eps):
                        os.remove(tmp_eps)
                    try:
                        subprocess.run(cmd, check=True,  # nosec B603
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    except subprocess.CalledProcessError as e:
                        errors.append(_stderr(e))
                        continue
                    if _non_empty(tmp_eps):
                        os.replace(tmp_eps, output_path)
                        return QgsLayoutExporter.Success
                    errors.append("Inkscape did not produce an EPS file.")
            else:
                errors.append("Inkscape not found on PATH.")

            # Fall back to Ghostscript via a PDF intermediate.
            ghostscript = (shutil.which("gswin64c") or shutil.which("gswin32c")
                           or shutil.which("gs"))
            if ghostscript:
                pdf_fd, pdf_path = tempfile.mkstemp(suffix=".pdf")
                os.close(pdf_fd)
                pdf_settings = QgsLayoutExporter.PdfExportSettings()
                pdf_settings.dpi = dpi
                pdf_result = exporter.exportToPdf(pdf_path, pdf_settings)
                if pdf_result == QgsLayoutExporter.Success and _non_empty(pdf_path):
                    if os.path.exists(tmp_eps):
                        os.remove(tmp_eps)
                    try:
                        subprocess.run(  # nosec B603
                            [ghostscript, "-dNOPAUSE", "-dBATCH", "-dSAFER",
                             "-sDEVICE=eps2write", f"-sOutputFile={tmp_eps}", pdf_path],
                            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    except subprocess.CalledProcessError as e:
                        errors.append(_stderr(e))
                    else:
                        if _non_empty(tmp_eps):
                            os.replace(tmp_eps, output_path)
                            return QgsLayoutExporter.Success
                        errors.append("Ghostscript did not produce an EPS file.")
                else:
                    errors.append(f"PDF export for Ghostscript failed: {pdf_result}")
            else:
                errors.append("Ghostscript not found on PATH.")

            raise RuntimeError(
                "EPS export requires Inkscape or Ghostscript. " + " | ".join(errors))
        finally:
            for path in (svg_path, pdf_path, tmp_eps):
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass


def _fit_legend_fonts(legend_item, max_width_mm, max_height_mm,
                      start_pt=9.0, min_pt=4.0, step=0.5):
    """Shrink the legend fonts until the legend fits within the given box.

    updateLegend() refreshes the model, and adjustBoxSize() asks QGIS to
    recalculate the natural legend bounds. Before the first paint pass QGIS can
    still report stale bounds, so the widest label is also measured directly.
    Returns the chosen point size.
    """
    point_size = start_pt
    while True:
        _set_legend_font_size(legend_item, point_size)
        size = _refresh_legend_size(legend_item)
        measured_width = _measure_legend_required_width_mm(legend_item)
        required_width = max(size.width(), measured_width)
        required_height = size.height()
        fits = required_width <= max_width_mm and required_height <= max_height_mm
        if fits or point_size <= min_pt:
            if not fits:
                legend_item.setResizeToContents(False)
                legend_item.attemptResize(
                    QgsLayoutSize(
                        max_width_mm,
                        max_height_mm,
                        QgsUnitTypes.LayoutMillimeters,
                    )
                )
            return point_size
        point_size = max(min_pt, point_size - step)


def _refresh_legend_size(legend_item):
    """Refresh legend contents and return the latest QGIS item size."""
    legend_item.updateLegend()
    legend_item.adjustBoxSize()
    return legend_item.sizeWithUnits()


def _measure_legend_required_width_mm(legend_item, dpi=300):
    """Estimate required legend width by measuring rendered label text."""
    entries = _legend_label_entries(legend_item)
    if not entries:
        return 0.0

    image = QImage(1, 1, QImage.Format_ARGB32)
    dots_per_meter = int(round(dpi / 25.4 * 1000))
    image.setDotsPerMeterX(dots_per_meter)
    image.setDotsPerMeterY(dots_per_meter)

    box_space = _legend_float_value(legend_item, "boxSpace", 0.0)
    column_space = _legend_float_value(legend_item, "columnSpace", 0.0)
    column_count = max(1, int(_legend_float_value(legend_item, "columnCount", 1)))

    max_entry_width = 0.0
    for text, component, has_symbol, depth in entries:
        style = legend_item.style(component)
        width = _legend_text_width_mm(_legend_style_font(style), text, image, dpi)
        if has_symbol:
            symbol_component = getattr(QgsLegendStyle, "Symbol", component)
            width += _legend_float_value(legend_item, "symbolWidth", 4.0)
            width += _legend_margin(style, QgsLegendStyle.Left)
            width += _legend_margin(legend_item.style(symbol_component), QgsLegendStyle.Left)
            width += _legend_margin(legend_item.style(symbol_component), QgsLegendStyle.Right)
        else:
            width += _legend_margin(style, QgsLegendStyle.Left)
            if style.alignment() == Qt.AlignHCenter:
                width += _legend_margin(style, QgsLegendStyle.Left)

        width += _legend_indent_mm(legend_item, component, depth)
        max_entry_width = max(max_entry_width, width)

    return 2.0 * box_space + max_entry_width * column_count + column_space * (column_count - 1)


def _legend_label_entries(legend_item):
    """Return visible legend label text with component type and tree depth."""
    entries = []
    title = legend_item.title()
    if title:
        entries.append((str(title), QgsLegendStyle.Title, False, 0))

    model = legend_item.model()

    def collect(parent, depth):
        for row in range(model.rowCount(parent)):
            index = model.index(row, 0, parent)
            if not index.isValid():
                continue
            text = index.data(Qt.DisplayRole)
            child_count = model.rowCount(index)
            if text:
                component = QgsLegendStyle.SymbolLabel if child_count == 0 else QgsLegendStyle.Subgroup
                entries.append((str(text), component, child_count == 0, depth))
            collect(index, depth + 1)

    collect(QModelIndex(), 0)

    if len(entries) == (1 if title else 0):
        root_group = model.rootGroup()
        if root_group:
            for layer_node in root_group.findLayers():
                layer = layer_node.layer()
                if layer:
                    entries.append((layer.name(), QgsLegendStyle.SymbolLabel, True, 0))

    return entries


def _legend_text_width_mm(font, text, image, dpi):
    """Measure text width in millimeters using the export DPI."""
    metrics = QFontMetricsF(font, image)
    if hasattr(metrics, "horizontalAdvance"):
        width_px = metrics.horizontalAdvance(text)
    else:
        width_px = metrics.width(text)
    return width_px * 25.4 / dpi


def _legend_style_font(style):
    """Return the font currently used by a legend style."""
    if hasattr(style, "textFormat"):
        return style.textFormat().font()
    return style.font()


def _legend_float_value(obj, getter_name, default):
    getter = getattr(obj, getter_name, None)
    if not getter:
        return default
    try:
        return float(getter())
    except (TypeError, ValueError):
        return default


def _legend_margin(style, side):
    try:
        return float(style.margin(side))
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _legend_indent_mm(legend_item, component, depth):
    if depth <= 0:
        return 0.0

    try:
        component_indent = float(legend_item.style(component).indent())
    except (AttributeError, TypeError, ValueError):
        component_indent = 0.0

    if component_indent > 0.0:
        return component_indent * depth

    group_indent = 0.0
    for style_component in (QgsLegendStyle.Group, QgsLegendStyle.Subgroup):
        try:
            group_indent = max(group_indent, float(legend_item.style(style_component).indent()))
        except (AttributeError, TypeError, ValueError):
            pass
    return group_indent * depth


def _set_legend_font_size(legend_item, point_size):
    """Set every legend component font to the given point size."""
    for component in (
        QgsLegendStyle.Title,
        QgsLegendStyle.Group,
        QgsLegendStyle.Subgroup,
        QgsLegendStyle.SymbolLabel,
    ):
        style = legend_item.style(component)
        font = style.font()
        font.setPointSizeF(point_size)
        style.setFont(font)
        if hasattr(style, "textFormat"):
            text_format = style.textFormat()
            text_font = text_format.font()
            text_font.setPointSizeF(point_size)
            text_format.setFont(text_font)
            text_format.setSize(point_size)
            style.setTextFormat(text_format)
        legend_item.setStyle(component, style)
