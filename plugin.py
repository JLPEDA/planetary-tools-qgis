from qgis.PyQt.QtWidgets import QAction, QMenu
from qgis.PyQt.QtCore import Qt

from .utils.install_dialog import InstallDialog, getIsInstallLib
from .utils.plugin_metadata import get_plugin_name


class Hayabusa2DataScopePlugin:
    """Register and launch tools for small-body data analysis in QGIS."""

    def __init__(self, iface):
        self.iface = iface
        self.menu_name = "&" + get_plugin_name().replace("&", "&&")
        self.actions = []
        self.menus = []
        self.install_dialog = None

    def initGui(self):
        self._add_action("3D Viewer", self._open_plot3d)
        self._add_action("Measurement", self._open_area_length)
        self._add_action("Map Creation", self._open_map_creation)
        self._add_submenu(
            "Format Conversion",
            [
                ("SBMT Conversion", self._open_sbmt_convert),
                ("AiGIS Conversion", self._open_format_convert),
            ],
        )
        self._add_submenu(
            "Visualization",
            [
                ("Spectrum Visualization", self._open_visualize_spectrum),
                ("2D Profile", self._open_line_profile),
                ("Scatter Plot", self._open_scatter_plot),
            ],
        )
        self._add_submenu(
            "Analysis",
            [
                ("TIR Temperature Comparison", self._open_tir_compare),
                ("Spectral Feature Analysis", self._open_spectral_characteristics),
                ("Cluster Analysis", self._open_clustering),
                ("PCA", self._open_pca_analysis),
            ],
        )
        self._add_action("Legend Export", self._open_legend_export)

    def _add_action(self, text, callback):
        action = QAction(text, self.iface.mainWindow())
        action.triggered.connect(callback)
        self.iface.addPluginToMenu(self.menu_name, action)
        self.actions.append(action)
        return action

    def _add_submenu(self, text, entries):
        menu = QMenu(text, self.iface.mainWindow())
        for action_text, callback in entries:
            action = QAction(action_text, menu)
            action.triggered.connect(callback)
            menu.addAction(action)
        self.iface.addPluginToMenu(self.menu_name, menu.menuAction())
        self.actions.append(menu.menuAction())
        self.menus.append(menu)
        return menu

    def unload(self):
        for action in self.actions:
            self.iface.removePluginMenu(self.menu_name, action)
        self.actions.clear()
        self.menus.clear()
    
    def _ensure_libs(self) -> bool:
        """
        Check for missing libraries before proceeding. If installation is needed,
        show the installation dialog and stop the current operation.
        Return True if dependencies are available, or False if the dialog is shown.
        """
        if getIsInstallLib():
            if not self.install_dialog:
                self.install_dialog = InstallDialog(self.iface)
            self.install_dialog.show()
            return False
        return True

    # --- Launchers for each function ---

    def _open_area_length(self):
        if not self._ensure_libs():
            return
        from .ui.area_length import AreaLengthDialog
        if hasattr(self, "_area_length_dialog") and self._area_length_dialog is not None:
            if not self._area_length_dialog.isVisible():
                self._area_length_dialog.show()
            self._area_length_dialog.raise_()
            self._area_length_dialog.activateWindow()
            return
        dlg = AreaLengthDialog(self.iface)
        self._area_length_dialog = dlg

        def _clear_area_length_dialog(*args):
            self._area_length_dialog = None

        dlg.destroyed.connect(_clear_area_length_dialog)
        dlg.show()

    def _open_sbmt_convert(self):
        if not self._ensure_libs():
            return
        from .ui.sbmt_convert import SbmtConvertDialog
        dlg = SbmtConvertDialog(self.iface)
        dlg.exec_()

    def _open_format_convert(self):
        if not self._ensure_libs():
            return
        from .ui.format_convert import FormatConvertDialog
        dlg = FormatConvertDialog(self.iface)
        dlg.exec_()

    def _open_visualize_spectrum(self):
        if not self._ensure_libs():
            return
        from .ui.visualizeSpectrum.visualize_spectrum import VisualizeSpectrum
        if not hasattr(self, "_visualize_spectrum") or self._visualize_spectrum is None:
            self._visualize_spectrum = VisualizeSpectrum(self.iface)
            self._visualize_spectrum.firstStart = True
            self._visualize_spectrum.pluginIsActive = False
        self._visualize_spectrum.run()

    def _open_line_profile(self):
        if not self._ensure_libs():
            return
        from .ui.line_profile import LineProfileDialog
        if hasattr(self, "_line_profile_dialog") and self._line_profile_dialog is not None:
            if not self._line_profile_dialog.isVisible():
                self._line_profile_dialog.show()
            self._line_profile_dialog.raise_()
            self._line_profile_dialog.activateWindow()
            return
        dlg = LineProfileDialog(self.iface)
        self._line_profile_dialog = dlg

        def _clear_line_profile_dialog(*args):
            self._line_profile_dialog = None

        dlg.destroyed.connect(_clear_line_profile_dialog)
        self.iface.addDockWidget(Qt.RightDockWidgetArea, dlg)
        dlg.show()

    def _open_plot3d(self):
        if not self._ensure_libs():
            return
        from .ui.plot3d import Plot3dDialog
        if hasattr(self, "_plot3d_dialog") and self._plot3d_dialog is not None:
            self._plot3d_dialog.raise_()
            self._plot3d_dialog.activateWindow()
            return
        dlg = Plot3dDialog(self.iface)
        self._plot3d_dialog = dlg

        def _clear_plot3d_dialog(*args):
            self._plot3d_dialog = None

        dlg.destroyed.connect(_clear_plot3d_dialog)
        dlg.show()

    def _open_scatter_plot(self):
        if not self._ensure_libs():
            return
        from .ui.scatter_plot import ScatterPlotDialog
        if hasattr(self, "_scatter_plot_dialog") and self._scatter_plot_dialog is not None:
            if not self._scatter_plot_dialog.isVisible():
                self._scatter_plot_dialog.show()
            self._scatter_plot_dialog.raise_()
            self._scatter_plot_dialog.activateWindow()
            return
        dlg = ScatterPlotDialog(self.iface)
        self._scatter_plot_dialog = dlg

        def _clear_scatter_plot_dialog(*args):
            self._scatter_plot_dialog = None

        dlg.destroyed.connect(_clear_scatter_plot_dialog)
        dlg.show()

    def _open_tir_compare(self):
        if not self._ensure_libs():
            return
        from .ui.tir_compare import TirCompareDialog
        dlg = TirCompareDialog(self.iface)
        dlg.exec_()

    def _open_spectral_characteristics(self):
        if not self._ensure_libs():
            return
        from .ui.spectral_characteristics import SpectralCharacteristicsDialog
        dlg = SpectralCharacteristicsDialog(self.iface)
        dlg.exec_()

    def _open_clustering(self):
        if not self._ensure_libs():
            return
        from .ui.clustering import ClusteringDialog
        dlg = ClusteringDialog(self.iface)
        dlg.exec_()

    def _open_pca_analysis(self):
        if not self._ensure_libs():
            return
        from .ui.pca_analysis import PcaAnalysisDialog
        dlg = PcaAnalysisDialog(self.iface)
        dlg.exec_()

    def _open_map_creation(self):
        if not self._ensure_libs():
            return
        from .ui.map_creation import MapCreationDialog
        if hasattr(self, "_map_creation_dialog") and self._map_creation_dialog is not None:
            if not self._map_creation_dialog.isVisible():
                self._map_creation_dialog.show()
            self._map_creation_dialog.raise_()
            self._map_creation_dialog.activateWindow()
            return
        dlg = MapCreationDialog(self.iface)
        self._map_creation_dialog = dlg

        def _clear_map_creation_dialog(*args):
            self._map_creation_dialog = None

        dlg.destroyed.connect(_clear_map_creation_dialog)
        dlg.show()

    def _open_legend_export(self):
        if not self._ensure_libs():
            return
        from .ui.legend_export import LegendExportDialog
        dlg = LegendExportDialog(self.iface)
        dlg.exec_()
