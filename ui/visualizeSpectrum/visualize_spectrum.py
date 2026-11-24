from qgis.PyQt.QtCore import Qt

from .visualize_spectrum_dialog import VisualizeSpectrumDialog
from .visualize_spectrum_dockwidget import VisualizeSpectrumDockWidget
from ...utils.install_dialog import InstallDialog, getIsInstallLib

class VisualizeSpectrum:
    def __init__(self, iface):
        self.iface = iface

        self.name = u'Spectrum Visualization'
        self.description = 'Spectrum Visualization'

        self.installLibDlg = None
        self.firstStart = None
        self.dlg = None
        self.dlgIsActive = None
        self.pluginIsActive = None
        self.dockwidget = None
    
    def onClosePlugin(self):
        """Cleanup necessary items here when plugin dockwidget is closed"""

        #print "** CLOSING PluginTest"

        # disconnects
        self.dockwidget.closingPlugin.disconnect(self.onClosePlugin)

        # remove this statement if dockwidget is to remain
        # for reuse if plugin is reopened
        # Commented next statement since it causes QGIS crashe
        # when closing the docked window:
        # self.dockwidget = None

        self.iface.removeDockWidget(self.dockwidget)
        self.dockwidget.deleteLater()
        self.dockwidget = None

        self.pluginIsActive = False

    def run(self):
        # Close the graph view if it is open.
        if self.pluginIsActive:
            self.dockwidget.close()
        
        isInstallLib = getIsInstallLib()

        if isInstallLib:
            if not self.installLibDlg:
                self.installLibDlg = InstallDialog(self.iface)
            self.installLibDlg.show()
        else:
            # Create the dialog with elements (after translation) and keep reference
            # Only create GUI ONCE in callback, so that it will only load when the plugin is started
            if self.firstStart == True:
                self.firstStart = False
                self.dlg = VisualizeSpectrumDialog()
                self.dlg.accepted.connect(lambda: self.onDialogAccepted())
                self.dlg.rejected.connect(lambda: self.onDialogRejected())
            self.dlg.setup()
            self.dlgIsActive = True

            # show the dialog
            self.dlg.show()
    
    def onDialogAccepted(self):
        self.runDockwidget()
        self.dlgIsActive = False
    
    def onDialogRejected(self):
        self.dlgIsActive = False
    
    def runDockwidget(self):
        if not self.pluginIsActive:
            self.pluginIsActive = True

            # dockwidget may not exist if:
            #    first run of plugin
            #    removed on close (see self.onClosePlugin method)
            if self.dockwidget == None:
                # Create the dockwidget (after translation) and keep reference
                self.dockwidget = VisualizeSpectrumDockWidget()

            inputLayer = self.dlg.inputLayer
            inputLayers = self.dlg.inputLayers if hasattr(self.dlg, "inputLayers") else [inputLayer]
            wlFieldMap = self.dlg.wlFieldMap
            inputOncLayer = self.dlg.inputOncLayer
            l2drcWlFieldMap = self.dlg.l2drcWlFieldMap
            
            # connect to provide cleanup on closing of dockwidget
            self.dockwidget.closingPlugin.connect(self.onClosePlugin)

            self.dockwidget.setup(self.iface.mapCanvas(), inputLayer, wlFieldMap, inputOncLayer, l2drcWlFieldMap, inputLayers)

            # show the dockwidget
            self.iface.addDockWidget(Qt.RightDockWidgetArea, self.dockwidget)
            isSuccessSetMapTool = self.dockwidget.setMapTool()
            if isSuccessSetMapTool: self.dockwidget.show()
