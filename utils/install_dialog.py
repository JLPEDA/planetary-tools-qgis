# -*- coding: utf-8 -*-
import os
import platform
import subprocess  # nosec B404
import sysconfig

from qgis.PyQt import QtWidgets, QtCore
from qgis.core import QgsApplication, QgsSettings, Qgis
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QMessageBox, QLabel, QLineEdit, QDialogButtonBox, QApplication
)
from PyQt5.QtCore import Qt
from .webengine_macos import ensure_webengine_frameworks
from .plugin_metadata import get_plugin_name

def checkLibInstall():
    libraryInstallRequired = {}

    try:
        import pyvista 
        libraryInstallRequired["pyvista"] = False
    except ImportError:
        libraryInstallRequired["pyvista"] = True
    
    try:
        import  fiona
        libraryInstallRequired["fiona"] = False
    except ImportError:
        libraryInstallRequired["fiona"] = True

    try:
        from PyQt5.QtWebEngineWidgets import QWebEngineView
        libraryInstallRequired["QWebEngine"] = False
    except ImportError:
        libraryInstallRequired["QWebEngine"] = True

    try:
        import rasterio
        libraryInstallRequired["rasterio"] = False
    except ImportError:
        libraryInstallRequired["rasterio"] = True

    try:
        import pyvistaqt
        libraryInstallRequired["pyvistaqt"] = False
    except ImportError:
        libraryInstallRequired["pyvistaqt"] = True

    try:
        import astropy
        libraryInstallRequired["astropy"] = False
    except ImportError:
        libraryInstallRequired["astropy"] = True

    try:
        import trimesh
        libraryInstallRequired["trimesh"] = False
    except ImportError:
        libraryInstallRequired["trimesh"] = True

    try:
        import embreex
        libraryInstallRequired["embreex"] = False
    except ImportError:
        libraryInstallRequired["embreex"] = True

    try:
        import rtree
        libraryInstallRequired["rtree"] = False
    except ImportError:
        libraryInstallRequired["rtree"] = True

    try:
        import spiceypy
        libraryInstallRequired["spiceypy"] = False
    except ImportError:
        libraryInstallRequired["spiceypy"] = True

    try:
        import geopandas
        libraryInstallRequired["geopandas"] = False
    except ImportError:
        libraryInstallRequired["geopandas"] = True

    try:
        import pandas
        libraryInstallRequired["pandas"] = False
    except ImportError:
        libraryInstallRequired["pandas"] = True

    try:
        import shapely
        libraryInstallRequired["shapely"] = False
    except ImportError:
        libraryInstallRequired["shapely"] = True

    try:
        import scipy
        libraryInstallRequired["scipy"] = False
    except ImportError:
        libraryInstallRequired["scipy"] = True

    try:
        import pyproj
        libraryInstallRequired["pyproj"] = False
    except ImportError:
        libraryInstallRequired["pyproj"] = True

    try:
        import matplotlib
        libraryInstallRequired["matplotlib"] = False
    except ImportError:
        libraryInstallRequired["matplotlib"] = True

    try:
        import pyclustering
        libraryInstallRequired["pyclustering"] = False
    except ImportError:
        libraryInstallRequired["pyclustering"] = True
    
    return libraryInstallRequired

def getIsInstallLib():
    checkResult = checkLibInstall()
    return True in checkResult.values()

class InstallDialog(QtWidgets.QDialog):
    def __init__(self, iface, parent=None):
        # Dependency installation dialog.
        super(InstallDialog, self).__init__(parent)
        self.setWindowTitle(get_plugin_name())
        self._init_ui()
        self.iface = iface

        checkResult = checkLibInstall()

        self.missingLibraries = [
            lib for lib, should_install in checkResult.items()
            if should_install
        ]

    def _init_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        self.label = QtWidgets.QLabel(self)
        self.label.setText(
            "## Installing additional libraries...\n\n"
            "This plugin needs to install additional Python libraries.\n\n"
            "1. Ensure you have:\n"
            "    - QGIS = 3.40LTR\n"
            "    - An active internet connection\n\n"
            "2. Save your project. QGIS will close during installation.\n\n"
            "3. Click the \"**Restart QGIS and Install**\" button below to install.\n\n"
        )
        self.label.setTextFormat(QtCore.Qt.MarkdownText)
        self.label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        layout.addWidget(self.label)

        self.buttonBox = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=self
        )
        okButton = self.buttonBox.button(QtWidgets.QDialogButtonBox.Ok)
        okButton.setText("Restart QGIS and install")
        cancelButton = self.buttonBox.button(QtWidgets.QDialogButtonBox.Cancel)
        cancelButton.setText("Cancel")
        layout.addWidget(self.buttonBox)

        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

    def accept(self):
        qgisVersion = Qgis.QGIS_VERSION.split('-')[0]
        qgisVersionTuple = tuple(map(int, qgisVersion.split('.')))
        requiredVersion = (3, 40, 0)
        if qgisVersionTuple < requiredVersion:
            QMessageBox.critical(
                None,
                "Version Error",
                "Requires QGIS version 3.40LTR.")
            QgsApplication.exitQgis()
            os._exit(0)
            return

        proxyUrl, proxyUser, proxyPassword, proxyEnabled = getProxySettings()
        fullProxyUrl = ""

        if proxyEnabled:
            dialog = ProxyDialog(proxyUrl, proxyUser, proxyPassword)
            if dialog.exec() == QDialog.Accepted:
                proxyUrl, proxyUser, proxyPassword = dialog.getData()
                if proxyUser and proxyPassword:
                    authPart = f"{proxyUser}:{proxyPassword}@"
                else:
                    authPart = ""
                fullProxyUrl = f"http://{authPart}{proxyUrl}"
            else:
                QMessageBox.information(None, "Cancelled", "Installation cancelled by user.")
                QgsApplication.exitQgis()
                os._exit(0)
                return

        system = platform.system()

        QApplication.setOverrideCursor(Qt.WaitCursor)
        installation_succeeded = False
        try:
            if system == 'Windows':
                pipExec = os.path.join(sysconfig.get_path("scripts"), "pip3")
                requirements_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")
                env = os.environ.copy()

                if fullProxyUrl:
                    env['http_proxy'] = fullProxyUrl
                    env['https_proxy'] = fullProxyUrl


                if self.missingLibraries:
                    subprocess.check_call([pipExec, "install", "-r", requirements_path], env=env)  # nosec B603

            elif system == 'Darwin':
                pipExec = os.path.join(sysconfig.get_path("scripts"), "pip3")
                requirements_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")
                env = os.environ.copy()
                if self.missingLibraries:
                    subprocess.check_call([pipExec, "install", "-r", requirements_path], env=env)  # nosec B603
                ensure_webengine_frameworks()
            else:
                raise OSError("Unsupported operating system")

            installLibNames = list(self.missingLibraries)

            QMessageBox.information(None, "Installation Complete", f"Additional libraries ({', '.join(installLibNames)}) have been installed successfully. Restarting QGIS...")
            installation_succeeded = True

        except subprocess.CalledProcessError as e:
            QMessageBox.critical(None, "Installation Failed", f"An error occurred during installation: {e}")
        except Exception as e:
            QMessageBox.critical(None, "Installation Failed", f"An unexpected error occurred: {e}")
        finally:
            QApplication.restoreOverrideCursor()

        if installation_succeeded:
            self.iface.actionExit().trigger()
            subprocess.Popen(QgsApplication.applicationFilePath())  # nosec B603


class ProxyDialog(QtWidgets.QDialog):
    def __init__(self, proxyUrl, proxyUser, proxyPassword, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Proxy Settings")
        layout = QVBoxLayout(self)

        self.proxyUrlInput = QLineEdit(proxyUrl, self)
        self.proxyUserInput = QLineEdit(proxyUser, self)
        self.proxyPasswordInput = QLineEdit(proxyPassword, self)
        self.proxyPasswordInput.setEchoMode(QLineEdit.Password)

        layout.addWidget(QLabel("Proxy URL:"))
        layout.addWidget(self.proxyUrlInput)
        layout.addWidget(QLabel("Proxy User:"))
        layout.addWidget(self.proxyUserInput)
        layout.addWidget(QLabel("Proxy Password:"))
        layout.addWidget(self.proxyPasswordInput)

        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

        layout.addWidget(self.buttonBox)

    def getData(self):
        return (
            self.proxyUrlInput.text(),
            self.proxyUserInput.text(),
            self.proxyPasswordInput.text()
        )


def getProxySettings():
    settings = QgsSettings()

    proxyEnabled = settings.value("proxy/proxyEnabled", False, type=bool)
    if not proxyEnabled:
        return "", "", "", proxyEnabled

    proxyHost = settings.value("proxy/proxyHost", "", type=str)
    proxyPort = settings.value("proxy/proxyPort", "0")
    proxyUser = settings.value("proxy/proxyUser", "", type=str)
    proxyPassword = settings.value("proxy/proxyPassword", "", type=str)

    if proxyHost and proxyPort.isdigit():
        proxyUrl = f"{proxyHost}:{int(proxyPort)}"
    else:
        proxyUrl = ""

    return proxyUrl, proxyUser, proxyPassword, proxyEnabled
