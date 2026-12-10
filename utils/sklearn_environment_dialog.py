"""First-use setup for the independent scikit-learn environment."""

import subprocess  # nosec B404
from html import escape
from urllib.parse import quote

from qgis.PyQt.QtCore import Qt, QThread, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QLabel, QMessageBox, QVBoxLayout,
)

from .managed_python import install_managed_runtime
from .sklearn_runtime import check_runtime, runtime_root


class _SetupThread(QThread):
    failed = pyqtSignal(str)
    succeeded = pyqtSignal()
    progress = pyqtSignal(str)

    def __init__(self, extra_env, parent):
        super().__init__(parent)
        self.extra_env = extra_env

    def run(self):
        try:
            install_managed_runtime(self.extra_env, self.progress.emit)
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.succeeded.emit()


class SklearnEnvironmentDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("scikit-learn environment setup")
        self.thread = None
        self.setup_succeeded = False
        self.wait_cursor = False
        layout = QVBoxLayout(self)
        label = QLabel(
            "<h3>Setting up a dedicated Python environment...</h3>"
            "<p>A dedicated Python environment will be created, and the libraries required "
            "for PCA and clustering standardization will be installed.</p>"
            "<ol>"
            "<li>Ensure you have an active internet connection.</li>"
            "<li>For details, see Section 2.4 of the User Manual.</li>"
            "<li>Click <b>OK</b> to start setup, or <b>Cancel</b> to return.</li>"
            "</ol>"
            f"<p><b>Environment location:</b> {escape(str(runtime_root()))}</p>")
        label.setTextFormat(Qt.RichText)
        label.setWordWrap(True)
        layout.addWidget(label)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("OK")
        self.buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        self.buttons.accepted.connect(self._start)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def _start(self):
        if self.thread is not None:
            return
        from .install_dialog import getProxySettings, ProxyDialog

        extra_env = {}
        proxy, user, password, enabled = getProxySettings()
        if enabled:
            dialog = ProxyDialog(proxy, user, password)
            if dialog.exec_() != QDialog.Accepted:
                return
            proxy, user, password = dialog.getData()
            auth = f"{quote(user, safe='')}:{quote(password, safe='')}@" if user and password else ""
            extra_env = {"http_proxy": f"http://{auth}{proxy}", "https_proxy": f"http://{auth}{proxy}"}
        self.buttons.setEnabled(False)
        self.status.setText("Creating environment and installing libraries. Please wait...")
        self.setup_succeeded = False
        self.thread = _SetupThread(extra_env, self)
        self.thread.progress.connect(self.status.setText)
        self.thread.failed.connect(self._failed)
        self.thread.succeeded.connect(self._succeeded)
        self.thread.finished.connect(self._finished)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.wait_cursor = True
        self.thread.start()

    def _restore_cursor(self):
        if self.wait_cursor:
            QApplication.restoreOverrideCursor()
            self.wait_cursor = False

    def _failed(self, message):
        self._restore_cursor()
        self.status.setText("Setup did not complete. Review the error details, then press OK to retry.")
        box = QMessageBox(QMessageBox.Critical, "Environment setup failed",
                          "The dedicated environment setup or verification did not complete.", parent=self)
        box.setDetailedText(message)
        box.exec_()

    def _succeeded(self):
        self.setup_succeeded = True

    def _finished(self):
        self._restore_cursor()
        self.thread.deleteLater()
        self.thread = None
        self.buttons.setEnabled(True)
        if self.setup_succeeded:
            self.accept()

    def reject(self):
        if self.thread is None:
            super().reject()

    def closeEvent(self, event):
        if self.thread is not None:
            event.ignore()
        else:
            super().closeEvent(event)


def ensure_sklearn_environment(parent=None):
    try:
        check_runtime()
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired):
        return SklearnEnvironmentDialog(parent).exec_() == QDialog.Accepted
    return True
