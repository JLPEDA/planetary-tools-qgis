"""Resolve the macOS WebEngine helper's QGIS framework dependencies."""

import logging
import os
from pathlib import Path
import sys


LOGGER = logging.getLogger(__name__)


def link_frameworks(helper, application):
    helper = Path(helper)
    contents = Path(application).parent.parent
    frameworks = contents / "Frameworks"
    if contents.name != "Contents" or not helper.is_file():
        raise RuntimeError("Cannot locate the QGIS application or QtWebEngineProcess.")
    if helper.parent.name != "MacOS" or helper.parent.parent.name != "Contents":
        raise RuntimeError(f"Unexpected QtWebEngineProcess layout: {helper}")
    for name in ("QtGui", "QtCore"):
        if not (frameworks / f"{name}.framework" / "Versions/5" / name).is_file():
            raise RuntimeError(f"QGIS framework is missing: {name} in {frameworks}")
    # Resolve the parent before calculating a relative link through aliased Qt paths.
    frameworks = frameworks.resolve()
    destination = helper.parent.parent.resolve() / "Frameworks"
    broken_link = destination.is_symlink() and not destination.exists()
    if os.path.lexists(destination):
        if destination.resolve() == frameworks.resolve():
            LOGGER.info("QtWebEngine framework link is already configured: %s", destination)
            return
        if not destination.is_symlink() and all(
            (destination / f"{name}.framework" / "Versions/5" / name).is_file()
            for name in ("QtGui", "QtCore")
        ):
            return
        if not broken_link:
            raise RuntimeError(
                f"QtWebEngine framework path already exists: {destination}. "
                "It has not been overwritten.")
    try:
        if broken_link:
            destination.unlink()
            LOGGER.info("Removed broken QtWebEngine framework link: %s", destination)
        os.symlink(os.path.relpath(frameworks, destination.parent), destination,
                   target_is_directory=True)
    except OSError as exc:
        raise RuntimeError(f"Could not create the QtWebEngine framework link at {destination}: {exc}") from exc
    LOGGER.info("Created QtWebEngine framework link: %s -> %s", destination, frameworks)


def ensure_webengine_frameworks():
    if sys.platform != "darwin":
        return
    import PyQt5
    from qgis.PyQt.QtCore import QCoreApplication, QLibraryInfo

    override = os.environ.get("QTWEBENGINEPROCESS_PATH")
    if override:
        candidates = [Path(override)]
    else:
        candidates = [Path(QLibraryInfo.location(QLibraryInfo.LibraryExecutablesPath))
                      / "QtWebEngineProcess.app/Contents/MacOS/QtWebEngineProcess"]
        for directory in PyQt5.__path__:
            for qt in ("Qt5", "Qt"):
                candidates.append(Path(directory) / qt / "lib/QtWebEngineCore.framework/Helpers"
                                  / "QtWebEngineProcess.app/Contents/MacOS/QtWebEngineProcess")
    for helper in candidates:
        if helper.is_file():
            link_frameworks(helper, QCoreApplication.applicationFilePath())
            return
    raise RuntimeError("QtWebEngineProcess was not found in the active Qt installation.")
