# QGIS Plugin for Small-Body Data Analysis

This QGIS plugin provides tools for visualizing, measuring, converting, and analyzing data from irregularly shaped small bodies such as Ryugu and Bennu.

The plugin integrates workflows used in small-body data analysis into QGIS. It supports SBMT and AiGIS format conversion, 3D visualization, area and distance measurement, spectrum visualization, spectral feature calculation, TIR temperature comparison, scatter plot display, clustering, PCA, raster map creation, and legend export.

This plugin was developed by the Japan Aerospace Exploration Agency (JAXA).

## Requirements

- QGIS 3.40
- Windows and macOS. Linux is not supported by the dependency installer or the dedicated scikit-learn environment.
- Python packages listed in `utils/requirements.txt`
- Internet access for automatic setup of the dedicated Python environment
- Inkscape or Ghostscript, installed separately and available on the QGIS process's `PATH`, for EPS legend export only

## Features

Each function is available from the plugin's menu in QGIS.

| Function | Description |
| --- | --- |
| 3D Viewer | Projects QGIS raster and vector layers onto a 3D shape model of a small body. |
| Measurement | Measures line length and polygon area on both a rotational ellipsoid and a 3D shape model. Batch measurement is also supported. |
| Map Creation | Creates raster maps from vector attributes. |
| SBMT Conversion | Converts SBMT-derived Shapefiles into GIS formats such as GeoPackage. |
| AiGIS Conversion | Converts between GIS formats and AiGIS map or spectrum data formats. |
| Spectrum Visualization | Visualizes spectrum data for selected features or layers. |
| 2D Profile | Displays profiles along a user-defined line using DEM, LiDAR, or 3D model data. |
| Scatter Plot | Displays scatter plots using raster band values, with optional mask support. |
| TIR Temperature Comparison | Compares TIR temperature data and performs emissivity correction. |
| Spectral Feature Analysis | Calculates spectral slope, absorption depth, and kink position. |
| Cluster Analysis | Performs K-means, X-means, and G-means clustering. |
| PCA | Performs principal component analysis. |
| Legend Export | Exports map images with legends. |

## Installation

Install the plugin from a ZIP package using the QGIS Plugin Manager.

1. Start QGIS.
2. Open `Plugins` > `Manage and Install Plugins`.
3. Select `Install from ZIP`.
4. Select the plugin ZIP file.
5. Enable the plugin after installation.

After the plugin is enabled, the functions are available from the plugin's menu.

## Python Dependencies

The plugin uses additional Python libraries listed in `utils/requirements.txt`.

- pyvista
- pyvistaqt
- vtk
- numpy
- pandas
- shapely
- scipy
- pyproj
- geopandas
- fiona
- rasterio
- matplotlib
- PyQtWebEngine
- astropy
- trimesh
- embreex
- rtree
- spiceypy
- pyclustering

When a function is launched, the plugin checks whether the required libraries are available. If required libraries are missing, an installation dialog is displayed.

The required packages can also be installed manually with the Python environment used by QGIS. Run the commands below from the plugin directory so that `utils/requirements.txt` resolves correctly.

### Windows

Use the Python executable bundled with the target QGIS installation. For OSGeo4W based QGIS installations, run the following command from the OSGeo4W shell or from a command prompt configured for QGIS:

```bash
python -m pip install -r utils/requirements.txt
```

### macOS

Use the Python executable used by QGIS and run:

```bash
python -m pip install -r utils/requirements.txt
```

After installing the dependencies, restart QGIS before using the plugin.

### Dedicated scikit-learn environment (Windows and macOS)

PCA and the optional standardization step in clustering run in a separate process.
K-means, X-means and G-means themselves continue to use pyclustering inside QGIS.

1. Run PCA, or run clustering with standardization enabled.
2. If the dedicated environment is missing or invalid, an installation confirmation dialog is shown.
3. Press **OK** to download private Python 3.12, create a venv without system site-packages, and install `utils/sklearn_requirements.txt`.
4. Press **Cancel** (or close the dialog) to leave the environment unmodified. No download or installation starts before OK.
5. When setup finishes, the requested calculation continues. Subsequent runs reuse a healthy environment without installing anything.

No manual Python installation or executable selection is required. Existing Python
installations (including Python 3.13), system PATH, and QGIS libraries are not changed.
Python 3.12.14 is downloaded from the pinned
[python-build-standalone release 20260901](https://github.com/astral-sh/python-build-standalone/releases/tag/20260901)
maintained by Astral. The archive's SHA-256 is verified before extraction and execution.
Automatic setup supports Windows x86-64 and macOS Intel/Apple Silicon distributions.
The dedicated dependencies are NumPy 1.26.4, SciPy 1.14.1, scikit-learn 1.5.2,
joblib 1.4.2 and threadpoolctl 3.5.0. Setup requires binary wheels for the selected
Python/OS/CPU combination; missing wheels produce a setup error with details.

Environments, private Python distributions and the active configuration are stored
in `sklearn/` directly under the plugin directory on Windows and macOS.
Existing environments outside the plugin directory are not migrated; run setup again
to create an environment in the new location.

Setup respects the QGIS proxy settings for both Python downloads and pip. Failed setup can be retried with OK; the active
configuration is replaced only after the new environment passes verification.
If verification fails on a later run, the setup dialog is shown again.
Older environments and their Python distributions remain available on disk; they are
not removed automatically. Keep the active environment's private Python directory intact.

The subprocess uses numeric NPY/NPZ files and JSON, not serialized scikit-learn objects.
Temporary calculation files are removed when the request finishes or raises an error.
QGIS's Python/Qt/GDAL/PROJ search settings are not inherited by the dedicated interpreter.
Other features still use QGIS-side dependencies, including pandas and Rasterio;
their installation and compatibility are not addressed by this isolation.

## EPS Legend Export Dependencies

EPS export requires an external command-line converter. Install either Inkscape or
Ghostscript separately; the plugin does not install these applications. PNG, JPEG,
and TIFF legend exports do not require either converter.

1. Install Inkscape or Ghostscript for your operating system.
2. Make the executable available on the `PATH` inherited by QGIS:
   - Inkscape: `inkscape`.
   - Ghostscript on Windows: `gswin64c` or `gswin32c`.
   - Ghostscript on macOS: `gs`.
3. Restart QGIS after changing `PATH`. On macOS, ensure the environment used to
   launch QGIS contains the converter directory; a terminal-only `PATH` setting
   may not be inherited when QGIS is launched from Finder.
4. Open `Legend Export`, select EPS, and export the map. If no converter is found
   or conversion fails, the plugin displays an error with details.

The plugin tries Inkscape first and falls back to Ghostscript. Install the
converter under its applicable license and follow its installation instructions.

## Third-Party Components

This plugin includes Chart.js for spectrum chart visualization. The Chart.js license file is included under `ui/visualizeSpectrum/html/js/lib/chartjs/LICENSE.md`.

Automatic Python setup downloads an unmodified python-build-standalone distribution;
the license files included in that distribution are retained during extraction.

The plugin also depends on the Python packages listed in `utils/requirements.txt`. Users and distributors must comply with the license terms of QGIS, this plugin, Chart.js, and all Python dependencies.

## License

This plugin is distributed under the GNU General Public License version 2. The license text is included in the `LICENSE` file.

When this plugin is distributed, the corresponding source code must be made available under GPL-compatible terms.
