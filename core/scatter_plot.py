"""Scatter plot data preparation logic based on the sample notebook."""

import json
import os

import numpy as np
from ..utils.matplotlib_font import apply_japanese_font, get_japanese_font_properties
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsGeometry,
    QgsProject,
    QgsRasterLayer,
    QgsVectorLayer,
)


def read_raster_data(
    x_path,
    x_band,
    y_path,
    y_band,
    use_mask=False,
    mask_source="",
    mask_layer=None,
    mask_geometry=None,
    canvas_crs=None,
    mask_type="binary",
    mask_field="",
    resample_key="BI",
):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    resample_options = {
        "NN": Resampling.nearest,
        "BI": Resampling.bilinear,
        "CC": Resampling.cubic,
    }
    resampling = resample_options.get(resample_key, Resampling.bilinear)

    if not x_path or not y_path:
        raise ValueError("Raster layers must have file-based data sources.")

    with rasterio.open(x_path) as x_src:
        img_x = x_src.read(x_band).astype(np.float32)
        nodata_x = x_src.nodata
        rows, cols = x_src.height, x_src.width
        transform = x_src.transform
        crs = x_src.crs

    with rasterio.open(y_path) as y_src:
        img_y_raw = y_src.read(y_band).astype(np.float32)
        y_rows, y_cols = y_src.height, y_src.width
        nodata_y = y_src.nodata
        if y_rows != rows or y_cols != cols:
            dst_data = np.empty(
                    (rows, cols),
                    dtype=y_src.dtypes[0]
                )
            reproject(
                source=rasterio.band(y_src, y_band),
                destination=dst_data,
                src_transform=y_src.transform,
                src_crs=y_src.crs,
                src_nodata=y_src.nodata,
                dst_transform=transform,
                dst_crs=crs,
                dst_width=cols,
                dst_height=rows,
                dst_nodata=y_src.nodata,
                resampling=resampling
            )
            img_y = dst_data.astype(np.float32)
        else:
            img_y = img_y_raw

    valid_mask = np.ones((rows, cols), dtype=bool)
    if nodata_x is not None:
        valid_mask &= ~np.isclose(img_x, nodata_x)
    if nodata_y is not None:
        valid_mask &= ~np.isclose(img_y, nodata_y)

    if use_mask:
        mask_data = build_mask_array(
            mask_source,
            mask_layer,
            mask_geometry,
            canvas_crs,
            mask_type,
            mask_field,
            rows,
            cols,
            transform,
            crs,
            resampling,
        )
        combined_mask = valid_mask & (mask_data > 0)
    else:
        combined_mask = valid_mask
        mask_data = np.ones((rows, cols), dtype=np.int32)

    if not np.any(combined_mask):
        raise ValueError("No valid overlapping pixels found.")

    return img_x, img_y, mask_data, combined_mask


def build_mask_array(mask_source, mask_layer, mask_geometry, canvas_crs, mask_type, mask_field, rows, cols, transform, crs, resampling):
    import rasterio
    from rasterio.features import rasterize
    from rasterio.warp import reproject

    if mask_source == "draw":
        if mask_geometry is None or mask_geometry.isNull():
            return np.zeros((rows, cols), dtype=np.int32)
        target_crs = QgsCoordinateReferenceSystem()
        if crs:
            target_crs.createFromWkt(crs.to_wkt())
        draw_geom = QgsGeometry(mask_geometry)
        if canvas_crs and canvas_crs.isValid() and target_crs.isValid() and canvas_crs != target_crs:
            xform = QgsCoordinateTransform(canvas_crs, target_crs, QgsProject.instance().transformContext())
            draw_geom.transform(xform)
        return rasterize(
            [(json.loads(draw_geom.asJson()), 1)],
            out_shape=(rows, cols),
            transform=transform,
            fill=0,
            dtype=np.int32,
        )

    if mask_layer is None:
        raise ValueError("Mask layer is required.")

    if isinstance(mask_layer, QgsRasterLayer):
        mask_path = mask_layer.source()
        if not mask_path or not os.path.exists(mask_path):
            raise ValueError("Mask raster layer must have a file-based data source.")
        with rasterio.open(mask_path) as msrc:
            if msrc.height != rows or msrc.width != cols:
                dst_data = np.empty(
                    (rows, cols),
                    dtype=msrc.dtypes[0]
                )
                reproject(
                    source=rasterio.band(msrc, 1),
                    destination=dst_data,
                    src_transform=msrc.transform,
                    src_crs=msrc.crs,
                    src_nodata=msrc.nodata,
                    dst_transform=transform,
                    dst_crs=crs,
                    dst_width=cols,
                    dst_height=rows,
                    dst_nodata=msrc.nodata,
                    resampling=resampling
                )
                return dst_data
            return msrc.read(1)

    if isinstance(mask_layer, QgsVectorLayer):
        if not mask_layer.isValid():
            raise ValueError("Failed to load vector mask.")
        if mask_field and mask_layer.fields().indexFromName(mask_field) < 0:
            raise ValueError("Specified mask field was not found in the vector layer.")
        try:
            import geopandas as gpd
        except ImportError as exc:
            raise ImportError("geopandas is required for vector mask processing.") from exc

        mask_path = resolve_layer_source_path(mask_layer)
        gdf = gpd.read_file(mask_path)
        if mask_field and mask_field not in gdf.columns:
            raise ValueError("Specified mask field was not found in the vector layer.")
        if gdf.crs != crs:
            gdf = gdf.to_crs(crs)

        if mask_field:
            shapes = (
                (geom, int(val))
                for geom, val in zip(gdf.geometry, gdf[mask_field])
                if geom is not None and val is not None
            )
        else:
            shapes = (
                (geom, 1)
                for geom in gdf.geometry
                if geom is not None
            )
        return rasterize(
            shapes,
            out_shape=(rows, cols),
            transform=transform,
            fill=0,
            dtype=np.int32,
        )

    raise ValueError("Unsupported mask source.")


def plot_scatter_data(
    figure,
    x_data,
    y_data,
    x_band,
    y_band,
    use_mask=False,
    mask_type="binary",
    mask_data=None,
    combined_mask=None,
    label_x=None,
    label_y=None,
    plot_type="scatter",
    save_plot=False,
    output_plot_path="",
):
    figure.clear()
    figure.patch.set_facecolor("white")
    ax = figure.add_subplot(111)
    ax.set_facecolor("white")
    font_properties = get_japanese_font_properties()
    if plot_type == "heatmap":
        if use_mask and mask_type in ("label", "vector") and mask_data is not None and combined_mask is not None:
            plot_mixed_class_heatmap(ax, x_data, y_data, mask_data, combined_mask)
        else:
            cmap = get_colormap("turbo", 256).copy()
            cmap.set_bad("white")
            cmap.set_under("white")
            hist = ax.hist2d(x_data[combined_mask], y_data[combined_mask], bins=200, cmap=cmap, cmin=1)
            figure.colorbar(hist[3], ax=ax, label="Count")
    elif use_mask and mask_type in ("label", "vector") and mask_data is not None and combined_mask is not None:
        classes = np.unique(mask_data[combined_mask])
        cmap = get_colormap("turbo", len(classes))
        for i, cls in enumerate(classes):
            cls_mask = combined_mask & (mask_data == cls)
            ax.scatter(
                x_data[cls_mask],
                y_data[cls_mask],
                s=1,
                alpha=0.3,
                color=cmap(i),
                label=f"Class {cls}",
            )
        ax.legend(markerscale=5, bbox_to_anchor=(1.05, 1), loc="upper left")
    else:
        ax.scatter(
            x_data[combined_mask],
            y_data[combined_mask],
            s=1,
            alpha=0.3,
            color="steelblue",
        )

    ax.set_xlabel(label_x if label_x is not None else f"band{x_band}")
    ax.set_ylabel(label_y if label_y is not None else f"band{y_band}")
    title_prefix = "Heatmap" if plot_type == "heatmap" else "Scatter Plot"
    ax.set_title(f"{title_prefix}: band{x_band} vs band{y_band}")
    apply_japanese_font(ax, font_properties)
    ax.grid(True, linestyle="--", alpha=0.5)
    figure.tight_layout()
    if save_plot:
        if not output_plot_path:
            raise ValueError("Output plot path is required when Save Plot is enabled.")
        figure.savefig(output_plot_path, dpi=150, bbox_inches="tight", facecolor="white")


def plot_mixed_class_heatmap(ax, x_data, y_data, mask_data, combined_mask, bins=200):
    from matplotlib.patches import Patch

    x_values = x_data[combined_mask]
    y_values = y_data[combined_mask]
    classes = np.unique(mask_data[combined_mask])
    if len(classes) == 0:
        return

    x_min, x_max = float(np.nanmin(x_values)), float(np.nanmax(x_values))
    y_min, y_max = float(np.nanmin(y_values)), float(np.nanmax(y_values))
    if x_min == x_max:
        x_min -= 0.5
        x_max += 0.5
    if y_min == y_max:
        y_min -= 0.5
        y_max += 0.5

    cmap = get_colormap("turbo", len(classes))
    image = np.zeros((bins, bins, 3), dtype=float)
    coverage = np.zeros((bins, bins), dtype=float)
    legend_handles = []
    x_edges = y_edges = None

    for index, cls in enumerate(classes):
        cls_mask = combined_mask & (mask_data == cls)
        if not np.any(cls_mask):
            continue
        hist, x_edges, y_edges = np.histogram2d(
            x_data[cls_mask],
            y_data[cls_mask],
            bins=bins,
            range=[[x_min, x_max], [y_min, y_max]],
        )
        max_count = np.nanmax(hist)
        if max_count <= 0:
            continue
        density = (hist / max_count).T
        color = np.array(cmap(index)[:3])
        image += density[:, :, None] * color
        coverage += density
        legend_handles.append(Patch(color=color, label=f"Class {cls}"))

    image += (1.0 - np.clip(coverage, 0, 1))[:, :, None]
    image = np.clip(image, 0, 1)
    if x_edges is None or y_edges is None:
        return
    ax.imshow(
        image,
        extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
        origin="lower",
        aspect="auto",
    )
    if legend_handles:
        ax.legend(handles=legend_handles, bbox_to_anchor=(1.05, 1), loc="upper left")


def get_colormap(name, num_classes):
    import matplotlib.pyplot as plt

    return plt.get_cmap(name, num_classes)


def resolve_layer_source_path(layer):
    source = layer.source()
    return source.split("|", 1)[0] if source else ""
