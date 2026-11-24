"""Clustering algorithms based on the sample notebooks."""

import warnings

import numpy as np
from pyclustering.cluster.center_initializer import kmeans_plusplus_initializer
from pyclustering.cluster.kmeans import kmeans, kmeans_observer
from pyclustering.cluster.xmeans import splitting_type, xmeans
from pyclustering.cluster.gmeans import gmeans
from pyclustering.utils.metric import distance_metric, type_metric


if not hasattr(np, "warnings"):
    np.warnings = warnings


def perform_clustering(data, algo_name, params):
    info = {}
    data_list = data.tolist()
    random_state = params.get("random_state")
    ccore = params.get("ccore", True)
    tolerance = params.get("tolerance", 0.25)

    if algo_name == "K-means":
        n_clusters = params["n_clusters"]
        observer = kmeans_observer()
        initial_centers = kmeans_plusplus_initializer(
            data_list,
            n_clusters,
            amount_candidates=params.get("candidates", 1),
            random_state=random_state,
        ).initialize()
        model = kmeans(
            data_list,
            initial_centers,
            tolerance=tolerance,
            ccore=ccore,
            metric=metric_value(params.get("metric_name", "euclidean_square")),
            itermax=params.get("max_iter", 10),
            observer=observer,
        )
        model.process()
        clusters = model.get_clusters()
        labels = clusters_to_labels(len(data), clusters)
        info["n_clusters"] = n_clusters
        info["max_iter"] = params.get("max_iter", 10)
        info["centers"] = model.get_centers()
        info["inertia"] = model.get_total_wce()
        info["iterations"] = len(observer)
        if params.get("output_evolution_centers", False):
            info["evolution_centers"] = [observer.get_centers(i) for i in range(len(observer))]
        return labels, info

    if algo_name == "X-means":
        criterion_map = {
            "BIC": splitting_type.BAYESIAN_INFORMATION_CRITERION,
            "MNDL": splitting_type.MINIMUM_NOISELESS_DESCRIPTION_LENGTH,
        }
        if params.get("use_initial_centers", True):
            if params.get("input_is_raster", False):
                initial_centers = kmeans_plusplus_initializer(
                    data_list,
                    params.get("k_init", 2),
                    amount_candidates=params.get("candidates", 1),
                    random_state=random_state,
                ).initialize()
            else:
                initial_centers = kmeans_plusplus_initializer(
                    data_list,
                    params.get("k_init", 2),
                    random_state=random_state,
                ).initialize()
        else:
            initial_centers = None

        if params.get("input_is_raster", False):
            model = xmeans(
                data_list,
                initial_centers=initial_centers,
                kmax=params.get("kmax", 20),
                tolerance=tolerance,
                criterion=criterion_map[params.get("criterion_type", "BIC")],
                ccore=ccore,
                random_state=random_state,
                repeat=params.get("repeat", 1),
                metric=metric_value(params.get("metric_name", "euclidean_square")),
                alpha=params.get("alpha", 0.9),
                beta=params.get("beta", 0.9),
            )
        else:
            model = xmeans(
                data_list,
                initial_centers=initial_centers,
                kmax=params.get("kmax", 20),
                tolerance=tolerance,
                criterion=criterion_map[params.get("criterion_type", "BIC")],
                ccore=ccore,
                random_state=random_state,
            )

        model.process()
        clusters = model.get_clusters()
        labels = clusters_to_labels(len(data), clusters)
        info["n_clusters"] = len(clusters)
        info["centers"] = model.get_centers()
        info["inertia"] = model.get_total_wce()
        return labels, info

    if algo_name == "G-means":
        model = gmeans(
            data_list,
            k_max=params.get("kmax", 10),
            tolerance=tolerance,
            repeat=params.get("repeat", 3),
            ccore=ccore,
            random_state=random_state,
        )
        model.process()
        clusters = model.get_clusters()
        labels = clusters_to_labels(len(data), clusters)
        info["n_clusters"] = len(clusters)
        info["centers"] = model.get_centers()
        info["inertia"] = model.get_total_wce()
        if info["n_clusters"] > params.get("kmax", 10):
            info["warning"] = (
                f"Warning: Cluster count ({info['n_clusters']}) exceeds Max Cluster Count ({params.get('kmax', 10)}) "
                "due to a known library issue."
            )
        return labels, info

    raise ValueError(f"Unsupported clustering algorithm: {algo_name}")


def metric_value(metric_name):
    metric_options = {
        "euclidean": type_metric.EUCLIDEAN,
        "euclidean_square": type_metric.EUCLIDEAN_SQUARE,
        "manhattan": type_metric.MANHATTAN,
        "chebyshev": type_metric.CHEBYSHEV,
        "minkowski": type_metric.MINKOWSKI,
    }
    return distance_metric(metric_options[metric_name])


def clusters_to_labels(data_length, clusters):
    labels = np.empty(data_length, dtype=np.int32)
    for cluster_id, indices in enumerate(clusters):
        labels[indices] = cluster_id
    return labels
