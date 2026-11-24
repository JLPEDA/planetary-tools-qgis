from types import SimpleNamespace

from ..utils.sklearn_runtime import execute


def perform_pca(data, params):
    """Apply PCA to the input data and return the transformed result."""
    result = execute("pca", data, params)
    scores = result.pop("scores")
    if "modified_input" in result:
        data[...] = result.pop("modified_input")
    result["n_components_"] = int(result["n_components_"])
    result["noise_variance_"] = float(result["noise_variance_"])
    pca = SimpleNamespace(**result)
    return scores, pca.components_, pca.mean_, pca
