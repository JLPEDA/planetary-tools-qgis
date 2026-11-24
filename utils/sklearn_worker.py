"""Standalone entry point; this module must not import QGIS or plugin UI code."""

import json
from pathlib import Path
import sys
import traceback


def check_environment():
    from importlib.metadata import distribution

    if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise RuntimeError("An isolated Python 3.12 virtual environment is required.")
    prefix = Path(sys.prefix).resolve()
    config = (prefix / "pyvenv.cfg").read_text(encoding="utf-8").lower()
    if "include-system-site-packages = false" not in config:
        raise RuntimeError("System site-packages must be disabled.")
    requirements = Path(__file__).with_name("sklearn_requirements.txt")
    for line in requirements.read_text(encoding="utf-8").splitlines():
        name, version = line.split("==")
        package = distribution(name)
        if package.version != version or not Path(package.locate_file("")).resolve().is_relative_to(prefix):
            raise RuntimeError(f"The dedicated environment requires {name}=={version}.")
    print("Loading NumPy...", flush=True)
    import numpy as np
    print("Loading scikit-learn and its SciPy dependencies...", flush=True)
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    print("Checking PCA and standardization...", flush=True)
    data = np.array([[1., 2.], [3., 5.], [6., 4.]])
    PCA(n_components=1).fit_transform(data)
    StandardScaler().fit_transform(data)
    print("Library verification completed.", flush=True)


def run_job(directory):
    import numpy as np

    request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    data = np.load(directory / "input.npy", allow_pickle=False)
    if request["operation"] == "pca":
        from sklearn.decomposition import PCA

        params = request["params"]
        pca = PCA(
            n_components=params.get("n_components"),
            copy=params.get("copy", True),
            whiten=params.get("whiten", False),
            svd_solver=params.get("svd_solver", "auto"),
            tol=params.get("tol", 0.0),
            iterated_power=params.get("iterated_power", "auto"),
            n_oversamples=params.get("n_oversamples", 10),
            power_iteration_normalizer=params.get("power_iteration_normalizer", "auto"),
            random_state=params.get("random_state", 0),
        )
        scores = pca.fit_transform(data)
        arrays = {
            "scores": scores,
            "components_": pca.components_,
            "mean_": pca.mean_,
            "explained_variance_ratio_": pca.explained_variance_ratio_,
            "explained_variance_": pca.explained_variance_,
            "singular_values_": pca.singular_values_,
            "n_components_": np.asarray(pca.n_components_),
            "noise_variance_": np.asarray(pca.noise_variance_),
        }
        if not params.get("copy", True):
            arrays["modified_input"] = data
    elif request["operation"] == "standardize":
        from sklearn.preprocessing import StandardScaler

        arrays = {"data": StandardScaler().fit_transform(data)}
    else:
        raise ValueError("Unknown scikit-learn operation.")
    np.savez(directory / "result.npz", **arrays)


if __name__ == "__main__":
    try:
        check_environment()
        if sys.argv[1] != "--check":
            run_job(Path(sys.argv[1]))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
