"""Manage the independent scikit-learn interpreter and file-based requests."""

import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import time


LOGGER = logging.getLogger(__name__)
WORKER = Path(__file__).with_name("sklearn_worker.py")
REQUIREMENTS = Path(__file__).with_name("sklearn_requirements.txt")


class RuntimeCheckTimeout(RuntimeError):
    """The installed environment is retained for another startup check."""


def verify_runtime(python, progress=None):
    timeout = 600 if sys.platform == "darwin" else 60
    message = "Checking installed libraries. The first check may take several minutes..."
    LOGGER.info(message)
    if progress:
        progress(message)
    try:
        output = run_python(python, [WORKER, "--check"], timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or b""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        LOGGER.warning("Startup check timed out after %s seconds. Progress: %s", timeout, output)
        raise RuntimeCheckTimeout(
            f"Library verification exceeded {timeout} seconds. The environment has been retained. "
            "Press OK to retry verification without downloading or reinstalling.\n"
            f"{output}") from exc
    LOGGER.info("Library verification completed: %s", output.strip())


def activate_runtime(python):
    root = runtime_root()
    config = Path(python).parent.parent / "active.json"
    config.write_text(json.dumps({"python": str(python)}), encoding="utf-8")
    os.replace(str(config), str(root / "active.json"))
    (root / "pending.json").unlink(missing_ok=True)


def resume_runtime(progress=None):
    pending = runtime_root() / "pending.json"
    if not pending.is_file():
        return False
    python = Path(json.loads(pending.read_text(encoding="utf-8"))["python"])
    if not python.is_file():
        pending.unlink()
        return False
    LOGGER.info("Retrying verification of the retained environment: %s", python)
    verify_runtime(python, progress)
    activate_runtime(python)
    return True


def runtime_root():
    if sys.platform not in ("win32", "darwin"):
        raise RuntimeError("The dedicated environment supports Windows and macOS.")
    return Path(__file__).resolve().parent.parent / "sklearn"


def clean_environment(python):
    prefixes = ("PYTHON", "QT_", "QGIS", "GDAL", "PROJ", "DYLD_", "LD_", "PIP_")
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(prefixes)
           and key.upper() not in ("VIRTUAL_ENV", "CONDA_PREFIX", "PATH")}
    if sys.platform == "win32":
        windows = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        paths = [str(Path(python).parent), str(windows / "System32"), str(windows)]
    else:
        paths = [str(Path(python).parent), "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    env["PATH"] = os.pathsep.join(paths)
    env["PYTHONNOUSERSITE"] = "1"
    env["PIP_CONFIG_FILE"] = os.devnull
    return env


def run_python(python, arguments, timeout=None, extra_env=None):
    env = clean_environment(python)
    if extra_env:
        env.update(extra_env)
    result = subprocess.run(  # nosec B603
        [str(python), "-I", *map(str, arguments)],
        env=env, cwd=str(Path(python).parent),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8", errors="replace", timeout=timeout,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    if result.returncode:
        detail = re.sub(r"(https?://)[^\s/@]+@", r"\1[credentials removed]@",
                        (result.stderr or result.stdout).strip())
        raise RuntimeError(f"Dedicated Python exited with code {result.returncode}.\n{detail[-12000:]}")
    return result.stdout


def configured_python():
    config = runtime_root() / "active.json"
    try:
        python = Path(json.loads(config.read_text(encoding="utf-8"))["python"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("The dedicated scikit-learn environment has not been configured.") from exc
    if not python.is_file():
        raise RuntimeError("The dedicated Python executable is missing. Recreate the environment.")
    return python


def check_runtime():
    run_python(configured_python(), [WORKER, "--check"], timeout=60)


def create_runtime(base_python, extra_env=None, progress=None):
    base_python = Path(base_python).absolute()
    version = json.loads(run_python(base_python, ["-c",
        "import json,sys; print(json.dumps(list(sys.version_info[:2])))"], timeout=30))
    if version != [3, 12]:
        raise RuntimeError("The dedicated interpreter must be Python 3.12.")
    root = runtime_root()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="py312-", dir=str(root)))
    python = directory / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    LOGGER.info("Creating dedicated scikit-learn environment: %s", directory)
    try:
        run_python(base_python, ["-m", "venv", directory], timeout=180)
        run_python(python, ["-m", "pip", "install", "--only-binary=:all:",
                           "-r", REQUIREMENTS], timeout=1800, extra_env=extra_env)
        (root / "pending.json").write_text(json.dumps({"python": str(python)}), encoding="utf-8")
        verify_runtime(python, progress)
        activate_runtime(python)
    except RuntimeCheckTimeout:
        LOGGER.warning("Retaining the environment after a startup check timeout: %s", directory)
        raise
    except Exception:
        (root / "pending.json").unlink(missing_ok=True)
        shutil.rmtree(directory, ignore_errors=True)
        LOGGER.error("Dedicated scikit-learn environment setup failed.")
        raise
    LOGGER.info("Dedicated scikit-learn environment is ready.")


def execute(operation, data, params=None):
    import numpy as np

    python = configured_python()
    started = time.monotonic()
    LOGGER.info("Starting external scikit-learn operation: %s, shape=%s", operation, data.shape)
    try:
        with tempfile.TemporaryDirectory(prefix="hayabusa-sklearn-") as temporary:
            directory = Path(temporary)
            np.save(directory / "input.npy", data, allow_pickle=False)
            (directory / "request.json").write_text(
                json.dumps({"operation": operation, "params": params or {}}), encoding="utf-8")
            run_python(python, [WORKER, directory])
            with np.load(directory / "result.npz", allow_pickle=False) as result:
                arrays = {name: result[name] for name in result.files}
        LOGGER.info("External %s completed in %.2f seconds.", operation, time.monotonic() - started)
        return arrays
    except Exception:
        LOGGER.error("External scikit-learn operation failed: %s", operation)
        raise


def standardize(data):
    return execute("standardize", data)["data"]
