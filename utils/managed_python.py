"""Download a pinned private CPython distribution after installation consent."""

import hashlib
import logging
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
import tarfile
import tempfile
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .sklearn_runtime import RuntimeCheckTimeout, create_runtime, resume_runtime, runtime_root


LOGGER = logging.getLogger(__name__)
PYTHON_VERSION = "3.12.14"
RELEASE = "20260901"
DOWNLOAD_ROOT = f"https://github.com/astral-sh/python-build-standalone/releases/download/{RELEASE}"
# Checksums published with the pinned python-build-standalone release.
DISTRIBUTIONS = {
    ("win32", "x86_64"): (
        "x86_64-pc-windows-msvc",
        "7c45c9622400d578709a9b2cddbe8124cc21d382409d9f13406d706d28e31b14"),  # pragma: allowlist secret
    ("darwin", "x86_64"): (
        "x86_64-apple-darwin",
        "65b195c9cedc1fef6767f044f9822069adbd1bd9204d424ece4628776fdc04bb"),  # pragma: allowlist secret
    ("darwin", "arm64"): (
        "aarch64-apple-darwin",
        "81a359f1cfadd4da11766534c5913791cea55f26e1bb902cacd2a531bb1e4b2b"),  # pragma: allowlist secret
}


def distribution():
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    try:
        target, checksum = DISTRIBUTIONS[(sys.platform, machine)]
    except KeyError as exc:
        raise RuntimeError(f"Automatic Python setup does not support {sys.platform}/{machine}.") from exc
    name = f"cpython-{PYTHON_VERSION}+{RELEASE}-{target}-install_only_stripped.tar.gz"
    return f"{DOWNLOAD_ROOT}/{name}", checksum


def download_python(url, checksum, destination, extra_env=None):
    proxies = {key[:-6]: value for key, value in (extra_env or {}).items()
               if key in ("http_proxy", "https_proxy")}
    opener = build_opener(ProxyHandler(proxies) if proxies else ProxyHandler())
    request = Request(url, headers={"User-Agent": "Hayabusa2DataScope-PythonSetup"})
    digest = hashlib.sha256()
    size = 0
    with opener.open(request, timeout=60) as response, destination.open("wb") as output:
        if urlsplit(response.geturl()).scheme != "https":
            raise RuntimeError("Python downloads must use HTTPS.")
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > 128 * 1024 * 1024:
                raise RuntimeError("Python archive exceeds the allowed download size.")
            output.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != checksum:
        raise RuntimeError("Python download checksum verification failed. Please retry setup.")


def extract_python(archive, destination):
    root = destination.resolve()
    total = 0
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            name = PurePosixPath(member.name)
            if (name.is_absolute() or ".." in name.parts or not name.parts
                    or name.parts[0] != "python" or "\\" in member.name or ":" in member.name):
                raise RuntimeError("Unsafe path in Python archive.")
            target = root.joinpath(*name.parts)
            try:
                target.resolve().relative_to(root)
                if member.issym() or member.islnk():
                    link = PurePosixPath(member.linkname)
                    if link.is_absolute() or "\\" in member.linkname or ":" in member.linkname:
                        raise ValueError("Absolute archive link")
                    origin = target.parent if member.issym() else root
                    origin.joinpath(*link.parts).resolve().relative_to(root)
            except ValueError as exc:
                raise RuntimeError("Unsafe link in Python archive.") from exc
            if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                raise RuntimeError("Unsupported entry in Python archive.")
            total += member.size
            if total > 1024 * 1024 * 1024:
                raise RuntimeError("Python archive exceeds the allowed extracted size.")
            if hasattr(tarfile, "data_filter"):
                bundle.extract(member, root, filter="data")
            else:
                bundle.extract(member, root)


def install_managed_runtime(extra_env=None, progress=None):
    """Called only by the setup thread started by the dialog's OK button."""
    url, checksum = distribution()
    if resume_runtime(progress):
        return
    root = runtime_root().resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="cpython-", dir=str(root))).resolve()

    def report(message):
        LOGGER.info(message)
        if progress:
            progress(message)

    try:
        archive = directory / "python.tar.gz"
        report("Downloading Python 3.12...")
        download_python(url, checksum, archive, extra_env)
        report("Extracting verified Python distribution...")
        extract_python(archive, directory)
        archive.unlink()
        python = directory / "python" / ("python.exe" if sys.platform == "win32" else "bin/python3.12")
        report("Creating virtual environment and installing libraries...")
        create_runtime(python, extra_env=extra_env, progress=report)
    except RuntimeCheckTimeout:
        LOGGER.warning("Retaining private Python for another startup check: %s", directory)
        raise
    except Exception:
        directory.relative_to(root)
        shutil.rmtree(directory, ignore_errors=True)
        LOGGER.error("Automatic Python setup failed.")
        raise
    report("Python and the dedicated environment are ready.")
