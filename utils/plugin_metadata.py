"""Read the display name from the plugin metadata."""

from configparser import ConfigParser
from pathlib import Path


def get_plugin_name():
    """Return the configured display name without caching it."""
    metadata_path = Path(__file__).resolve().parent.parent / "metadata.txt"
    metadata = ConfigParser(interpolation=None)
    with metadata_path.open(encoding="utf-8-sig") as stream:
        metadata.read_file(stream)
    name = metadata.get("general", "name").strip()
    if not name:
        raise ValueError("The plugin name in metadata.txt must not be empty.")
    return name
