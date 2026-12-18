"""Locate the experiment configuration, weights and recorded data."""
from pathlib import Path


def resource_root():
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "configs" / "task.json").is_file():
        return source_root
    return Path(__file__).resolve().parent / "resources"
