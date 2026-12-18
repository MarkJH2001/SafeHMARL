"""Gateway inspection geometry, in metres in the station frame."""

from __future__ import annotations

import json
from importlib.resources import files


def _tuples(value):
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value


def load_geometry():
    """Return the 24 viewpoints and 25 oriented Gateway collision boxes."""
    data = json.loads(files(__package__).joinpath("gateway.json").read_text())
    data["shield"] = {name: _tuples(value) for name, value in data["shield"].items()}
    return data
