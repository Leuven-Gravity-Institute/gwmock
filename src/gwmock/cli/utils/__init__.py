"""Utility functions for the gwmock CLI.

Importing it registers the types of :mod:`gwmock.utils.yaml_types` with PyYAML, for the modules of this package.
"""

from __future__ import annotations

from gwmock.utils.yaml_types import (
    construct_numpy_array,
    construct_quantity,
    register_yaml_types,
    represent_numpy_array,
    represent_quantity,
)

__all__ = [
    "construct_numpy_array",
    "construct_quantity",
    "represent_numpy_array",
    "represent_quantity",
]

register_yaml_types()
