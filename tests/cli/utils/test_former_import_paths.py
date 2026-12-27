"""Helpers that moved from ``gwmock.cli.utils`` to ``gwmock.utils`` can still be imported from where they were."""

from __future__ import annotations

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    ("former", "current", "name"),
    [
        ("cli.utils.segment_layout", "segment_layout", "SegmentLayout"),
        ("cli.utils.segment_layout", "segment_layout", "resolve_segment_count"),
        ("cli.utils.template", "template", "expand_template_variables"),
        ("cli.utils.template", "template", "_expand_string_template"),
        ("cli.utils.template", "template", "_value_to_string_list"),
        ("cli.utils.template", "errors", "UnknownTemplateVariableError"),
        ("cli.utils.config_resolution", "datetime_parser", "parse_seconds"),
        ("cli.utils", "yaml_types", "construct_numpy_array"),
        ("cli.utils", "yaml_types", "construct_quantity"),
        ("cli.utils", "yaml_types", "represent_numpy_array"),
        ("cli.utils", "yaml_types", "represent_quantity"),
    ],
)
def test_the_former_path_gives_the_same_object(former, current, name):
    """The same object, not a copy: a class imported from either path passes the other's ``isinstance``."""
    moved = getattr(import_module(f"gwmock.utils.{current}"), name)

    assert getattr(import_module(f"gwmock.{former}"), name) is moved
    assert moved.__module__ == f"gwmock.utils.{current}"
