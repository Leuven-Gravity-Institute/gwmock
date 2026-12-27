"""What ``TemplateValidator`` accepts, and the error it gives for each kind of invalid template."""

from __future__ import annotations

import pytest

from gwmock.cli.utils.template import TemplateValidator


def test_a_template_of_known_fields_is_valid():
    """A format specification is allowed."""
    assert TemplateValidator.validate_template("{detector}-{counter:06d}.gwf", "noise") == (True, [])


@pytest.mark.parametrize(
    ("template", "error"),
    [
        ("{unknown}.gwf", "Missing template field: 'unknown'"),
        ("{detector", "Template formatting error: "),
        ("{detector.missing}", "Template validation error: "),
    ],
)
def test_an_invalid_template_is_refused_with_its_reason(template, error):
    """One error, which starts with the kind of problem."""
    valid, errors = TemplateValidator.validate_template(template, "noise")

    assert not valid
    assert len(errors) == 1
    assert errors[0].startswith(error)


def test_the_fields_of_a_template_are_extracted_without_their_format():
    """Each field once."""
    assert TemplateValidator.extract_template_fields("{detector}-{counter:06d}-{detector}") == {"detector", "counter"}
