"""The sheet of the second report."""

from facet.cli import gap


def test_the_white_sheet_is_seen() -> None:
    assert gap(0.1, 0.0001).endswith("white sheet: 436 samples")
