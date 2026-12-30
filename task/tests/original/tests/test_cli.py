"""The commands print what they are asked for."""

import pytest

from facet.cli import main


@pytest.mark.parametrize(
    ("command", "lines", "width"),
    [
        (["wall", "--turn", "0"], 30, 72),
        (["gap", "--width", "0.05"], 31, 72),
        (["turntable", "--size", "12"], 12, 24),
    ],
)
def test_pictures(command: list[str], lines: int, width: int, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(command) == 0
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == lines
    assert len(printed[0]) == width


def test_drag_reports_every_step(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["drag", "--steps", "2"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 3
    assert printed[0].startswith("step 0: 20 tiles redrawn")


def test_lookups_reports_every_frame(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lookups"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 3
