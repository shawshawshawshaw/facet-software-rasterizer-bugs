"""Materials."""

from __future__ import annotations

from dataclasses import dataclass

from .texture import Texture

MODES = ("opaque", "cutout", "blend")


@dataclass(frozen=True)
class Material:
    """How a surface looks. ``mode`` and ``cutoff`` are explained in section 5 of the contract."""

    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    texture: Texture | None = None
    mode: str = "opaque"
    cutoff: float = 0.5
    double_sided: bool = True

    def __post_init__(self) -> None:
        color = tuple(float(c) for c in self.color)
        if len(color) != 4 or not all(0 <= c <= 1 for c in color):
            raise ValueError("color must be four numbers between 0 and 1")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        if not 0 <= self.cutoff <= 1:
            raise ValueError("cutoff must be between 0 and 1")
        object.__setattr__(self, "color", color)
