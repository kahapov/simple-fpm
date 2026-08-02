from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class LEDConfiguration:
    positions_mm: torch.Tensor
    names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        assert torch.is_tensor(self.positions_mm), type(self.positions_mm)
        assert self.positions_mm.ndim == 2, self.positions_mm.shape
        assert self.positions_mm.shape[1] == 3, self.positions_mm.shape
        assert torch.is_floating_point(self.positions_mm), self.positions_mm.dtype
        assert bool(torch.all(torch.isfinite(self.positions_mm)))
        if self.names is not None:
            assert len(self.names) == len(self.positions_mm), (len(self.names), len(self.positions_mm))
            assert len(set(self.names)) == len(self.names), self.names

    @classmethod
    def from_positions_mm(
        cls,
        positions_mm: torch.Tensor | Sequence[Sequence[float]],
        *,
        names: Sequence[str] | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        sort_by_illumination_na: bool = True,
    ) -> "LEDConfiguration":
        positions = torch.as_tensor(positions_mm, dtype=dtype, device=device)
        assert positions.ndim == 2 and positions.shape[1] == 3, positions.shape
        assert bool(torch.all(torch.isfinite(positions)))
        names_tuple = None if names is None else tuple(str(name) for name in names)
        if sort_by_illumination_na:
            order = torch.argsort(torch.linalg.vector_norm(positions[:, :2], dim=1) / positions[:, 2].abs())
            positions = positions[order]
            if names_tuple is not None:
                names_tuple = tuple(names_tuple[int(index)] for index in order.cpu().tolist())
        return cls(positions, names_tuple)

    @classmethod
    def regular_grid(
        cls,
        *,
        size_led_grid: tuple[int, int],
        led_spacing_mm: float,
        z_distance_mm: float,
        used_led_diameter_grid: float | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> "LEDConfiguration":
        nx, ny = size_led_grid
        assert isinstance(nx, int) and nx > 0, nx
        assert isinstance(ny, int) and ny > 0, ny
        assert led_spacing_mm > 0, led_spacing_mm
        assert z_distance_mm > 0, z_distance_mm
        diameter = float(min(nx, ny)) if used_led_diameter_grid is None else used_led_diameter_grid
        assert diameter > 0, diameter
        x = (torch.arange(nx, dtype=dtype, device=device) - (nx - 1) / 2) * -led_spacing_mm
        y = (torch.arange(ny, dtype=dtype, device=device) - (ny - 1) / 2) * -led_spacing_mm
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        ix, iy = torch.meshgrid(torch.arange(nx, device=device), torch.arange(ny, device=device), indexing="ij")
        mask = torch.sqrt((ix - nx // 2).to(dtype) ** 2 + (iy - ny // 2).to(dtype) ** 2) < diameter / 2
        positions = torch.stack((xx, yy, torch.full_like(xx, z_distance_mm)), dim=-1)[mask]
        assert len(positions) > 0, diameter
        return cls.from_positions_mm(positions, dtype=dtype, device=device)

    def to(self, *args, **kwargs) -> "LEDConfiguration":
        return LEDConfiguration(self.positions_mm.to(*args, **kwargs), self.names)

    def illumination_vectors(self, sample_position_mm=(0.0, 0.0, 0.0)) -> torch.Tensor:
        sample = torch.as_tensor(sample_position_mm, dtype=self.positions_mm.dtype, device=self.positions_mm.device)
        assert sample.shape == (3,), sample.shape
        vectors = self.positions_mm - sample
        norms = torch.linalg.vector_norm(vectors, dim=1, keepdim=True)
        assert bool(torch.all(norms > 0)), norms
        return vectors / norms

    def illumination_na(self) -> torch.Tensor:
        return torch.linalg.vector_norm(self.illumination_vectors()[:, :2], dim=1)

    def wavevectors_1_per_um(self, *, wavelength_um: float) -> torch.Tensor:
        assert wavelength_um > 0, wavelength_um
        return self.illumination_vectors()[:, :2] / wavelength_um


@dataclass(frozen=True)
class SimpleFPMConfig:
    led_configuration: LEDConfiguration
    sample_size_um: tuple[float, float]
    pixel_size_um: float
    magnification: float
    wavelength_um: float
    objective_na: float

    def __post_init__(self) -> None:
        assert isinstance(self.led_configuration, LEDConfiguration), type(self.led_configuration)
        assert len(self.sample_size_um) == 2, self.sample_size_um
        assert all(value > 0 for value in self.sample_size_um), self.sample_size_um
        assert self.pixel_size_um > 0, self.pixel_size_um
        assert self.magnification > 0, self.magnification
        assert self.wavelength_um > 0, self.wavelength_um
        assert self.objective_na > 0, self.objective_na

    @property
    def effective_pixel_size_um(self) -> float:
        return self.pixel_size_um / self.magnification

    @property
    def sensor_shape(self) -> tuple[int, int]:
        shape = tuple(math.ceil(size / self.effective_pixel_size_um) for size in self.sample_size_um)
        assert all(value > 0 for value in shape), shape
        return shape
