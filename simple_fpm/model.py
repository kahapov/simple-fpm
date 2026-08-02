from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from zernike import RZern

from simple_fpm.config import LEDConfiguration, SimpleFPMConfig


class SimpleFPMicroscope:
    """Minimal Fourier ptychographic intensity forward model."""

    def __init__(self, config: SimpleFPMConfig) -> None:
        assert isinstance(config, SimpleFPMConfig), type(config)
        self.config = config
        self._zernike_basis_cache: dict[tuple, torch.Tensor] = {}
        self._pupil = self._build_objective_pupil_mask()

    @property
    def device(self) -> torch.device:
        return self.config.led_configuration.positions_mm.device

    @property
    def dtype(self) -> torch.dtype:
        return self.config.led_configuration.positions_mm.dtype

    def to(self, *args, **kwargs) -> "SimpleFPMicroscope":
        config = self.config
        return SimpleFPMicroscope(SimpleFPMConfig(
            led_configuration=config.led_configuration.to(*args, **kwargs),
            sample_size_um=config.sample_size_um,
            pixel_size_um=config.pixel_size_um,
            magnification=config.magnification,
            wavelength_um=config.wavelength_um,
            objective_na=config.objective_na,
        ))

    def frequency_step_1_per_um(self) -> torch.Tensor:
        height_um, width_um = self.config.sample_size_um
        return torch.tensor((1 / width_um, 1 / height_um), dtype=self.dtype, device=self.device)

    def required_high_resolution_shape(self) -> tuple[int, int]:
        max_frequency = (
            self.config.objective_na + float(self.config.led_configuration.illumination_na().max().cpu())
        ) / self.config.wavelength_um
        shape_xy = torch.round(2 * max_frequency / self.frequency_step_1_per_um()) * 2
        sensor_h, sensor_w = self.config.sensor_shape
        sensor_xy = torch.tensor((sensor_w, sensor_h), dtype=shape_xy.dtype, device=self.device)
        shape_yx = (torch.ceil(shape_xy / sensor_xy) * sensor_xy).flip(0).to(torch.int64)
        return tuple(int(value) for value in shape_yx.cpu().tolist())

    def _build_objective_pupil_mask(self) -> torch.Tensor:
        height, width = self.config.sensor_shape
        du, dv = self.frequency_step_1_per_um()
        y = torch.arange(height, dtype=self.dtype, device=self.device) - height // 2
        x = torch.arange(width, dtype=self.dtype, device=self.device) - width // 2
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        radius = torch.sqrt((xx * du) ** 2 + (yy * dv) ** 2)
        return (radius < self.config.objective_na / self.config.wavelength_um).to(self.dtype)

    def zernike_phase_pupil(self, weights: torch.Tensor) -> torch.Tensor:
        assert torch.is_tensor(weights), type(weights)
        assert torch.is_floating_point(weights), weights.dtype
        assert weights.dtype == self.dtype, (weights.dtype, self.dtype)
        assert weights.device == self.device, (weights.device, self.device)
        assert weights.ndim == 1 and weights.numel() > 0, weights.shape
        assert bool(torch.all(torch.isfinite(weights)))
        aperture = torch.argwhere(self._pupil)
        assert len(aperture) > 0, self.config
        lower = aperture.min(dim=0).values
        upper = aperture.max(dim=0).values + 1
        y0, x0 = (int(value) for value in lower.cpu().tolist())
        y1, x1 = (int(value) for value in upper.cpu().tolist())
        key = (y1 - y0, x1 - x0, weights.numel(), weights.dtype, weights.device)
        basis = self._zernike_basis_cache.get(key)
        if basis is None:
            radial_order = 0
            while (radial_order + 1) * (radial_order + 2) // 2 < weights.numel():
                radial_order += 1
            zernike = RZern(radial_order)
            xx, yy = np.meshgrid(np.linspace(-1, 1, x1 - x0), np.linspace(-1, 1, y1 - y0), indexing="xy")
            zernike.make_cart_grid(xx, yy, unit_circle=False)
            coefficients = np.zeros(zernike.nk)
            arrays = []
            for index in range(weights.numel()):
                coefficients.fill(0)
                coefficients[index] = 1
                arrays.append(zernike.eval_grid(coefficients, matrix=True))
            basis = torch.as_tensor(np.stack(arrays, axis=-1), dtype=self.dtype, device=self.device)
            self._zernike_basis_cache[key] = basis
        phase = torch.zeros_like(self._pupil)
        phase[y0:y1, x0:x1] = torch.sum(basis * weights, dim=-1)
        return torch.polar(self._pupil, phase * (2 * torch.pi))

    def pupil(self, zernike_weights: torch.Tensor | None = None) -> torch.Tensor:
        return self._pupil if zernike_weights is None else self.zernike_phase_pupil(zernike_weights)

    def dirac_peak_slices(self, sample_shape: tuple[int, int]) -> torch.Tensor:
        assert len(sample_shape) == 2, sample_shape
        sample_h, sample_w = sample_shape
        sensor_h, sensor_w = self.config.sensor_shape
        assert sample_h >= sensor_h and sample_w >= sensor_w, (sample_shape, self.config.sensor_shape)
        shifts_xy = torch.round(
            self.config.led_configuration.wavevectors_1_per_um(wavelength_um=self.config.wavelength_um)
            / self.frequency_step_1_per_um()
        ).to(torch.int64)
        center_yx = torch.tensor((sample_h // 2, sample_w // 2), device=self.device)
        starts = center_yx - torch.tensor((sensor_h // 2, sensor_w // 2), device=self.device) - shifts_xy.flip(1)
        ends = starts + torch.tensor((sensor_h, sensor_w), device=self.device)
        assert bool(torch.all(starts >= 0)), starts.min()
        assert bool(torch.all(ends <= torch.tensor((sample_h, sample_w), device=self.device))), ends.max()
        return torch.stack((starts, ends), dim=-1)

    def forward(self, high_resolution_image: torch.Tensor, zernike_weights: torch.Tensor | None = None) -> torch.Tensor:
        assert torch.is_tensor(high_resolution_image), type(high_resolution_image)
        assert torch.is_floating_point(high_resolution_image), high_resolution_image.dtype
        image = high_resolution_image.squeeze().to(self.device)
        assert image.ndim == 2, high_resolution_image.shape
        assert tuple(image.shape) == self.required_high_resolution_shape(), (image.shape, self.required_high_resolution_shape())
        assert bool(torch.all(torch.isfinite(image)))
        fft = torch.fft.fftshift(torch.fft.fft2(image, norm="forward"))
        sensor_h, sensor_w = self.config.sensor_shape
        starts = self.dirac_peak_slices(tuple(image.shape))[:, :, 0]
        rows = starts[:, 0, None, None] + torch.arange(sensor_h, device=self.device)[None, :, None]
        cols = starts[:, 1, None, None] + torch.arange(sensor_w, device=self.device)[None, None, :]
        crops = fft.reshape(-1).take(rows * image.shape[1] + cols) * self.pupil(zernike_weights)
        field = torch.fft.ifft2(torch.fft.ifftshift(crops, dim=(-2, -1)), norm="forward")
        output = torch.abs(field).square()
        assert output.shape == (len(self.config.led_configuration.positions_mm), sensor_h, sensor_w), output.shape
        assert bool(torch.all(torch.isfinite(output)))
        return output

    __call__ = forward


def resize_intensity_to_sample(
    image: torch.Tensor,
    *,
    sample_shape: tuple[int, int],
    sqrt_input: bool = True,
) -> torch.Tensor:
    assert torch.is_tensor(image), type(image)
    assert torch.is_floating_point(image), image.dtype
    assert len(sample_shape) == 2 and all(isinstance(value, int) and value > 0 for value in sample_shape), sample_shape
    image_2d = image.squeeze()
    assert image_2d.ndim == 2, image.shape
    if sqrt_input:
        image_2d = torch.sqrt(image_2d)
    return F.interpolate(image_2d[None, None], size=sample_shape, mode="bilinear").squeeze(0).squeeze(0)
