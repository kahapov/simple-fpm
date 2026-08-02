import torch
from torch import nn


def _shot_noise_ste(image: torch.Tensor, photon_count: float) -> torch.Tensor:
    assert photon_count > 0, photon_count
    sampled = torch.poisson(image * photon_count) / photon_count
    return image + (sampled - image).detach()


def _quantization_noise_ste(image: torch.Tensor, nbits: int) -> torch.Tensor:
    assert isinstance(nbits, int) and nbits > 0, nbits
    quantized = torch.round(image * (2**nbits - 1)) / (2**nbits - 1)
    return image + (quantized - image).detach()


def simple_noise(
    intensity: torch.Tensor,
    exposure_scale: float | torch.Tensor = 1.0,
    shot_noise_P: float | None = None,
    *,
    nbits: int = 12,
) -> torch.Tensor:
    return SimpleNoiseLayer(nbits, exposure_scale, shot_noise_P)(intensity)


class SimpleNoiseLayer(nn.Module):
    def __init__(
        self,
        nbits: int = 12,
        exposure_scale: float | torch.Tensor = 1.0,
        shot_noise_P: float | None = None,
    ) -> None:
        super().__init__()
        assert isinstance(nbits, int) and nbits > 0, nbits
        assert isinstance(exposure_scale, (int, float)) or torch.is_tensor(exposure_scale), type(exposure_scale)
        self.nbits = nbits
        self.exposure_scale = exposure_scale
        self.shot_noise_P = float(2**nbits - 1 if shot_noise_P is None else shot_noise_P)
        assert self.shot_noise_P > 0, self.shot_noise_P

    def forward(
        self,
        intensity: torch.Tensor,
        exposure_scale: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert torch.is_tensor(intensity), type(intensity)
        assert torch.is_floating_point(intensity), intensity.dtype
        assert bool(torch.all(torch.isfinite(intensity)))
        assert bool(torch.all(intensity >= 0)), intensity.min()
        scale = self.exposure_scale if exposure_scale is None else exposure_scale
        scale = torch.as_tensor(scale, dtype=intensity.dtype, device=intensity.device)
        assert bool(torch.all(torch.isfinite(scale))) and bool(torch.all(scale > 0)), scale
        while scale.ndim < intensity.ndim - 1:
            scale = scale[..., None]
        exposed = intensity * scale
        noisy = _shot_noise_ste(exposed, self.shot_noise_P)
        noisy = _quantization_noise_ste(noisy, self.nbits)
        return torch.clamp(noisy / scale, 0, 1)
