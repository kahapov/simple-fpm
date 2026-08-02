import numpy as np
import torch


class ZernikeWeightsGenerator:
    def __init__(self, coefficient_norm: float = 0.1, number_of_polynoms: int = 25) -> None:
        assert coefficient_norm > 0, coefficient_norm
        assert isinstance(number_of_polynoms, int) and number_of_polynoms >= 3, number_of_polynoms
        self.coefficient_norm = coefficient_norm
        self.number_of_polynoms = number_of_polynoms
        self.zernike_phase_dist = torch.distributions.Normal(0, torch.pi)

    def sample(self) -> torch.Tensor:
        coefficients = self.zernike_phase_dist.sample((self.number_of_polynoms,))
        coefficients[:3] = 0  # Ignore piston and tilts.
        damping_polynomial = np.array(
            [-4.681261329652683e-05, 0.0024395256306931675, -0.04111401361047835, 0.2304363508607932]
        )
        weights = torch.zeros(self.number_of_polynoms, dtype=torch.float32)
        damping = torch.as_tensor(np.polyval(damping_polynomial, np.arange(1, self.number_of_polynoms)))
        weights[1:] = damping * coefficients[1:]
        return self.scale_weights(weights, self.coefficient_norm)

    @staticmethod
    def scale_weights(zernike_weights: torch.Tensor, coefficient_norm: float) -> torch.Tensor:
        assert coefficient_norm > 0, coefficient_norm
        weights = torch.as_tensor(zernike_weights).clone()
        assert torch.is_floating_point(weights), weights.dtype
        assert weights.ndim in (1, 2), weights.shape
        norms = weights.norm(dim=-1, keepdim=True)
        assert bool(torch.all(norms > 0)), norms
        return weights / norms * coefficient_norm
