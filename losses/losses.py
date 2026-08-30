"""Training losses for baseline uncertainty heads."""
import torch


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, q: float) -> torch.Tensor:
    """Quantile (pinball) loss at level q."""
    diff = target - pred
    return torch.max(q * diff, (q - 1) * diff).mean()


def gaussian_nll_loss(mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL (Nix & Weigend, 1994)."""
    return (0.5 * log_var + 0.5 * (target - mean) ** 2 / log_var.exp()).mean()
