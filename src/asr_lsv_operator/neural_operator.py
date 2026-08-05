"""A compact projection-consistent DeepONet research prototype.

This implementation is deliberately small enough for a detailed notebook.
It is not a claim of exact reproduction of Wang et al. (2026).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    """Smooth multilayer perceptron using ``tanh`` activations."""

    def __init__(self, input_dim: int, hidden_dims: Iterable[int], output_dim: int):
        super().__init__()
        dims = [input_dim, *hidden_dims, output_dim]
        layers: list[nn.Module] = []
        for index in range(len(dims) - 1):
            layers.append(nn.Linear(dims[index], dims[index + 1]))
            if index < len(dims) - 2:
                layers.append(nn.Tanh())
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class DeepSetQuoteEncoder(nn.Module):
    """Permutation-invariant encoder for finite bid-ask quote books."""

    def __init__(self, latent_dim: int = 48):
        super().__init__()
        self.phi = MLP(5, (48, 48), latent_dim)
        self.rho = MLP(latent_dim + 2, (64,), latent_dim)

    def forward(self, quotes: torch.Tensor) -> torch.Tensor:
        # quotes: [batch, n_quotes, 5] = T, k, bid, ask, confidence
        features = self.phi(quotes)
        raw_weights = torch.clamp(quotes[..., 4:5], min=1.0e-6)
        weights = raw_weights / raw_weights.sum(dim=1, keepdim=True)
        pooled = (weights * features).sum(dim=1)
        total_confidence = torch.log(raw_weights.sum(dim=1) + 1.0e-6)
        active_count = torch.full_like(total_confidence, float(quotes.shape[1])) / 100.0
        return self.rho(torch.cat([pooled, total_confidence, active_count], dim=-1))


class OperatorHead(nn.Module):
    """One branch-trunk DeepONet output head."""

    def __init__(self, latent_dim: int, basis_dim: int = 32):
        super().__init__()
        self.branch = MLP(latent_dim, (64,), basis_dim)
        self.trunk = MLP(2, (64, 64), basis_dim)
        self.bias = MLP(2, (24,), 1)
        self.scale = float(np.sqrt(basis_dim))

    def forward(self, latent: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        branch = self.branch(latent)  # [B, L]
        trunk = self.trunk(coordinates)  # [B, M, L]
        bias = self.bias(coordinates).squeeze(-1)  # [B, M]
        return torch.einsum("bl,bml->bm", branch, trunk) / self.scale + bias


class ProjectionConsistentDeepONet(nn.Module):
    """Joint operator for ``q``, ``a_D``, ``m`` and ``ell^2``."""

    def __init__(self, latent_dim: int = 48, basis_dim: int = 32):
        super().__init__()
        self.quote_encoder = DeepSetQuoteEncoder(latent_dim=latent_dim)
        self.theta_encoder = MLP(1, (24, 24), latent_dim // 2)
        joint_dim = latent_dim + latent_dim // 2
        self.joint_encoder = MLP(joint_dim, (64,), latent_dim)
        self.q_head = OperatorHead(latent_dim, basis_dim)
        self.a_head = OperatorHead(latent_dim, basis_dim)
        self.m_head = OperatorHead(latent_dim, basis_dim)
        self.ell2_head = OperatorHead(latent_dim, basis_dim)

    @staticmethod
    def _scale_coordinates(coordinates: torch.Tensor) -> torch.Tensor:
        t = coordinates[..., 0:1]
        k = coordinates[..., 1:2]
        t_scaled = 2.0 * (t - 0.10) / (2.00 - 0.10) - 1.0
        k_scaled = k / 0.50
        return torch.cat([t_scaled, k_scaled], dim=-1)

    def forward(
        self,
        quotes: torch.Tensor,
        theta: torch.Tensor,
        coordinates: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if coordinates.ndim == 2:
            coordinates = coordinates.unsqueeze(0).expand(quotes.shape[0], -1, -1)
        quote_state = self.quote_encoder(quotes)
        theta_state = self.theta_encoder(theta)
        latent = self.joint_encoder(torch.cat([quote_state, theta_state], dim=-1))
        scaled = self._scale_coordinates(coordinates)

        raw_q = self.q_head(latent, scaled)
        raw_a = self.a_head(latent, scaled)
        raw_m = self.m_head(latent, scaled)
        raw_ell2 = self.ell2_head(latent, scaled)
        return {
            "q": -3.20 + 0.50 * raw_q,
            "a": 0.0025 + 0.060 * F.softplus(raw_a),
            "m": 0.0025 + 0.050 * F.softplus(raw_m),
            "ell2": 0.050 + 1.500 * F.softplus(raw_ell2),
            "latent": latent,
        }


@dataclass
class LossWeights:
    """Weights for the compact residual-coupled objective."""

    supervised_q: float = 1.0
    supervised_a: float = 1.0
    supervised_m: float = 1.0
    supervised_ell2: float = 1.0
    quote: float = 0.5
    arbitrage: float = 0.5
    dupire: float = 0.25
    projection: float = 0.50


def normalized_black_call_torch(k: torch.Tensor, maturity: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Differentiable forward-normalized Black call price."""
    sqrt_t = torch.sqrt(torch.clamp(maturity, min=1.0e-12))
    total_std = torch.clamp(sigma * sqrt_t, min=1.0e-8)
    d1 = -k / total_std + 0.5 * total_std
    d2 = d1 - total_std
    normal = torch.distributions.Normal(0.0, 1.0)
    return normal.cdf(d1) - torch.exp(k) * normal.cdf(d2)


def outputs_with_derivatives(
    model: ProjectionConsistentDeepONet,
    quotes: torch.Tensor,
    theta: torch.Tensor,
    coordinates: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    """Evaluate fields and automatic derivatives of ``q``."""
    coords = coordinates.detach().clone().requires_grad_(True)
    outputs = model(quotes, theta, coords)
    q = outputs["q"]
    first = torch.autograd.grad(q.sum(), coords, create_graph=True)[0]
    q_t = first[..., 0]
    q_k = first[..., 1]
    second = torch.autograd.grad(q_k.sum(), coords, create_graph=True)[0]
    q_kk = second[..., 1]

    t = coords[..., 0]
    k = coords[..., 1]
    exp_q = torch.exp(q)
    g = (
        (1.0 - 0.5 * k * q_k) ** 2
        + 0.5 * t * exp_q * q_kk
        + 0.25 * t * exp_q * q_k**2
        - (t**2 * exp_q**2 / 16.0) * q_k**2
    )
    calendar = 1.0 + t * q_t
    derivatives = {"q_t": q_t, "q_k": q_k, "q_kk": q_kk, "g": g, "calendar": calendar}
    return outputs, derivatives, coords


def _standardized_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    scale = target.std().detach().clamp(min=1.0e-4)
    return torch.mean(((prediction - target) / scale) ** 2)


def loss_components(
    model: ProjectionConsistentDeepONet,
    quotes: torch.Tensor,
    theta: torch.Tensor,
    coordinates: torch.Tensor,
    targets: dict[str, torch.Tensor],
    quote_indices: torch.Tensor,
    weights: LossWeights | None = None,
    g_min: float = 0.05,
    calendar_min: float = 0.05,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Evaluate the supervised and structural loss components."""
    w = weights or LossWeights()
    outputs, derivatives, _ = outputs_with_derivatives(model, quotes, theta, coordinates)

    q_loss = _standardized_mse(outputs["q"], targets["q"])
    a_loss = _standardized_mse(outputs["a"], targets["a"])
    m_loss = _standardized_mse(outputs["m"], targets["m"])
    ell2_loss = _standardized_mse(outputs["ell2"], targets["ell2"])

    q_quote = outputs["q"][:, quote_indices]
    sigma_quote = torch.exp(0.5 * q_quote)
    quote_t = quotes[..., 0]
    quote_k = quotes[..., 1]
    predicted_price = normalized_black_call_torch(quote_k, quote_t, sigma_quote)
    bid = quotes[..., 2]
    ask = quotes[..., 3]
    distance = F.relu(bid - predicted_price) + F.relu(predicted_price - ask)
    quote_loss = torch.mean(distance**2) / 1.0e-6

    arbitrage_loss = torch.mean(F.relu(g_min - derivatives["g"]) ** 2) + torch.mean(
        F.relu(calendar_min - derivatives["calendar"]) ** 2
    )

    exp_q = torch.exp(outputs["q"])
    dupire_residual = outputs["a"] * derivatives["g"] - exp_q * derivatives["calendar"]
    dupire_scale = outputs["a"].detach().abs() + exp_q.detach().abs() + 1.0e-4
    dupire_loss = torch.mean((dupire_residual / dupire_scale) ** 2)

    projection_residual = outputs["ell2"] * outputs["m"] - outputs["a"]
    projection_loss = torch.mean((projection_residual / (outputs["a"].detach() + 1.0e-4)) ** 2)

    components = {
        "q": q_loss,
        "a": a_loss,
        "m": m_loss,
        "ell2": ell2_loss,
        "quote": quote_loss,
        "arbitrage": arbitrage_loss,
        "dupire": dupire_loss,
        "projection": projection_loss,
    }
    total = (
        w.supervised_q * q_loss
        + w.supervised_a * a_loss
        + w.supervised_m * m_loss
        + w.supervised_ell2 * ell2_loss
        + w.quote * quote_loss
        + w.arbitrage * arbitrage_loss
        + w.dupire * dupire_loss
        + w.projection * projection_loss
    )
    return total, components


def train_operator(
    model: ProjectionConsistentDeepONet,
    quotes: torch.Tensor,
    theta: torch.Tensor,
    coordinates: torch.Tensor,
    targets: dict[str, torch.Tensor],
    quote_indices: torch.Tensor,
    epochs: int = 60,
    batch_size: int = 8,
    learning_rate: float = 2.0e-3,
    seed: int = 20260805,
    verbose_every: int = 10,
) -> list[dict[str, float]]:
    """Train the compact operator on market-state batches."""
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    n_states = quotes.shape[0]
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        permutation = torch.randperm(n_states, device=quotes.device)
        running: dict[str, float] = {name: 0.0 for name in ["total", "q", "a", "m", "ell2", "quote", "arbitrage", "dupire", "projection"]}
        batches = 0
        for start in range(0, n_states, batch_size):
            index = permutation[start : start + batch_size]
            batch_targets = {name: value[index] for name, value in targets.items()}
            optimizer.zero_grad(set_to_none=True)
            total, parts = loss_components(
                model,
                quotes[index],
                theta[index],
                coordinates[index],
                batch_targets,
                quote_indices,
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running["total"] += float(total.detach())
            for name, value in parts.items():
                running[name] += float(value.detach())
            batches += 1

        record = {"epoch": float(epoch)}
        record.update({name: value / max(batches, 1) for name, value in running.items()})
        history.append(record)
        if verbose_every and (epoch == 1 or epoch % verbose_every == 0 or epoch == epochs):
            print(
                f"epoch={epoch:03d} total={record['total']:.4f} "
                f"q={record['q']:.3f} a={record['a']:.3f} "
                f"dup={record['dupire']:.3e} proj={record['projection']:.3e}"
            )
    return history
