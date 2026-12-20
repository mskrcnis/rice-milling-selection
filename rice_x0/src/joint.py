"""Low-rank Gaussian recovery model and historical episode losses."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

LOG2PI = math.log(2 * math.pi)


def logit_recovery(h: torch.Tensor) -> torch.Tensor:
    return torch.logit((h / 100).clamp(1e-4, 1 - 1e-4))


@dataclass
class GaussianState:
    mean: torch.Tensor
    factor: torch.Tensor
    variance: torch.Tensor
    mask: torch.Tensor

    def covariance(self) -> torch.Tensor:
        return self.factor @ self.factor.transpose(-1, -2) + torch.diag_embed(self.variance)


def gaussian_nll(state: GaussianState, z: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Total negative log likelihood per trial, using the determinant lemma."""
    dtype = torch.float64
    weight = observed.to(dtype)
    v = state.factor.to(dtype) * weight.unsqueeze(-1)
    inv_d = weight / state.variance.to(dtype).clamp_min(1e-8)
    residual = (z.to(dtype) - state.mean.to(dtype)) * weight
    gram = torch.einsum('bnr,bn,bns->brs', v, inv_d, v)
    eye = torch.eye(v.shape[-1], dtype=dtype, device=v.device)
    chol = torch.linalg.cholesky(gram + eye)
    rhs = torch.einsum('bnr,bn->br', v, inv_d * residual)
    solution = torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
    quad = (residual.square() * inv_d).sum(-1) - (rhs * solution).sum(-1)
    determinant = (torch.log(state.variance.to(dtype).clamp_min(1e-8)) * weight).sum(-1)
    determinant = determinant + 2 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
    return 0.5 * (quad + determinant + weight.sum(-1) * LOG2PI)


def condition(state: GaussianState, z: torch.Tensor, observed: torch.Tensor) -> GaussianState:
    """Exact latent-posterior conditioning; residual noise of U stays independent.

    The returned law is intended for unobserved rows. Observed rows must be
    inserted at their measured values when simulating shortlist utilities.
    """
    if not torch.any(observed):
        return state
    v = state.factor.double()
    inverse = observed.double() / state.variance.double().clamp_min(1e-8)
    eye = torch.eye(v.shape[-1], dtype=v.dtype, device=v.device)
    precision = eye + torch.einsum('bnr,bn,bns->brs', v, inverse, v)
    chol = torch.linalg.cholesky(precision)
    rhs = torch.einsum('bnr,bn->br', v, inverse * (z.double() - state.mean.double()))
    latent_mean = torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
    latent_covariance = torch.cholesky_inverse(chol)
    latent_chol = torch.linalg.cholesky(latent_covariance)
    return GaussianState(
        state.mean.double() + torch.einsum('bnr,br->bn', v, latent_mean),
        v @ latent_chol,
        state.variance.double(),
        state.mask,
    )


def sample(state: GaussianState, draws: int, generator=None, noise=None) -> torch.Tensor:
    """Draw complete scenarios; optional paired base noise has stable row order."""
    b, n, r = state.factor.shape
    if noise is None:
        latent = torch.randn(b, draws, r, dtype=state.mean.dtype, device=state.mean.device, generator=generator)
        residual = torch.randn(b, draws, n, dtype=state.mean.dtype, device=state.mean.device, generator=generator)
    else:
        latent, residual = noise
        latent = latent.to(state.mean)
        residual = residual.to(state.mean)
    return state.mean[:, None, :] + torch.einsum('bnr,bdr->bdn', state.factor, latent) + state.variance.sqrt()[:, None, :] * residual


class JointRecovery(nn.Module):
    """Rank-two set encoder; uncentered loadings plus an explicit trial intercept."""
    def __init__(self, input_dim, config):
        super().__init__()
        assert input_dim == 2
        self.config = dict(config)
        width, self.rank = 32, 2
        self.encoder = nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(), nn.Dropout(.1), nn.Linear(width, width), nn.SiLU())
        self.output = nn.Linear(2 * width, 2 + self.rank)
        self.common = nn.Linear(width, 1)
        # Retained for exact archived parameter registration; inactive in these variants.
        self.linear_scale = nn.Parameter(torch.full((self.rank,), -2.0))
        self.output.bias.data[0] = 1.2
        self.output.bias.data[1] = -2.0
        self.output.weight.data[2:] *= .1
        self.common.bias.data.fill_(-2.0)

    def forward(self, x, mask):
        h = self.encoder(x)
        denominator = mask.sum(-1, keepdim=True).clamp_min(1).to(x.dtype)
        pooled = (h * mask[..., None]).sum(1) / denominator
        inputs = torch.cat((h, pooled[:, None, :].expand(-1, x.shape[1], -1)), -1)
        out = self.output(inputs)
        mu, s = out[..., 0], F.softplus(out[..., 1]) + .02
        a = out[..., 2:] * mask[..., None]
        tau = F.softplus(self.common(pooled)) + .001
        common = tau[:, None, :].expand(-1, x.shape[1], -1) * mask[..., None]
        return GaussianState(mu, torch.cat((common, a), -1), s.square() + 1e-6, mask)



def topk_sum(values: torch.Tensor, mask: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Variable-k sums for [batch, draws, entries] tensors."""
    ranked = values.masked_fill(~mask[:, None, :], -torch.inf).sort(dim=-1, descending=True, stable=True).values
    keep = torch.arange(values.shape[-1], device=values.device)[None, None, :] < k[:, None, None]
    return torch.where(keep, ranked, torch.zeros_like(ranked)).sum(-1)


def cutoff(values: torch.Tensor, selected: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    ranked = values.masked_fill(~selected[:, None, :], -torch.inf).sort(dim=-1, descending=True, stable=True).values
    kth = ranked.gather(-1, (k - 1)[:, None, None].expand(-1, values.shape[1], 1)).squeeze(-1)
    return torch.where(selected.sum(-1)[:, None] >= k[:, None], kth, torch.zeros_like(kth))


def episode_loss(model: JointRecovery, x: torch.Tensor, mask: torch.Tensor, h: torch.Tensor, yield_values: torch.Tensor, draws=16) -> tuple[torch.Tensor, dict]:
    """Equal-trial likelihood and normalized-gain supervision at the 25% budget."""
    state = model(x, mask)
    n = mask.sum(-1)
    k, budget = (n + 9) // 10, torch.maximum((n + 3) // 4, (n + 9) // 10)
    first_count = (budget + 1) // 2
    order = yield_values.masked_fill(~mask, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    positions = torch.empty_like(order).scatter_(1, order, torch.arange(x.shape[1], device=x.device)[None, :].expand_as(order))
    first = (positions < first_count[:, None]) & mask
    z = logit_recovery(h)
    joint = gaussian_nll(state, z, mask) / n
    hidden_n = (n - first_count).clamp_min(1)
    conditional = (gaussian_nll(state, z, mask) - gaussian_nll(state, z, first)) / hidden_n
    posterior = condition(state, z, first)
    simulated_h = 100 * torch.sigmoid(sample(posterior, draws))
    simulated_h = torch.where(first[:, None, :], h[:, None, :].double(), simulated_h)
    # Scaling all yields within a trial leaves normalized values unchanged.
    y = yield_values.double() / ((yield_values.double() * mask).sum(-1) / n)[:, None]
    simulated_index = simulated_h * y[:, None, :] / 100
    true_index = (h.double() * y / 100).detach()
    denominator = topk_sum(simulated_index, mask, k)
    true_denominator = topk_sum(true_index[:, None, :], mask, k).squeeze(1).detach()
    prefix_count = first_count + (budget - first_count) // 2
    prefix = (positions < prefix_count[:, None]) & mask
    prefix_losses, active_prefixes = [], []
    positives, gains_count, zero_errors = 0., 0., 0.
    for s_mask, active in [(first, torch.ones_like(n, dtype=torch.bool)), (prefix, prefix_count > first_count)]:
        remaining = mask & ~s_mask
        threshold = cutoff(simulated_index, s_mask, k)
        prediction = torch.where(denominator[:, :, None] > 0, (simulated_index - threshold[:, :, None]).relu() / denominator[:, :, None].clamp_min(1e-12), 0.).mean(1)
        truth_cutoff = cutoff(true_index[:, None, :], s_mask, k).squeeze(1).detach()
        target = ((true_index - truth_cutoff[:, None]).relu() / true_denominator[:, None].clamp_min(1e-12)).detach()
        per_entry = F.smooth_l1_loss(k[:, None] * prediction, k[:, None] * target, reduction='none')
        prefix_losses.append((per_entry * remaining).sum(-1) / remaining.sum(-1).clamp_min(1))
        active_prefixes.append(active)
        valid = remaining & active[:, None]
        positives += ((target > 0) & valid).sum().detach()
        gains_count += valid.sum().detach()
        zero_errors += (F.smooth_l1_loss(torch.zeros_like(target), k[:, None] * target, reduction='none') * valid).sum().detach()
    active = torch.stack(active_prefixes)
    gain = (torch.stack(prefix_losses) * active).sum(0) / active.sum(0).clamp_min(1)
    lambda_c = float(model.config.get('lambda_c', 1.))
    lambda_g = float(model.config.get('lambda_g', 1.))
    total = (joint + lambda_c * conditional + lambda_g * gain).mean()
    return total, {'joint': float(joint.mean().detach()), 'conditional': float(conditional.mean().detach()), 'gain': float(gain.mean().detach()), 'positive_gain_prevalence': float(positives / max(float(gains_count), 1)), 'zero_gain_smooth_l1': float(zero_errors / max(float(gains_count), 1)), 'zero_draw_denominators': int((denominator <= 0).sum().detach())}


class GlobalCentering(JointRecovery):
    """The prior global gate with slope fixed to zero, now on two X0 inputs."""
    def __init__(self, input_dim, config):
        super().__init__(input_dim, {**config, "covariance": "uncentered"})
        self.gate_b = torch.nn.Parameter(torch.zeros(()))
        self.gate_w = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, x, mask):
        state = super().forward(x, mask)
        factors = state.factor[..., 1:]
        mean = (factors * mask[..., None]).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)[..., None]
        adjusted = (factors - torch.sigmoid(self.gate_b) * mean) * mask[..., None]
        return GaussianState(state.mean, torch.cat((state.factor[..., :1], adjusted), -1), state.variance, mask)


class FixedHalf(GlobalCentering):
    """Fixed alpha=0.5 with both zero gates frozen."""
    def __init__(self, input_dim, config):
        super().__init__(input_dim, config)
        self.gate_b.requires_grad_(False)
        self.gate_w.requires_grad_(False)


def make_joint(method, config):
    classes = {"Uncentered": JointRecovery, "Global": GlobalCentering, "Fixed-half": FixedHalf}
    return classes[method](2, config)
