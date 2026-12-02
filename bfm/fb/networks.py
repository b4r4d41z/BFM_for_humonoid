"""Small MLP heads and normalized action policies."""
import math

import torch
from torch import nn


def mlp(input_dim, output_dim, hidden_dim, hidden_layers):
    layers = []
    for i in range(hidden_layers):
        layers += [nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh()]
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


def validate_policy_distribution(distribution, std):
    if distribution not in ("legacy", "censored_gaussian"):
        raise ValueError("policy_distribution must be legacy or censored_gaussian")
    if distribution == "censored_gaussian":
        # A rail opposed to the location can have a likelihood gradient
        # of order 2 / std**2. Keep it representable in the FP32 MLP.
        minimum = math.sqrt(4.0 / torch.finfo(torch.float32).max)
        if (isinstance(std, bool) or not isinstance(std, (int, float))
                or not math.isfinite(std) or std < minimum):
            raise ValueError(f"censored_gaussian actor_std must be finite and >= {minimum:.3g} for FP32 gradients")


def validate_normalized_actions(actions):
    # Match the replay contract's tolerance. The censored policy snaps only
    # overshoots, leaving representable interior actions as density events.
    if not torch.isfinite(actions).all() or (actions.abs() > 1.00001).any():
        raise ValueError("Replay actions must be finite in [-1,1]")


class LatentActor(nn.Module):
    def __init__(self, state_dim, action_dim, latent_dim, hidden_dim, hidden_layers, *,
                 policy_distribution="legacy", actor_std=0.2, noise_clip=0.3):
        super().__init__()
        validate_policy_distribution(policy_distribution, actor_std)
        self.net = mlp(state_dim + latent_dim, action_dim, hidden_dim, hidden_layers)
        self.policy_distribution = policy_distribution
        self.std = actor_std
        self.noise_clip = noise_clip

    def mean(self, states, z):
        """Deterministic network output (the uncensored Gaussian location)."""
        return self.net(torch.cat((states, z), -1)).tanh()

    def _draw(self, mean, std, noise_clip):
        if std == 0:
            return mean
        if self.policy_distribution == "censored_gaussian":
            # The noise itself is unbounded. All out-of-range samples land
            # at the exact boundary masses used by log_prob.
            noise = torch.randn_like(mean, dtype=torch.float64)
            return (mean + noise * std).clamp(-1, 1).to(mean.dtype)
        noise = (torch.randn_like(mean) * std).clamp(-noise_clip, noise_clip)
        raw = mean + noise
        # Original TD3-style clipped noise and straight-through action bounds.
        return raw + (raw.clamp(-1 + 1e-6, 1 - 1e-6) - raw).detach()

    def forward(self, states, z, *, std=0., noise_clip=0.3):
        return self._draw(self.mean(states, z), std, noise_clip)

    def sample(self, states, z):
        return self(states, z, std=self.std, noise_clip=self.noise_clip)

    def sample_n(self, states, z, num_samples):
        """Draw independent actions with shape [batch, num_samples, action_dim]."""
        if type(num_samples) is not int or num_samples < 1:
            raise ValueError("Policy sample count must be a positive integer")
        mean = self.mean(states, z).unsqueeze(1).expand(-1, num_samples, -1)
        return self._draw(mean, self.std, self.noise_clip)

    def log_prob(self, states, z, actions):
        if self.policy_distribution != "censored_gaussian":
            raise ValueError("Action likelihood requires a censored_gaussian policy")
        mean = self.mean(states, z).double()
        if actions.shape != mean.shape:
            raise ValueError("Action likelihood needs one normalized action per state")
        validate_normalized_actions(actions)
        actions = actions.to(mean).clamp(-1, 1)
        lower = actions == -1
        upper = actions == 1
        boundary = lower | upper
        # For either endpoint the selected log-CDF argument is nonpositive.
        # log Phi(x) = log(erfcx(-x/sqrt(2))) - x^2/2 - log(2) in this region.
        # Evaluating this form retains the tail gradient for large negative x.
        boundary_distance = torch.where(lower, mean + 1, 1 - mean)
        standardized = torch.where(boundary, boundary_distance, actions - mean) / self.std
        tail_argument = torch.where(boundary, standardized, 0.) / math.sqrt(2)
        correction = torch.where(boundary, torch.special.erfcx(tail_argument).log() - math.log(2),
                                 -math.log(self.std) - 0.5 * math.log(2 * math.pi))
        return (correction - 0.5 * standardized.square()).sum(dim=-1)
