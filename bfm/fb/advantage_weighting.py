"""Offline advantage estimates and normalized policy likelihood weights."""
from collections.abc import Mapping
from dataclasses import dataclass
import math

import torch

from .losses import q_values
from .networks import validate_normalized_actions


@dataclass(frozen=True)
class AdvantageWeightingConfig:
    temperature: float = 1.
    policy_samples: int = 8
    weighting: str = "iwis"
    normalize_advantage: bool = False

    def __post_init__(self):
        if (isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float))
                or not math.isfinite(self.temperature) or self.temperature <= 0):
            raise ValueError("advantage_weighting.temperature must be finite and positive")
        if type(self.policy_samples) is not int or self.policy_samples < 1:
            raise ValueError("advantage_weighting.policy_samples must be a positive integer")
        if self.weighting not in ("wis", "iwis"):
            raise ValueError("advantage_weighting.weighting must be wis or iwis")
        if type(self.normalize_advantage) is not bool:
            raise ValueError("advantage_weighting.normalize_advantage must be boolean")

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError("train.advantage_weighting must be a mapping")
        unknown = value.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"Unknown advantage_weighting options: {sorted(unknown)}")
        return cls(**value)


@torch.no_grad()
def advantage_weights(advantage, config):
    """Normalized WIS or IWIS over a single batch of advantages."""
    if advantage.ndim != 1 or len(advantage) < 2 or not torch.isfinite(advantage).all():
        raise ValueError("Advantage weights require a finite vector of at least two transitions")
    values = advantage.double()
    if config.normalize_advantage:
        # Rescaling first prevents overflow in mean/std at extreme magnitudes.
        scale = values.abs().max().clamp_min(1.)
        values = values / scale
        values = (values - values.mean()) / (values.std(correction=0) + 1e-8 / scale)
    centered = values - values.max()
    # Keep the maximum exactly zero even when 1 / temperature overflows.
    logits = torch.where(centered == 0, 0., centered / config.temperature)
    if config.weighting == "iwis":
        # O(N) leave-one-out logsumexp. Subtracting a softmax weight from one
        # would lose all the remaining mass when a sample nearly dominates.
        sentinel = logits.new_full((1,), -torch.inf)
        before = torch.cat((sentinel, logits.logcumsumexp(0)[:-1]))
        after = torch.cat((logits.flip(0).logcumsumexp(0).flip(0)[1:], sentinel))
        logits = logits - torch.logaddexp(before, after)
        # If even float64 cannot represent the dominant log-odds, its limit
        # is unit weight. Only a unique maximum can have infinite log-odds.
        dominant = torch.isposinf(logits)
        logits = torch.where(dominant.any(), torch.where(dominant, 0., -torch.inf), logits)
    dtype = torch.float64 if advantage.dtype == torch.float64 else torch.float32
    return logits.softmax(dim=0).to(dtype)


@torch.no_grad()
def estimate_advantage(model, states, z, actions, policy_samples):
    """Score recorded actions and an independent policy sample for each row."""
    policy_actions = model.actor.sample_n(states, z, policy_samples)
    batch, samples, action_dim = policy_actions.shape
    repeated_z = z.repeat_interleave(samples, dim=0)
    forward = model.forward_encoded(states.repeat_interleave(samples, dim=0),
                                    policy_actions.reshape(batch * samples, action_dim), repeated_z)
    q_policy = q_values(forward, repeated_z).reshape(batch, samples).mean(dim=1)
    q_demo = q_values(model.forward_encoded(states, actions, z), z)
    return q_demo, q_policy, policy_actions


def weighted_actor_loss(model, states, z, actions, config):
    """Differentiate only the recorded-action log likelihood of the actor."""
    states, z = states.detach(), z.detach()
    actions = torch.as_tensor(actions, device=states.device, dtype=states.dtype).detach()
    validate_normalized_actions(actions)
    actions = actions.clamp(-1, 1)
    q_demo, q_policy, policy_actions = estimate_advantage(model, states, z, actions, config.policy_samples)
    advantage = q_demo.double() - q_policy.double()
    weights = advantage_weights(advantage, config)
    log_prob = model.actor.log_prob(states, z, actions)
    loss = -(weights * log_prob).sum()
    with torch.no_grad():
        ess = weights.square().sum().reciprocal()
        metrics = {
            "aw/q_demo_mean": q_demo.double().mean(),
            "aw/q_policy_mean": q_policy.double().mean(),
            "aw/advantage_mean": advantage.mean(),
            "aw/advantage_std": advantage.std(correction=0),
            "aw/advantage_min": advantage.min(),
            "aw/advantage_max": advantage.max(),
            "aw/advantage_positive_fraction": (advantage > 0).float().mean(),
            "aw/weight_min": weights.min(),
            "aw/weight_max": weights.max(),
            "aw/weight_entropy": torch.special.entr(weights).sum(),
            "aw/effective_sample_size": ess,
            "aw/effective_sample_fraction": ess / len(weights),
            "aw/log_prob_mean": log_prob.mean(),
            "aw/actor_loss": loss.detach(),
            "aw/action_mse": (model.actor.mean(states, z) - actions).square().mean(),
        }
    return loss, policy_actions, metrics
