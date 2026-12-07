"""Offline advantage estimates and normalized policy likelihood weights."""
from collections.abc import Mapping
from contextlib import nullcontext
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
    mixture_alpha: float = 1.
    warmup_steps: int = 0
    transition_steps: int = 0
    diagnose_uniform_weights: bool = False

    def __post_init__(self):
        if type(self.mixture_alpha) not in (float, int) or not 0 <= self.mixture_alpha <= 1:
            raise ValueError("advantage_weighting.mixture_alpha must be finite in [0,1]")
        if type(self.diagnose_uniform_weights) is not bool:
            raise ValueError("advantage_weighting.diagnose_uniform_weights must be boolean")
        for name in ("warmup_steps", "transition_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"advantage_weighting.{name} must be a nonnegative integer")
        if (isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float))
                or not math.isfinite(self.temperature) or self.temperature <= 0):
            raise ValueError("advantage_weighting.temperature must be finite and positive")
        if type(self.policy_samples) is not int or self.policy_samples < 1:
            raise ValueError("advantage_weighting.policy_samples must be a positive integer")
        if self.weighting not in ("wis", "iwis"):
            raise ValueError("advantage_weighting.weighting must be wis or iwis")
        if type(self.normalize_advantage) is not bool:
            raise ValueError("advantage_weighting.normalize_advantage must be boolean")

    def alpha_for_update(self, completed_steps):
        if completed_steps < self.warmup_steps:
            return 0.
        if self.transition_steps == 0:
            return self.mixture_alpha
        ramp_step = completed_steps - self.warmup_steps + 1
        return self.mixture_alpha * min(ramp_step / self.transition_steps, 1.)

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


def _policy_state(model, fb_states, actor_states):
    if getattr(model, "actor_fusion", None) is None:
        return fb_states.detach()
    if actor_states is None:
        raise ValueError("Separate fusion requires Actor embeddings for advantage weighting")
    return actor_states


@torch.no_grad()
def estimate_advantage(model, states, z, actions, policy_samples, *, actor_states=None):
    """Score recorded actions and an independent policy sample for each row."""
    policy_actions = model.actor.sample_n(_policy_state(model, states, actor_states), z, policy_samples)
    batch, samples, action_dim = policy_actions.shape
    repeated_z = z.repeat_interleave(samples, dim=0)
    forward = model.forward_encoded(states.repeat_interleave(samples, dim=0),
                                    policy_actions.reshape(batch * samples, action_dim), repeated_z)
    q_policy = q_values(forward, repeated_z).reshape(batch, samples).mean(dim=1)
    q_demo = q_values(model.forward_encoded(states, actions, z), z)
    return q_demo, q_policy, policy_actions


def weight_statistics(weights):
    ess = weights.square().sum().reciprocal()
    return {"weight_min": weights.min(), "weight_max": weights.max(),
            "weight_entropy": torch.special.entr(weights).sum(),
            "effective_sample_size": ess, "effective_sample_fraction": ess / len(weights)}


def weighted_actor_loss(model, states, z, actions, config, *, actor_states=None, completed_steps=0, diagnostics=False):
    """states are FB embeddings. Only the optional policy embedding retains its gradient."""
    states, z = states.detach(), z.detach()
    policy_state = _policy_state(model, states, actor_states)
    actions = torch.as_tensor(actions, device=states.device, dtype=states.dtype).detach()
    validate_normalized_actions(actions)
    if len(states) < 2:
        raise ValueError("Actor weighting requires at least two transitions")
    actions = actions.clamp(-1, 1)
    alpha = config.alpha_for_update(completed_steps)
    log_prob = model.actor.log_prob(policy_state, z, actions)
    if alpha == 0 or diagnostics:
        uniform_loss = -log_prob.double().mean()
    metrics = {}
    if diagnostics:
        metrics.update({"aw/mixture_alpha": log_prob.new_tensor(alpha), "aw/uniform_loss": uniform_loss.detach()})
    policy_actions = None
    weights = None
    if alpha > 0 or (diagnostics and config.diagnose_uniform_weights):
        devices = [states.device] if states.is_cuda else []
        # Optional diagnostic Monte Carlo draws must not change subsequent training draws.
        with torch.random.fork_rng(devices=devices) if alpha == 0 else nullcontext():
            q_demo, q_policy, policy_actions = estimate_advantage(model, states, z, actions, config.policy_samples,
                                                                 actor_states=policy_state)
        advantage = q_demo.double() - q_policy.double()
        weights = advantage_weights(advantage, config)
        original_stats = weight_statistics(weights)
        metrics.update({"aw/" + key: value for key, value in original_stats.items()})
        if diagnostics:
            metrics["aw/original_loss"] = -(weights * log_prob.detach()).sum()
        metrics.update({
            "aw/q_demo_mean": q_demo.double().mean(), "aw/q_policy_mean": q_policy.double().mean(),
            "aw/advantage_mean": advantage.mean(), "aw/advantage_std": advantage.std(correction=0),
            "aw/advantage_min": advantage.min(), "aw/advantage_max": advantage.max(),
            "aw/advantage_positive_fraction": (advantage > 0).float().mean(),
        })
    if alpha == 0:
        final = torch.full_like(log_prob, 1 / len(states), dtype=torch.float64)
        loss = uniform_loss
    else:
        final = weights if alpha == 1 else (1 - alpha) / len(states) + alpha * weights
        loss = -(final * log_prob).sum()
    with torch.no_grad():
        if diagnostics:
            final_stats = original_stats if alpha == 1 else weight_statistics(final)
            metrics.update({"aw/final_" + key: value for key, value in final_stats.items()})
        metrics.update({"aw/log_prob_mean": log_prob.mean(), "aw/actor_loss": loss.detach(),
                        "aw/action_mse": (model.actor.mean(policy_state, z) - actions).square().mean()})
    return loss, policy_actions, metrics
