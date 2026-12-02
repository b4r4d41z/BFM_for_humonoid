import copy
from dataclasses import dataclass, field
import math

import torch
from torch import nn

from .advantage_weighting import AdvantageWeightingConfig, weighted_actor_loss
from .model import FBModel, ModelConfig
from .networks import validate_normalized_actions
from .losses import actor_loss, fb_loss
from .latent_sampler import LatentSampler, LatentSamplingConfig


@dataclass
class TrainConfig:
    discount: float = 0.99
    tau: float = 0.01
    learning_rate_fb: float = 1e-4
    learning_rate_actor: float = 1e-4
    orthonormalization_coefficient: float = 1.0
    gradient_clip_norm: float = 10.0
    fb_pessimism: float = 0.0
    latent_sampling: LatentSamplingConfig = field(default_factory=LatentSamplingConfig)
    actor_objective: str = "fb"
    advantage_weighting: AdvantageWeightingConfig = field(default_factory=AdvantageWeightingConfig)

    def __post_init__(self):
        self.latent_sampling = LatentSamplingConfig.parse(self.latent_sampling)
        self.advantage_weighting = AdvantageWeightingConfig.parse(self.advantage_weighting)
        if self.actor_objective not in ("fb", "advantage_weighted"):
            raise ValueError("actor_objective must be fb or advantage_weighted")
        nonnumeric = {"latent_sampling", "actor_objective", "advantage_weighting"}
        if not all(math.isfinite(value) for key, value in vars(self).items() if key not in nonnumeric):
            raise ValueError("Training configuration must be finite")
        if not 0 <= self.discount < 1 or not 0 <= self.tau <= 1:
            raise ValueError("discount in [0,1), tau in [0,1] required")
        if self.learning_rate_fb <= 0 or self.learning_rate_actor <= 0 or self.orthonormalization_coefficient < 0 or self.gradient_clip_norm < 0:
            raise ValueError("Invalid optimizer/orthogonality configuration")

    def validate_model(self, model_config):
        if model_config.num_forward_networks == 1 and self.fb_pessimism != 0:
            raise ValueError("Single Forward Network requires fb_pessimism=0")
        if self.actor_objective == "advantage_weighted" and model_config.policy_distribution != "censored_gaussian":
            raise ValueError("advantage_weighted actor objective requires policy_distribution=censored_gaussian")


def checked_step(loss, optimizer, parameters, clip):
    params = list(parameters)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite FB/actor loss: {loss.detach()}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(params, clip if clip > 0 else float("inf"), error_if_nonfinite=True)
    optimizer.step()
    return norm


class FBAgent:
    def __init__(self, model_cfg: ModelConfig, train_cfg: TrainConfig, device="cpu", *, initialize_pretrained=True):
        train_cfg.validate_model(model_cfg)
        self.model = FBModel(model_cfg, initialize_pretrained=initialize_pretrained).to(device)
        self.cfg = train_cfg
        self.latent_sampler = LatentSampler(self.model, train_cfg.latent_sampling)
        self.target_F = copy.deepcopy(self.model.forwards).requires_grad_(False).eval()
        self.target_B = copy.deepcopy(self.model.backward).requires_grad_(False).eval()
        self.fb_parameters = list(self.model.forwards.parameters()) + list(self.model.backward.parameters())
        self.target_fusion = None
        if self.model.observation_encoder is not None:
            self.target_fusion = copy.deepcopy(self.model.observation_encoder.fusion).requires_grad_(False).eval()
            self.fb_parameters += list(self.model.observation_encoder.fusion.parameters())
        self.fb_optimizer = torch.optim.Adam(self.fb_parameters, lr=train_cfg.learning_rate_fb)
        self.actor_optimizer = torch.optim.Adam(self.model.actor.parameters(), lr=train_cfg.learning_rate_actor)
        self.step = 0

    @torch.no_grad()
    def soft_update(self):
        pairs = [(self.model.forwards, self.target_F), (self.model.backward, self.target_B)]
        if self.target_fusion is not None:
            pairs.append((self.model.observation_encoder.fusion, self.target_fusion))
        for online, target in pairs:
            for p, t in zip(online.parameters(), target.parameters()):
                t.lerp_(p, self.cfg.tau)

    def update_actor(self, states, z, *, encoded=False, recorded_actions=None):
        self.fb_optimizer.zero_grad(set_to_none=True)
        if self.cfg.actor_objective == "advantage_weighted":
            if recorded_actions is None:
                raise ValueError("Advantage-weighted actor updates require recorded actions")
            with torch.no_grad():
                states = states if encoded else self.model._states(states)
            loss, actions, extras = weighted_actor_loss(
                self.model, states, z, recorded_actions, self.cfg.advantage_weighting
            )
            norm = checked_step(loss, self.actor_optimizer, self.model.actor.parameters(), self.cfg.gradient_clip_norm)
        else:
            extras = {}
            for p in self.fb_parameters:
                p.requires_grad_(False)
            try:
                actor = self.model.act_encoded if encoded else self.model.act
                forward = self.model.forward_encoded if encoded else self.model.forward_map
                actions = actor(states, z.detach(), deterministic=False)
                loss = actor_loss(forward(states, actions, z.detach()), z.detach())
                norm = checked_step(loss, self.actor_optimizer, self.model.actor.parameters(), self.cfg.gradient_clip_norm)
            finally:
                for p in self.fb_parameters:
                    p.requires_grad_(True)
        return {"actor_loss": loss.detach(), "actor_gradient_norm": norm,
                "actor_action_mean": actions.detach().mean(), "actor_action_std": actions.detach().std(correction=0),
                "actor_boundary_fraction": (actions.detach().abs() > 0.99).float().mean(), **extras}

    def _fb_batch(self, batch, policy_dt, *, diagnostic_z=None):
        m = self.model
        # One online encoder shared by t and t+1. Actor updates detach its output;
        # FB gradients train camera projections/proprio/fusion, never the backbone.
        if self.target_fusion is not None:
            p, features = m.prepare_observation(batch['observation'])
            np_, next_features = m.prepare_observation(batch['next_observation'])
            s = m.observation_encoder.fusion(p, features)
            ns = m.observation_encoder.fusion(np_, next_features)
        else:
            p = features = None
            s = m._states(batch["observation"])
            ns = m._states(batch["next_observation"])
        a = batch["action"].to(m.device, dtype=torch.float32)
        terminated = batch["terminated"].to(m.device)
        if terminated.dtype != torch.bool or terminated.shape != (len(s),):
            raise ValueError("terminated must be boolean [N]")
        validate_normalized_actions(a)
        if m.cfg.policy_distribution == "censored_gaussian":
            a = a.clamp(-1, 1)
        durations = batch["duration"].to(m.device, dtype=torch.float32)
        if not math.isfinite(policy_dt) or policy_dt <= 0 or durations.shape != (len(s),) or not torch.isfinite(durations).all() or (durations <= 0).any():
            raise ValueError("Transition durations must be positive finite [N]")
        discount = (self.cfg.discount ** (durations / policy_dt) * (~terminated)).unsqueeze(-1)
        # Each row draws its own conditioner. Other iid replay rows still
        # supply the FB reference columns independently of this row and z.
        if diagnostic_z is None:
            z, sources = self.latent_sampler.sample(len(s), indices=batch.get("indices"), step=self.step)
        else:
            z, sources = diagnostic_z, None
        with torch.no_grad():
            next_action = m.act_encoded(ns, z, deterministic=False)
            target_ns = (self.target_fusion(np_, next_features)
                         if self.target_fusion is not None else ns)
            x = torch.cat((target_ns, next_action, z), -1)
            target_f = torch.stack([f(x) for f in self.target_F])
            target_b = self.target_B(target_ns)
        f, b = m.forward_encoded(s, a, z), m.backward(ns)
        loss, metrics = fb_loss(f, b, target_f, target_b, discount,
                               ortho_coef=self.cfg.orthonormalization_coefficient, pessimism=self.cfg.fb_pessimism)
        return loss, metrics, (s, f, b, z, p, features, sources, a)

    @torch.no_grad()
    def fb_diagnostics(self, batch, *, policy_dt, z=None):
        if z is None and self.cfg.latent_sampling.mode != "random":
            raise ValueError("Demonstration-conditioned diagnostics require isolated validation latents")
        loss, metrics, _ = self._fb_batch(batch, policy_dt, diagnostic_z=z)
        return {key: float(value) for key, value in {**metrics, "fb_loss": loss}.items()}

    def update(self, batch, *, policy_dt=0.1, latent_metrics=False):
        m = self.model
        loss, metrics, (s, f, b, z, p, features, sources, a) = self._fb_batch(batch, policy_dt)
        norm = checked_step(loss, self.fb_optimizer, self.fb_parameters, self.cfg.gradient_clip_norm)
        metrics.update({"fb_loss": loss, "gradient_norm": norm,
                        "forward_prediction_norm": f.norm(dim=-1).mean(),
                        "backward_embedding_norm": b.norm(dim=-1).mean(), "latent_norm": z.norm(dim=-1).mean()})
        # F and fusion just changed together. Reuse frozen features, but give the
        # actor the current observation representation rather than stale h.
        with torch.no_grad():
            actor_s = m.observation_encoder.fusion(p, features) if self.target_fusion is not None else s
        if self.cfg.actor_objective == "advantage_weighted":
            metrics.update(self.update_actor(actor_s.detach(), z, encoded=True, recorded_actions=a))
        else:
            metrics.update(self.update_actor(actor_s.detach(), z, encoded=True))
        self.soft_update()
        if latent_metrics:
            metrics.update(self.latent_sampler.metrics(z, sources))
        self.step += 1
        result = {k: float(v.detach()) for k, v in metrics.items()}
        if not all(math.isfinite(v) for v in result.values()):
            raise FloatingPointError(f"Non-finite metric at step {self.step}: {result}")
        return result
