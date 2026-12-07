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
        aw = self.advantage_weighting
        if self.actor_objective != "advantage_weighted" and (
                aw.mixture_alpha != 1 or aw.warmup_steps or aw.transition_steps or aw.diagnose_uniform_weights):
            raise ValueError("Hybrid weighting and warm-up require actor_objective=advantage_weighted")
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


def checked_step(loss, optimizer, parameters, clip, *, groups=(), metrics=None):
    params = list(parameters)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite FB/actor loss: {loss.detach()}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for name, module in groups:
        if module is not None:
            norms = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
            metrics[name] = torch.stack(norms).norm() if norms else loss.new_zeros(())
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
        self.actor_parameters = list(self.model.actor.parameters())
        if self.model.actor_fusion is not None:
            self.actor_parameters.extend(self.model.actor_fusion.parameters())
        self.actor_optimizer = torch.optim.Adam(self.actor_parameters, lr=train_cfg.learning_rate_actor)
        self.step = 0
        self.clip_counts = {"updates": 0, "fb": 0, "actor": 0}

    @torch.no_grad()
    def soft_update(self):
        pairs = [(self.model.forwards, self.target_F), (self.model.backward, self.target_B)]
        if self.target_fusion is not None:
            pairs.append((self.model.observation_encoder.fusion, self.target_fusion))
        for online, target in pairs:
            for p, t in zip(online.parameters(), target.parameters()):
                t.lerp_(p, self.cfg.tau)

    def update_actor(self, states, z, *, encoded=False, recorded_actions=None, actor_states=None, diagnostics=False):
        m = self.model
        self.fb_optimizer.zero_grad(set_to_none=True)
        if not encoded:
            if m.actor_fusion is None:
                with torch.no_grad():
                    states = m._states(states)
            else:
                prepared = m.prepare_observation(states)
                with torch.no_grad():
                    states = m.observation_encoder.fusion(*prepared)
                actor_states = m.actor_fusion(*prepared)
        states, z = states.detach(), z.detach()
        if m.actor_fusion is None:
            actor_states = states
        elif actor_states is None:
            raise ValueError("Separate fusion requires distinct encoded FB and Actor states")

        groups = (("actor/head_gradient_norm", m.actor), ("actor/fusion_gradient_norm", m.actor_fusion)) if diagnostics else ()
        if self.cfg.actor_objective == "advantage_weighted":
            if recorded_actions is None:
                raise ValueError("Advantage-weighted actor updates require recorded actions")
            loss, actions, extras = weighted_actor_loss(
                m, states, z, recorded_actions, self.cfg.advantage_weighting,
                actor_states=actor_states, completed_steps=self.step, diagnostics=diagnostics,
            )
            norm = checked_step(loss, self.actor_optimizer, self.actor_parameters, self.cfg.gradient_clip_norm,
                                groups=groups, metrics=extras)
        else:
            extras = {}
            m.forwards.requires_grad_(False)
            try:
                actions = m.act_encoded(actor_states, z, deterministic=False)
                loss = actor_loss(m.forward_encoded(states, actions, z), z)
                norm = checked_step(loss, self.actor_optimizer, self.actor_parameters, self.cfg.gradient_clip_norm,
                                    groups=groups, metrics=extras)
            finally:
                m.forwards.requires_grad_(True)
        if actions is not None:
            extras.update(actor_action_mean=actions.detach().mean(), actor_action_std=actions.detach().std(correction=0),
                          actor_boundary_fraction=(actions.detach().abs() > 0.99).float().mean())
        return {"actor_loss": loss.detach(), "actor_gradient_norm": norm, **extras}

    def _fb_batch(self, batch, policy_dt, *, diagnostic_z=None, diagnostics=False):
        m = self.model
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
            next_actor_state = ns if m.actor_fusion is None else m.actor_fusion(np_, next_features)
            next_action = m.act_encoded(next_actor_state, z, deterministic=False)
            target_ns = (self.target_fusion(np_, next_features)
                         if self.target_fusion is not None else ns)
            x = torch.cat((target_ns, next_action, z), -1)
            target_f = torch.stack([f(x) for f in self.target_F])
            target_b = self.target_B(target_ns)
        f, b = m.forward_encoded(s, a, z), m.backward(ns)
        loss, metrics = fb_loss(f, b, target_f, target_b, discount,
                               ortho_coef=self.cfg.orthonormalization_coefficient, pessimism=self.cfg.fb_pessimism,
                               diagnostics=diagnostics)
        return loss, metrics, (s, f, b, z, p, features, sources, a)

    @torch.no_grad()
    def fb_diagnostics(self, batch, *, policy_dt, z=None, sensitivity_z=None):
        if z is None and self.cfg.latent_sampling.mode != "random":
            raise ValueError("Demonstration-conditioned diagnostics require isolated validation latents")
        loss, metrics, (s, _, _, z, p, features, _, actions) = self._fb_batch(
            batch, policy_dt, diagnostic_z=z, diagnostics=True)
        if sensitivity_z is not None or self.cfg.actor_objective == "advantage_weighted":
            policy_state = s if self.model.actor_fusion is None else self.model.actor_fusion(p, features)
        if self.cfg.actor_objective == "advantage_weighted":
            # Validation runs after the update. Report the alpha just used to train this model.
            _, _, aw = weighted_actor_loss(self.model, s, z, actions, self.cfg.advantage_weighting,
                                           actor_states=policy_state, completed_steps=max(0, self.step - 1),
                                           diagnostics=True)
            metrics.update(aw)
        if sensitivity_z is not None:
            first, second = [self.model.act_encoded(policy_state, task.expand(len(s), -1)) for task in sensitivity_z]
            metrics["actor/z_action_rms"] = (first - second).square().mean().sqrt()
        return {key: float(value) for key, value in {**metrics, "fb_loss": loss}.items()}

    def update(self, batch, *, policy_dt=0.1, latent_metrics=False):
        m = self.model
        loss, metrics, (s, f, b, z, p, features, sources, a) = self._fb_batch(batch, policy_dt, diagnostics=latent_metrics)
        groups = (("fb/forward_gradient_norm", m.forwards), ("fb/backward_gradient_norm", m.backward),
                  ("fb/fusion_gradient_norm", m.observation_encoder.fusion if m.observation_encoder else None))
        norm = checked_step(loss, self.fb_optimizer, self.fb_parameters, self.cfg.gradient_clip_norm,
                            groups=groups if latent_metrics else (), metrics=metrics)
        metrics.update({"fb_loss": loss, "gradient_norm": norm,
                        "forward_prediction_norm": f.norm(dim=-1).mean(),
                        "backward_embedding_norm": b.norm(dim=-1).mean(), "latent_norm": z.norm(dim=-1).mean()})
        # Evaluate current Q after the FB update; both encoders reuse the same frozen inputs.
        with torch.no_grad():
            fb_state = m.observation_encoder.fusion(p, features) if self.target_fusion is not None else s
        actor_state = None if m.actor_fusion is None else m.actor_fusion(p, features)
        metrics.update(self.update_actor(fb_state, z, encoded=True, recorded_actions=a, actor_states=actor_state,
                                         diagnostics=latent_metrics))
        self.soft_update()
        if latent_metrics:
            metrics.update(self.latent_sampler.metrics(z, sources))
        self.step += 1
        result = {k: float(v.detach()) for k, v in metrics.items()}
        if not all(math.isfinite(v) for v in result.values()):
            raise FloatingPointError(f"Non-finite metric at step {self.step}: {result}")
        self.clip_counts["updates"] += 1
        for name, key in (("fb", "gradient_norm"), ("actor", "actor_gradient_norm")):
            self.clip_counts[name] += int(0 < self.cfg.gradient_clip_norm < result[key])
            if latent_metrics:
                result[f"{name}/clip_frequency"] = self.clip_counts[name] / self.clip_counts["updates"]
        return result
