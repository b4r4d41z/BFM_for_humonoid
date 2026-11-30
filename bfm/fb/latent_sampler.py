"""Latent conditioning for offline FB training and independent validation."""
from collections.abc import Mapping
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
import torch


@dataclass(frozen=True)
class LatentSamplingConfig:
    mode: str = "random"
    episode_refresh_interval: int = 1000

    def __post_init__(self):
        if self.mode not in ("random", "future_state", "episode"):
            raise ValueError("latent_sampling.mode must be random, future_state or episode")
        if type(self.episode_refresh_interval) is not int or self.episode_refresh_interval < 1:
            raise ValueError("latent_sampling.episode_refresh_interval must be a positive integer")

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError("train.latent_sampling must be a mapping")
        unknown = value.keys() - {"mode", "episode_refresh_interval"}
        if unknown:
            raise ValueError(f"Unknown latent_sampling options: {sorted(unknown)}")
        return cls(**value)


def _check_z(model, z, count):
    radius = math.sqrt(model.cfg.latent_dim)
    if z.shape != (count, model.cfg.latent_dim) or not torch.allclose(
            z.norm(dim=-1), z.new_full((count,), radius), rtol=1e-5, atol=1e-6):
        raise ValueError("Latent sampling requires finite [batch, latent_dim] vectors on the model hypersphere")
    return z.detach()


def _sampler_rng(seed):
    # Replay uses the root seed directly. Use a distinct child stream even
    # when replay and latent sampling receive the same experiment seed.
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))


class LatentSampler:
    def __init__(self, model, config, *, seed=0):
        self.model = model
        self.config = config
        self.rng = _sampler_rng(seed) if config.mode != "random" else None
        self.replay = None
        self.cache = None
        self.refresh_step = None
        self.refresh_time = None
        self.cache_drift = None

    def bind(self, replay, *, seed):
        if self.config.mode == "random":
            return
        if self.replay is not None:
            raise ValueError("Latent sampler replay is already bound")
        self.replay = replay
        self.rng = _sampler_rng(seed)
        if self.config.mode == "episode":
            from .latents import replay_episode_endpoints

            self.successful = np.flatnonzero([value is True for value in replay.source_success])
            if not len(self.successful):
                raise ValueError("Episode latent sampling requires at least one successful Train episode")
            self.slots = np.full(len(replay.source_ids), -1, dtype=np.int64)
            self.slots[self.successful] = np.arange(len(self.successful))
            self.endpoints = [replay_episode_endpoints(replay, episode) for episode in self.successful]

    @torch.no_grad()
    def prepare(self, step):
        if self.config.mode != "episode":
            return
        if self.replay is None:
            raise ValueError("Episode latent sampling requires an indexed training replay")
        encoder = self.model.observation_encoder
        if encoder is not None and self.replay.feature_cache is None:
            raise ValueError("Visual episode latent sampling requires the shared frozen DINOv2 feature cache")
        if self.refresh_step == step or (self.refresh_step is not None and step % self.config.episode_refresh_interval):
            return

        from .latents import replay_episode_mean

        started = perf_counter()
        batch_size = encoder.cfg.feature_batch_size if encoder is not None else 256
        means = torch.stack([replay_episode_mean(self.model, self.replay, rows, batch_size)
                             for rows in self.endpoints])
        current = _check_z(self.model, self.model.project_z(means), len(self.successful))
        if self.cache is not None:
            cosine = (current * self.cache).sum(dim=1) / self.model.cfg.latent_dim
            self.cache_drift = float((1 - cosine.clamp(-1, 1)).mean())
        self.cache = current
        self.refresh_step = step
        self.refresh_time = perf_counter() - started

    @torch.no_grad()
    def sample(self, count, *, indices=None, step=0):
        if type(count) is not int or count < 1:
            raise ValueError("Latent sampling requires a positive batch size")
        mode = self.config.mode
        sources = None
        if mode == "random":
            z = self.model.sample_z(count)
        else:
            if self.replay is None or indices is None:
                raise ValueError(f"{mode} latent sampling requires indexed replay transitions")
            indices = self.replay.transition_indices(indices)
            if len(indices) != count:
                raise ValueError("Latent sampling needs one transition index per batch row")
            sources = self.replay.source_indices(indices)
            if mode == "future_state":
                lo, hi = self.replay.future_bounds(indices)
                goal_rows = self.rng.integers(lo, hi)
                z = self.model.goal_inference(self.replay.observations(goal_rows, "next_obs"))
            else:
                self.prepare(step)
                slots = self.slots[sources]
                needs_reference = slots == -1
                slots[needs_reference] = self.rng.integers(len(self.successful), size=needs_reference.sum())
                sources = self.successful[slots]
                z = self.cache[torch.as_tensor(slots, device=self.model.device)]
        return _check_z(self.model, z, count), sources

    @torch.no_grad()
    def metrics(self, z, sources):
        norms = z.norm(dim=-1)
        unit = z / norms[:, None]
        n = len(z)
        cosine = (unit.sum(dim=0).square().sum() - unit.square().sum()) / (n * (n - 1)) if n > 1 else z.new_zeros(())
        centered = z - z[:1]
        centered = centered - centered.mean(dim=0)
        covariance = centered.T @ centered / n
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
        spectrum = eigenvalues / eigenvalues.sum().clamp_min(torch.finfo(z.dtype).tiny)
        entropy = -(spectrum * spectrum.clamp_min(torch.finfo(z.dtype).tiny).log()).sum()
        variance = centered.square().mean()
        rank = torch.where(variance > torch.finfo(z.dtype).eps ** 2, entropy.exp(), 0.)
        statistics = {
            "latent/norm_mean": norms.mean(),
            "latent/norm_std": norms.std(correction=0),
            "latent/cosine_similarity": cosine.clamp(-1, 1),
            "latent/variance": variance,
            "latent/effective_rank": rank,
        }
        if sources is not None:
            statistics["latent/unique_episodes"] = z.new_tensor(len(np.unique(sources)))
        if self.refresh_step is not None:
            statistics["latent/cache_refresh_step"] = z.new_tensor(self.refresh_step)
            statistics["latent/cache_refresh_time"] = z.new_tensor(self.refresh_time)
        if self.cache_drift is not None:
            statistics["latent/cache_drift"] = z.new_tensor(self.cache_drift)
        return statistics

    def state_dict(self):
        if self.config.mode == "random":
            return None  # The checkpoint already saves the global Torch RNG.
        state = {"rng": self.rng.bit_generator.state}
        if self.config.mode == "episode":
            if self.cache is None:
                raise ValueError("Episode latent cache must be initialized before saving a checkpoint")
            state.update(cache=self.cache.cpu(), refresh_step=self.refresh_step,
                         episode_ids=[self.replay.source_ids[i] for i in self.successful],
                         refresh_time=self.refresh_time, cache_drift=self.cache_drift)
        return state

    def load_state_dict(self, state, *, step):
        if self.config.mode == "random":
            if state is not None:
                raise ValueError("Unexpected demonstration sampler state for random mode")
            return
        if self.replay is None or not isinstance(state, dict) or "rng" not in state:
            raise ValueError("Missing demonstration latent sampler replay or checkpoint state")
        if self.config.mode == "episode":
            expected = [self.replay.source_ids[i] for i in self.successful]
            interval = self.config.episode_refresh_interval
            refresh_steps = {max(0, step - 1) // interval * interval, step // interval * interval}
            if state.get("episode_ids") != expected or state.get("refresh_step") not in refresh_steps:
                raise ValueError("Episode latent cache identity or refresh step differs from checkpoint")
            cache = state.get("cache")
            if not isinstance(cache, torch.Tensor) or cache.dtype != torch.float32:
                raise ValueError("Invalid episode latent checkpoint cache")
            self.cache = _check_z(self.model, cache.to(self.model.device), len(expected))
            self.refresh_step = state["refresh_step"]
            self.refresh_time = state["refresh_time"]
            self.cache_drift = state["cache_drift"]
        self.rng.bit_generator.state = state["rng"]


@torch.no_grad()
def validation_latents(model, config, replay, indices, training_episodes, *, seed):
    """Use a separate fixed draw. Held-out episode latents come only from Train."""
    sampler = LatentSampler(model, config, seed=seed)
    if config.mode == "episode":
        successful = [episode["embeddings"].mean(0) for episode in training_episodes if episode["success"] is True]
        if not successful:
            raise ValueError("Episode validation diagnostics require successful Train references")
        means = torch.stack(successful)
        pool = _check_z(model, model.project_z(means), len(means))
        slots = sampler.rng.integers(len(pool), size=len(indices))
        return pool[torch.as_tensor(slots, device=model.device)]
    if config.mode == "future_state":
        sampler.bind(replay, seed=seed)
    return sampler.sample(len(indices), indices=indices)[0]
