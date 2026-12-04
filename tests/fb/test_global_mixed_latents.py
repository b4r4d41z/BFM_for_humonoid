"""Global Z math, Train provenance, mixed assignments, and exact resume."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from bfm.data.dataset import BFMDataset
from bfm.data.replay_buffer import BFMReplayBuffer
from bfm.data.sharpa import SharpaDataset
from bfm.data.splits import generate_split
from bfm.data.visual_replay import VisualReplayBuffer
from bfm.fb.checkpoint import load_payload, rng_state
from bfm.fb.latent_sampler import LatentSampler, LatentSamplingConfig, validation_latents
from bfm.fb.latents import balanced_task, embed_episodes
from bfm.fb.model import FBModel, ModelConfig
from bfm.fb.trainer import train
from bfm.fb.validation import PeriodicValidation
from tools.analyze_experiment import analyze_experiment

from test_advantage_weighting import aw_config
from test_experiment_pipeline import assert_equal, experiment, records
from test_latent_sampler import visual_replay
from test_sharpa import source


@pytest.mark.parametrize("parameters", [
    {"global_fraction": -.1}, {"global_fraction": 1.1}, {"global_fraction": None},
    {"global_fraction": True}, {"global_fraction": "0.25"}, {"global_fraction": float("nan")},
    {"global_fraction": float("inf")}, {"global_refresh_interval": 0},
    {"global_refresh_interval": -1}, {"global_refresh_interval": 1.5},
    {"global_refresh_interval": True}, {"global_refresh_interval": "1000"},
])
def test_reject_invalid_global_mixed_options(parameters):
    with pytest.raises(ValueError, match="latent_sampling.global_"):
        LatentSamplingConfig.parse({"mode": "global_mixed", **parameters})


def test_global_defaults_and_legacy_config_are_parseable():
    config = LatentSamplingConfig.parse({"mode": "global_mixed"})
    assert config.global_fraction == .25 and config.global_refresh_interval == 1000
    assert LatentSamplingConfig.parse(asdict(config)) == config
    assert LatentSamplingConfig.parse({}) == LatentSamplingConfig("random")
    assert LatentSamplingConfig.parse({"mode": "episode", "episode_refresh_interval": 42}).episode_refresh_interval == 42


def reference_replay(labels=(True, True, False, None, 1)):
    trajectories = [torch.tensor(points, dtype=torch.float32) for points in (
        [[1, 0], [3, 0], [5, 0]],
        [[0, 1], [0, 1], [0, 1], [0, 1], [0, 6]],
        [[100, 100], [300, 200]],
        [[500, 20], [400, 100]],
        [[800, 0], [600, 5]],
    )]
    data = SimpleNamespace(split="train", ids=("short", "long", "failed", "unknown", "not_confirmed"),
                           success=labels)
    episodes = []
    for trajectory in trajectories:
        count = len(trajectory) - 1
        episodes.append(dict(observation=trajectory[:-1], next_observation=trajectory[1:],
                             action=torch.zeros(count, 1), duration=torch.ones(count),
                             terminated=torch.arange(count) == count - 1,
                             truncated=torch.zeros(count, dtype=torch.bool)))
    return BFMReplayBuffer(episodes, dataset=data), trajectories


def bind_sampler(config=None, *, seed=13):
    replay, trajectories = reference_replay()
    model = FBModel(ModelConfig(state_dim=2, latent_dim=2, hidden_dim=8))
    model.backward_map = lambda states: states
    sampler = LatentSampler(model, config or LatentSamplingConfig("global_mixed"))
    sampler.bind(replay, seed=seed)
    return sampler, trajectories


def test_balanced_global_cache_weights_unprojected_endpoints_equally_and_refreshes(monkeypatch):
    sampler, trajectories = bind_sampler(LatentSamplingConfig("global_mixed", global_refresh_interval=2))
    model = sampler.model
    model.train()
    model.actor.eval()
    modes = [module.training for module in model.modules()]
    offset = torch.zeros(2)
    calls = []

    def observe(states):
        assert not torch.is_grad_enabled() and not model.training
        calls.append(len(states))
        # A reference pass must restore these streams, even if a model reads them.
        random.random()
        np.random.rand()
        torch.rand(3)
        return states + offset

    monkeypatch.setattr(model, "backward_map", observe)
    original_rng = rng_state()
    original_sampler_rng = copy.deepcopy(sampler.rng.bit_generator.state)
    sampler.prepare(0)
    assert_equal(original_rng, rng_state())
    assert_equal(original_sampler_rng, sampler.rng.bit_generator.state)
    assert modes == [module.training for module in model.modules()]

    original = sampler.cache.clone()
    assert not original.requires_grad
    assert sum(calls) == 8  # Includes first and final states; shared transitions count once.
    expected = balanced_task(model, [{"success": status, "embeddings": trajectory}
                                     for status, trajectory in zip(sampler.replay.source_success, trajectories)])
    torch.testing.assert_close(original, expected)
    wrong = model.project_z(torch.cat(trajectories[:2]).mean(0, keepdim=True))
    assert not torch.allclose(original, wrong)
    wrong = model.project_z(model.project_z(torch.stack([s.mean(0) for s in trajectories[:2]])).mean(0, keepdim=True))
    assert not torch.allclose(original, wrong)
    assert sampler.state_dict()["episode_ids"] == ["short", "long"]

    offset[:] = torch.tensor([0., 6.])
    sampler.prepare(0)
    sampler.prepare(1)
    assert sum(calls) == 8 and torch.equal(original, sampler.cache)
    sampler.prepare(2)
    sampler.prepare(2)
    assert sum(calls) == 16 and sampler.refresh_step == 2 and sampler.refresh_time >= 0
    expected = balanced_task(model, [{"success": True, "embeddings": s + offset} for s in trajectories[:2]])
    torch.testing.assert_close(sampler.cache, expected)
    assert sampler.cache_drift == pytest.approx(float(1 - torch.nn.functional.cosine_similarity(original, expected)))
    assert_equal(original_rng, rng_state())


def test_global_mixed_128_is_exact_reproducible_and_independent_of_replay_rows():
    sampler, _ = bind_sampler(seed=23)
    # Give all sampled transitions the index of an unsuccessful episode.
    rows = np.full(128, sampler.replay.source_offsets[2])
    sampler.prepare(0)
    torch.manual_seed(1234)
    original_rng = torch.get_rng_state()
    random_z = sampler.model.sample_z(128)
    expected_rng = torch.get_rng_state()
    expected_rows = np.random.default_rng(np.random.SeedSequence(23, spawn_key=(1,))).choice(128, 32, replace=False)
    torch.set_rng_state(original_rng)
    z, sources = sampler.sample(128, indices=rows)
    mask = (z == sampler.cache).all(dim=1)
    assert torch.equal(expected_rng, torch.get_rng_state())
    assert sources is None and not z.requires_grad
    assert z.shape == (128, 2) and mask.sum().item() == 32
    torch.testing.assert_close(z.norm(dim=1), torch.full((128,), 2.**.5))
    assert torch.equal(z[~mask], random_z[~mask])
    assert np.array_equal(np.flatnonzero(mask), np.sort(expected_rows))
    assert sampler.metrics(z, sources)["latent/global_fraction"].item() == .25

    other, _ = bind_sampler(seed=23)
    torch.set_rng_state(original_rng)
    repeat, _ = other.sample(128)
    assert torch.equal(z, repeat)
    _next, _ = other.sample(128)
    assert not torch.equal((_next == other.cache).all(dim=1), mask)


@pytest.mark.parametrize("count,fraction,expected", [(1, .25, 0), (2, .25, 1), (5, .25, 1),
                                                     (6, .25, 2), (7, 1., 7), (7, 0., 0)])
def test_global_fraction_uses_half_up_and_reports_actual_count(count, fraction, expected):
    sampler, _ = bind_sampler(LatentSamplingConfig("global_mixed", global_fraction=fraction))
    z, sources = sampler.sample(count)
    assert (z == sampler.cache).all(dim=1).sum().item() == expected
    assert sampler.metrics(z, sources)["latent/global_fraction"].item() == pytest.approx(expected / count)


def test_requires_confirmed_train_and_usable_cached_visual_references(visual_replay):
    model, replay = visual_replay
    for split in ("validation", "test", "all"):
        heldout = VisualReplayBuffer(SharpaDataset(replay.dataset.manifest_path, split=split,
                                                   observation_profile="vision_proprio_v1"))
        with pytest.raises(ValueError, match="Train-only"):
            LatentSampler(model, LatentSamplingConfig("global_mixed")).bind(heldout, seed=1)
    sampler = LatentSampler(model, LatentSamplingConfig("global_mixed"))
    sampler.bind(replay, seed=1)
    reference = balanced_task(model, embed_episodes(model, replay.dataset, replay.feature_cache, 3,
                                                   successful_only=True, progress=False))
    sampler.prepare(0)
    torch.testing.assert_close(sampler.cache, reference)
    assert sampler.state_dict()["episode_ids"] == ["store0", "store1", "store2"]
    replay.feature_cache = None
    with pytest.raises(ValueError, match="frozen DINOv2 feature cache"):
        sampler.prepare(1)

    toy, _ = reference_replay(labels=(False, None, None, 1, False))
    with pytest.raises(ValueError, match="successful Train"):
        LatentSampler(model, LatentSamplingConfig("global_mixed")).bind(toy, seed=1)


def test_train_provenance_also_applies_to_sidecars_and_measured_datasets(visual_replay, manifest):
    model, replay = visual_replay
    source = replay.dataset.manifest_path
    generate_split(source, count=(4, 1, 1), seed=12)
    config = LatentSamplingConfig("global_mixed")
    train = SharpaDataset(source, split="train", observation_profile="vision_proprio_v1")
    sampler = LatentSampler(model, config)
    sampler.bind(VisualReplayBuffer(train), seed=13)
    assert set(sampler.replay.source_ids) == set(train.split_document["splits"]["train"])
    for split in ("validation", "test", "all"):
        other = VisualReplayBuffer(SharpaDataset(source, split=split, observation_profile="vision_proprio_v1"))
        with pytest.raises(ValueError, match="Train-only"):
            LatentSampler(model, config).bind(other, seed=13)
    measured = BFMDataset(manifest, split="test")
    with pytest.raises(ValueError, match="Train-only"):
        LatentSampler(model, config).bind(BFMReplayBuffer(measured.episodes, dataset=measured), seed=13)


@pytest.mark.parametrize("value", [0., float("nan"), float("inf")])
def test_reject_unusable_global_cache(value):
    sampler, _ = bind_sampler()
    sampler.model.backward_map = lambda obs: torch.full_like(obs, value)
    error = "Zero reward/embedding" if value == 0 else "No usable finite embeddings"
    with pytest.raises(ValueError, match=error):
        sampler.prepare(0)


@pytest.mark.parametrize("field,value,pattern", [
    ("episode_ids", ["short", "failed"], "identity or refresh step"),
    ("refresh_step", 1, "identity or refresh step"),
    ("refresh_step", 0., "identity or refresh step"),
    ("cache", torch.zeros((2, 2)), "hypersphere"),
    ("cache", torch.tensor([[.5, 0.]]), "hypersphere"),
    ("cache", torch.tensor([[float("nan"), 0.]]), "hypersphere"),
    ("refresh_time", -1., "checkpoint cache diagnostics"),
    ("cache_drift", 3., "checkpoint cache diagnostics"),
    ("config", {"mode": "global_mixed"}, "configuration differs"),
])
def test_restore_rejects_corrupt_global_sampler_state(field, value, pattern):
    sampler, _ = bind_sampler()
    sampler.prepare(0)
    saved = sampler.state_dict()
    saved[field] = value
    other, _ = bind_sampler()
    with pytest.raises(ValueError, match=pattern):
        other.load_state_dict(saved, step=1)


def test_global_preset_uses_e08_and_changes_only_intended_settings():
    configs = Path(__file__).resolve().parents[2] / "configs/fb"
    base = yaml.safe_load((configs/"fb_aw_random_offline.yaml").read_text())
    preset = yaml.safe_load((configs/"fb_aw_global_mixed_offline.yaml").read_text())
    base["output_dir"] = "runs/fb/fb_aw_global_mixed"
    base["training_steps"] = 150000
    base["train"]["latent_sampling"] = dict(mode="global_mixed", global_fraction=.25, global_refresh_interval=1000)
    assert preset == base
    assert preset["seed"] == 0 and preset["batch_size"] == 128 and preset["checkpoint_interval"] == 5000
    assert preset["train"]["learning_rate_fb"] == .000005
    assert preset["train"]["advantage_weighting"] == dict(temperature=1., policy_samples=16, weighting="wis",
                                                        normalize_advantage=True)
    assert preset["model"]["num_forward_networks"] == 1


@pytest.mark.parametrize("stop", [2, 3])
def test_global_aw_exact_resume_and_validation_isolation(experiment, tmp_path, monkeypatch, stop):
    _, cfg = experiment
    cfg = aw_config(cfg, "random")
    latent = dict(mode="global_mixed", global_fraction=.25, global_refresh_interval=2)
    cfg["train"]["latent_sampling"] = latent
    cfg.update(batch_size=6, training_steps=5)
    cfg["validation"]["interval"] = 1
    old_evaluate = PeriodicValidation.evaluate
    checked = []

    def verify_validation(validator, agent):
        sampler = agent.latent_sampler
        state = copy.deepcopy(sampler.state_dict())
        before = rng_state()
        metrics = old_evaluate(validator, agent)
        assert metrics == old_evaluate(validator, agent)
        assert_equal(before, rng_state())
        assert_equal(state, sampler.state_dict())
        checked.append(agent.step)
        return metrics

    monkeypatch.setattr(PeriodicValidation, "evaluate", verify_validation)
    full = train(cfg)
    lane = {**cfg, "output_dir": str(tmp_path/"resume"), "training_steps": stop, "validation": {}}
    start = train(lane)
    saved = load_payload(start)["latent_sampler"]
    assert saved["refresh_step"] == (0 if stop == 2 else 2)
    assert saved["config"] == asdict(LatentSamplingConfig.parse(latent))
    assert torch.isfinite(saved["cache"]).all() and saved["cache"].shape == (1, 4)
    assert saved["episode_ids"] == ["store0", "store1", "store2"]
    resumed = train({**lane, "training_steps": 5}, resume=start)
    lhs, rhs = load_payload(full), load_payload(resumed)
    for field in ("model", "target_F", "target_B", "target_fusion", "fb_optimizer", "actor_optimizer", "rng", "replay_rng"):
        assert_equal(lhs[field], rhs[field])
    for payload in (lhs, rhs):
        payload["latent_sampler"].pop("refresh_time")
    assert_equal(lhs["latent_sampler"], rhs["latent_sampler"])
    assert lhs["latent_sampler"]["refresh_step"] == 4
    assert checked == [1, 2, 3, 4, 5]

    logs = records(full.with_name("metrics.jsonl"))
    assert [row["latent/global_cache_refresh_step"] for row in logs] == [0, 0, 2, 2, 4]
    assert all(row["latent/global_fraction"] == pytest.approx(2/6) for row in logs)
    assert "latent/global_cache_drift" not in logs[0] and "latent/global_cache_drift" in logs[-1]
    for key in ("latent/norm_mean", "latent/variance", "latent/cosine_similarity",
                "latent/effective_rank", "fb_loss", "actor_loss", "aw/effective_sample_size"):
        assert key in logs[-1]
    tags = EventAccumulator(str(full.parent/"tensorboard")).Reload().Tags()["scalars"]
    assert {"latent/global_fraction", "latent/global_cache_drift", "latent/global_cache_refresh_time",
            "latent/global_cache_refresh_step"} <= set(tags)
    val = records(full.with_name("validation_metrics.jsonl"))
    assert all(row["latent_sampling_mode"] == "global_mixed" and
               row["reference_episode_ids"] == saved["episode_ids"] and
               [episode["episode_id"] for episode in row["episodes"]] == ["store4"] for row in val)
    assert lhs["checkpoint_selection"]["selection_metric"] == "normalized_action_mse"
    assert json.loads(full.with_name("config.json").read_text())["train"]["latent_sampling"] == saved["config"]
    changed = copy.deepcopy(lane)
    changed["train"]["latent_sampling"]["global_fraction"] = .5
    with pytest.raises(ValueError, match="Resume latent sampling configuration"):
        train({**changed, "training_steps": 6}, resume=resumed)

    if stop == 2:
        report = analyze_experiment(full.parent, clusters=2, batch_size=3)
        assert all(stage["status"] == "completed" for stage in report["stages"].values()), report["stages"]


def test_validation_mixture_uses_current_balanced_z_for_heldout_diagnostics():
    sampler, trajectories = bind_sampler()
    model = sampler.model
    episodes = [{"success": True, "embeddings": s + torch.tensor([4., 0.])} for s in trajectories[:2]]
    z = balanced_task(model, episodes)
    sampler.prepare(0)
    assert not torch.allclose(z, sampler.cache)
    rows = np.arange(8)
    torch.manual_seed(42)
    obtained = validation_latents(model, sampler.config, None, rows, episodes, seed=42, global_z=z)
    torch.manual_seed(42)
    repeat = validation_latents(model, sampler.config, None, rows, episodes, seed=42)
    assert torch.equal(obtained, repeat)
    assert (obtained == z).all(dim=1).sum().item() == 2
    assert not (obtained == sampler.cache).all(dim=1).any()
