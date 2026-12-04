"""Replay alignment, latent conditioning, and exact short-run resumption."""
import copy
from dataclasses import asdict
import json
import math

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from bfm.data.dataset import BFMDataset
from bfm.data.feature_cache import FeatureCache
from bfm.data.replay_buffer import BFMReplayBuffer
from bfm.data.sharpa import SharpaDataset
from bfm.data.visual_replay import VisualReplayBuffer
from bfm.fb.agent import FBAgent, TrainConfig
from bfm.fb.checkpoint import load_model, load_payload, resume_agent
from bfm.fb.latent_sampler import LatentSampler, LatentSamplingConfig, validation_latents
from bfm.fb.latents import embed_episodes
from bfm.fb.model import FBModel, ModelConfig
from bfm.fb.trainer import train
from test_experiment_pipeline import assert_equal, experiment, records
from test_sharpa import source
from test_vision import mock_config

PROFILE = "vision_proprio_v1"


@pytest.mark.parametrize("value", [None, "random", {"mode": "mixed"}, {"mode": []},
                                    {"episode_refresh_interval": 0}, {"episode_refresh_interval": True},
                                    {"episode_refresh_interval": 1.5}, {"typo": 1}])
def test_latent_config_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="latent_sampling"):
        TrainConfig(latent_sampling=value)


def test_random_is_original_spherical_sampler():
    model = FBModel(ModelConfig(latent_dim=7, hidden_dim=8))
    sampler = LatentSampler(model, TrainConfig().latent_sampling)
    torch.manual_seed(13)
    expected = model.sample_z(5)
    rng = torch.random.get_rng_state()
    torch.manual_seed(13)
    selected, sources = sampler.sample(5)
    assert torch.equal(selected, expected)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert sources is None and sampler.state_dict() is None
    assert not selected.requires_grad


@pytest.fixture
def visual_replay(experiment):
    manifest, _ = experiment
    dataset = SharpaDataset(manifest, observation_profile=PROFILE, split="train")
    replay = VisualReplayBuffer(dataset)
    model = FBModel(ModelConfig(state_dim=16, action_dim=26, latent_dim=5, hidden_dim=12,
                                observation_profile=PROFILE, vision=mock_config()))
    replay.feature_cache = FeatureCache(manifest.parent/"feature_cache", dataset, model.observation_encoder)
    model.normalizer.fit(replay.data["observation"])
    return model, replay


def test_future_state_rows_and_current_backward_map(visual_replay, monkeypatch):
    model, replay = visual_replay
    sampler = LatentSampler(model, LatentSamplingConfig("future_state"))
    sampler.bind(replay, seed=12)
    seed = np.random.default_rng(np.random.SeedSequence(12, spawn_key=(1,)))
    assert sampler.rng.bit_generator.state != np.random.default_rng(12).bit_generator.state
    rows = np.arange(replay.offsets[-1])
    source = replay.source_indices(rows)
    lo, hi = replay.future_bounds(rows)
    assert len(replay.offsets) > len(replay.source_offsets)  # multiple segments per source
    assert np.array_equal(replay.episode_local_indices(rows), rows - replay.source_offsets[source])
    assert all(lo[row] == row and hi[row] == row + 1 for row in replay.offsets[1:] - 1)

    calls = []
    old = model.goal_inference

    def inspect(observations):
        assert not torch.is_grad_enabled()
        calls.append(observations)
        return old(observations)

    monkeypatch.setattr(model, "goal_inference", inspect)
    monkeypatch.setattr(model, "sample_z", lambda *_: pytest.fail("Future state must never sample random z"))
    for step in range(2):
        expected_rows = seed.integers(lo, hi)
        for k, goal_row in enumerate(expected_rows):
            episode, row = replay.dataset.image_rows[k]
            goal_episode, goal = replay.dataset.image_rows[goal_row]
            root = replay.dataset.roots[episode]
            assert episode == goal_episode
            assert root["segment_id"][row] == root["segment_id"][goal]
            assert root["next_timestamp"][goal] > root["timestamp"][row]
        z, identities = sampler.sample(len(rows), indices=rows, step=step)
        obs = replay.observations(expected_rows, "next_obs")
        for key, values in obs.items():
            torch.testing.assert_close(values, calls[-1][key])
        torch.testing.assert_close(z, old(obs))
        assert not z.requires_grad and np.array_equal(identities, source)
        torch.testing.assert_close(z.norm(dim=-1), torch.full((len(rows),), math.sqrt(5)))
    assert len(calls) == 2
    with pytest.raises(ValueError, match="indices"):
        sampler.sample(1, indices=[-1])
    with pytest.raises(ValueError, match="indexed replay"):
        sampler.sample(1)


def test_future_terminal_is_final_next_state():
    states = torch.tensor([[1.], [2.]])
    replay = BFMReplayBuffer([dict(observation=states, next_observation=states + 1,
                                   action=states, duration=states.flatten(),
                                   terminated=torch.tensor([False, True]), truncated=torch.zeros(2, dtype=torch.bool))])
    model = FBModel(ModelConfig(state_dim=1, latent_dim=3, hidden_dim=8))
    sampler = LatentSampler(model, LatentSamplingConfig("future_state"))
    sampler.bind(replay, seed=10)
    z, _ = sampler.sample(1, indices=[1])
    torch.testing.assert_close(z, model.goal_inference(torch.tensor([[3.]])))


@pytest.mark.parametrize("value", [0., float("nan"), float("inf")])
def test_invalid_future_latents_fail_without_fallback(value, monkeypatch):
    states = torch.tensor([[1.], [2.]])
    replay = BFMReplayBuffer([dict(observation=states, next_observation=states + 1,
                                   action=states, duration=states.flatten(),
                                   terminated=torch.tensor([False, True]), truncated=torch.zeros(2, dtype=torch.bool))])
    model = FBModel(ModelConfig(state_dim=1, latent_dim=3, hidden_dim=8))
    sampler = LatentSampler(model, LatentSamplingConfig("future_state"))
    sampler.bind(replay, seed=1)
    monkeypatch.setattr(model, "goal_inference", lambda _: torch.full((1, 3), value))
    monkeypatch.setattr(model, "sample_z", lambda *_: pytest.fail("Random latent fallback"))
    with pytest.raises(ValueError, match="finite"):
        sampler.sample(1, indices=[0])


def test_episode_cache_matches_complete_successful_trajectories(visual_replay, monkeypatch):
    model, replay = visual_replay
    sampler = LatentSampler(model, LatentSamplingConfig("episode", 2))
    sampler.bind(replay, seed=9)
    assert sampler.cache is None
    sampler.prepare(0)
    saved = sampler.cache.clone()
    episodes = embed_episodes(model, replay.dataset, replay.feature_cache, 3, successful_only=True, progress=False)
    expected = model.project_z(torch.stack([ep["embeddings"].mean(0) for ep in episodes]))
    torch.testing.assert_close(saved, expected)
    assert [replay.source_ids[i] for i in sampler.successful] == ["store0", "store1", "store2"]
    assert len(episodes[0]["embeddings"]) == len(replay.dataset.roots[0]["action"]) + 2
    monkeypatch.setattr(model, "sample_z", lambda *_: pytest.fail("Episode mode must never sample random z"))

    rows = np.array([replay.source_offsets[0], replay.source_offsets[3], replay.source_offsets[2]])
    z, identities = sampler.sample(len(rows), indices=rows)
    assert identities[0] == 0 and identities[2] == 2 and identities[1] in sampler.successful
    assert len(replay.source_ids) == 4  # unsuccessful transition was retained
    torch.testing.assert_close(z, saved[identities])
    assert not z.requires_grad
    for p in model.backward.parameters():
        assert p.grad is None
    with torch.no_grad():
        model.backward[-1].bias.add_(.3)
    sampler.prepare(1)
    assert sampler.refresh_step == 0 and torch.equal(saved, sampler.cache)
    sampler.prepare(2)
    assert sampler.refresh_step == 2 and not torch.equal(saved, sampler.cache)
    assert 0 < sampler.cache_drift <= 2 and sampler.refresh_time >= 0

    singleton = sampler.cache[:1].repeat(4, 1)
    metrics = sampler.metrics(singleton, np.zeros(4))
    assert metrics["latent/effective_rank"] == 0
    assert metrics["latent/cosine_similarity"] == pytest.approx(1.0)
    assert all(torch.isfinite(value) for value in metrics.values())
    assert metrics["latent/unique_episodes"] == 1


def test_episode_requires_success_labels_and_cached_visual_features(visual_replay):
    model, replay = visual_replay
    empty = BFMReplayBuffer([replay.dataset.episodes[0]])
    sampler = LatentSampler(model, LatentSamplingConfig("episode"))
    with pytest.raises(ValueError, match="successful Train"):
        sampler.bind(empty, seed=1)
    sampler = LatentSampler(model, LatentSamplingConfig("episode"))
    sampler.bind(replay, seed=1)
    replay.feature_cache = None
    with pytest.raises(ValueError, match="frozen DINOv2"):
        sampler.prepare(0)


@pytest.mark.parametrize("mode", ["future_state", "episode", "global_mixed"])
def test_same_conditioner_reaches_targets_forward_and_actor(mode, visual_replay, monkeypatch):
    _, replay = visual_replay
    agent = FBAgent(ModelConfig(state_dim=16, action_dim=26, latent_dim=5, hidden_dim=12,
                               observation_profile=PROFILE, vision=mock_config()),
                    TrainConfig(latent_sampling={"mode": mode}))
    sampler = agent.latent_sampler
    sampler.bind(replay, seed=3)
    delivered = []
    sample = sampler.sample

    def record(*args, **kwargs):
        z, sources = sample(*args, **kwargs)
        delivered.append(z)
        return z, sources

    monkeypatch.setattr(sampler, "sample", record)
    actor_z = []
    target_z = []
    forward_z = []
    actor = agent.model.act_encoded
    forward = agent.model.forward_encoded

    def capture_actor(s, z, deterministic=True):
        actor_z.append(z)
        return actor(s, z, deterministic)

    def capture_forward(s, a, z):
        forward_z.append(z)
        return forward(s, a, z)

    def capture_target(_module, values):
        target_z.append(values[0][:, -5:])

    monkeypatch.setattr(agent.model, "act_encoded", capture_actor)
    monkeypatch.setattr(agent.model, "forward_encoded", capture_forward)
    for network in agent.target_F:
        network.register_forward_pre_hook(capture_target)
    agent.update(replay.sample_transitions(4, include_indices=True))
    assert len(delivered) == 1
    assert len(actor_z) == len(forward_z) == len(target_z) == 2
    assert all(torch.equal(z, delivered[0]) for z in actor_z + forward_z + target_z)
    assert not delivered[0].requires_grad


@pytest.mark.parametrize("mode, stop", [("random", 2), ("future_state", 2), ("episode", 2), ("episode", 3)])
def test_visual_modes_smoke_validation_and_exact_resume(mode, stop, experiment, tmp_path):
    manifest, cfg = experiment
    options = {"mode": mode, "episode_refresh_interval": 2}
    cfg["train"] = {"latent_sampling": options}
    cfg["validation"]["interval"] = 1
    uninterrupted = train({**cfg, "training_steps": 4})
    # The resumed control lane has no periodic validation and crosses a refresh boundary.
    control = {**cfg, "validation": {}, "output_dir": str(tmp_path/"control"), "training_steps": stop}
    partial = train(control)
    saved = load_payload(partial)
    effective_options = asdict(LatentSamplingConfig.parse(options))
    assert saved["train_config"]["latent_sampling"] == effective_options
    if mode == "episode":
        state = saved["latent_sampler"]
        assert state["refresh_step"] == (0 if stop == 2 else 2)
        assert state["episode_ids"] == ["store0", "store1", "store2"]
    legacy = partial.with_name("legacy.pt")
    for config in (saved["train_config"], saved["run_config"]["train"]):
        for key in ("global_fraction", "global_refresh_interval"):
            config["latent_sampling"].pop(key)
    torch.save(saved, legacy)
    continued = train({**control, "training_steps": 4}, resume=legacy)
    a, b = load_payload(uninterrupted), load_payload(continued)
    for key in ("model", "target_F", "target_B", "target_fusion", "fb_optimizer",
                "actor_optimizer", "rng", "replay_rng"):
        assert_equal(a[key], b[key])
    if mode != "random":
        a_state, b_state = [payload["latent_sampler"].copy() for payload in (a, b)]
        a_state.pop("refresh_time", None)
        b_state.pop("refresh_time", None)
        assert_equal(a_state, b_state)
    assert a["training_episode_ids"] == ["store0", "store1", "store2", "store3"]
    validation = records(uninterrupted.with_name("validation_metrics.jsonl"))
    assert len(validation) == 4
    for row in validation:
        assert row["latent_sampling_mode"] == mode
        assert row["reference_episode_ids"] == ["store0", "store1", "store2"]
        assert [episode["episode_id"] for episode in row["episodes"]] == ["store4"]
        assert math.isfinite(row["fb_loss"])
    training = records(uninterrupted.with_name("metrics.jsonl"))
    assert "latent/effective_rank" in training[-1]
    assert ("latent/unique_episodes" in training[-1]) == (mode != "random")
    assert ("latent/cache_drift" in training[-1]) == (mode == "episode")
    tags = EventAccumulator(str(uninterrupted.parent/"tensorboard")).Reload().Tags()["scalars"]
    assert "latent/norm_mean" in tags
    assert ("latent/cache_refresh_time" in tags) == (mode == "episode")
    assert json.loads(uninterrupted.with_name("config.json").read_text())["train"]["latent_sampling"] == effective_options
    assert load_model(uninterrupted, expected_profile=PROFILE)[0].cfg.latent_dim == 4
    other_mode = "episode" if mode == "random" else "random"
    with pytest.raises(ValueError, match="Resume latent sampling configuration"):
        train({**control, "training_steps": 5, "train": {"latent_sampling": {"mode": other_mode}}}, resume=continued)
    assert manifest.is_file()


@pytest.mark.parametrize("mode", ["future_state", "episode"])
def test_heldout_diagnostics_are_fixed_and_use_expected_sources(mode, visual_replay):
    model, training = visual_replay
    manifest = training.dataset.manifest_path
    validation = VisualReplayBuffer(SharpaDataset(manifest, split="validation", observation_profile=PROFILE))
    validation.feature_cache = FeatureCache(manifest.parent/"feature_cache", validation.dataset,
                                           model.observation_encoder)
    train_episodes = embed_episodes(model, training.dataset, training.feature_cache, 3,
                                   successful_only=True, progress=False)
    rows = np.arange(validation.offsets[-1])
    config = LatentSamplingConfig(mode)
    actual = validation_latents(model, config, validation, rows, train_episodes, seed=42)
    repeat = validation_latents(model, config, validation, rows, train_episodes, seed=42)
    assert torch.equal(actual, repeat)
    rng = np.random.default_rng(np.random.SeedSequence(42, spawn_key=(1,)))
    if mode == "future_state":
        goal_rows = rng.integers(*validation.future_bounds(rows))
        expected = model.goal_inference(validation.observations(goal_rows, "next_obs"))
    else:
        pool = model.project_z(torch.stack([ep["embeddings"].mean(0) for ep in train_episodes]))
        expected = pool[rng.integers(len(pool), size=len(rows))]
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad


def test_legacy_checkpoint_resumes_with_implicit_random(manifest, tmp_path):
    cfg = dict(dataset_manifest=str(manifest), output_dir=str(tmp_path/"legacy"), batch_size=2,
               training_steps=1, checkpoint_interval=1, model={"hidden_dim": 8, "latent_dim": 3})
    path = train(cfg)
    payload = copy.deepcopy(load_payload(path))
    del payload["train_config"]["latent_sampling"]
    del payload["run_config"]["train"]["latent_sampling"]
    dataset = BFMDataset(manifest)
    agent = FBAgent(ModelConfig(hidden_dim=8, latent_dim=3), TrainConfig())
    replay = BFMReplayBuffer(dataset.episodes, dataset=dataset)
    resume_agent(payload, agent, replay, dataset)
    assert agent.step == 1
    assert agent.update(replay.sample_transitions(2))["latent_norm"] == pytest.approx(math.sqrt(3))
