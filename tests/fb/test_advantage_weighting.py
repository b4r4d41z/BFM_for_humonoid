"""References for ensemble TD, censored likelihoods, and offline FB-AW."""
import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from bfm.data.dataset import BFMDataset
from bfm.data.replay_buffer import BFMReplayBuffer
from bfm.fb.advantage_weighting import (AdvantageWeightingConfig, advantage_weights,
                                        estimate_advantage, weighted_actor_loss)
from bfm.fb.agent import FBAgent, TrainConfig
from bfm.fb.checkpoint import load_model, load_payload, resume_agent
from bfm.fb.losses import actor_loss, fb_loss, q_values
from bfm.fb.model import FBModel, ModelConfig
from bfm.fb.networks import LatentActor
from bfm.fb.runtime import VisualRuntime
from bfm.fb.trainer import train
from tools.analyze_experiment import analyze_experiment

from test_experiment_pipeline import assert_equal, experiment, records
from test_sharpa import source
from test_vision import visual_manifest


@pytest.mark.parametrize("heads", [1, 2])
def test_forward_shape_and_frozen_ema_targets(heads):
    agent = FBAgent(ModelConfig(state_dim=5, action_dim=3, latent_dim=4, hidden_dim=12,
                               num_forward_networks=heads), TrainConfig(tau=.25))
    states, actions = torch.zeros(6, 5), torch.zeros(6, 3)
    assert agent.model.forward_map(states, actions, agent.model.sample_z(6)).shape == (heads, 6, 4)
    assert len(agent.target_F) == heads
    for parameter in agent.fb_parameters:
        with torch.no_grad():
            parameter.add_(.5)
    previous = [p.clone() for p in agent.target_F.parameters()]
    agent.soft_update()
    for prior, target, online in zip(previous, agent.target_F.parameters(), agent.model.forwards.parameters()):
        torch.testing.assert_close(target, prior.lerp(online, .25))
        assert not target.requires_grad and target.grad is None


@pytest.mark.parametrize("heads,pessimism", [(1, 0.), (2, .3)])
def test_fb_loss_matches_explicit_heads_and_bootstrap(heads, pessimism):
    torch.manual_seed(4)
    f = torch.randn(heads, 3, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    tf, tb = torch.randn_like(f, requires_grad=True), torch.randn_like(b, requires_grad=True)
    discount = torch.tensor([[.9], [0.], [.7]], dtype=b.dtype)
    off, diag, orth = 0., 0., 0.
    for i in range(3):
        for j in range(3):
            target = tf[:, i].detach() @ tb[j].detach()
            bootstrap = target.mean() - pessimism * (target.max() - target.min())
            residual = f[:, i] @ b[j] - discount[i, 0] * bootstrap
            if i == j:
                diag -= residual.sum() / 3
                orth -= (b[i] @ b[i]) / 3
            else:
                off += .5 * residual.square().sum() / 6
                orth += .5 * (b[i] @ b[j]).square() / 6
    loss, stats = fb_loss(f, b, tf, tb, discount, ortho_coef=.25, pessimism=pessimism)
    torch.testing.assert_close(loss, off + diag + .25 * orth)
    torch.testing.assert_close(stats["fb_off_diagonal_loss"], off)
    torch.testing.assert_close(stats["fb_diagonal_loss"], diag)
    torch.testing.assert_close(stats["backward_orthogonality_loss"], orth)
    loss.backward()
    assert tf.grad is tb.grad is None
    assert f.grad is not None and b.grad is not None


def test_twin_td_scaling_and_original_arithmetic():
    torch.manual_seed(21)
    f, tf = (torch.randn(1, 5, 3) for _ in range(2))
    b, tb = (torch.randn(5, 3) for _ in range(2))
    d = torch.rand(5, 1)
    single = fb_loss(f, b, tf, tb, d)[1]
    f2, tf2 = f.repeat(2, 1, 1), tf.repeat(2, 1, 1)
    _, twin = fb_loss(f2, b, tf2, tb, d, pessimism=.35)
    for key in ("fb_off_diagonal_loss", "fb_diagonal_loss", "fb_td_loss"):
        torch.testing.assert_close(twin[key], 2 * single[key])
    assert torch.equal(twin["backward_orthogonality_loss"], single["backward_orthogonality_loss"])

    tf2[0] *= 2
    _, twin = fb_loss(f2, b, tf2, tb, d, pessimism=.35)
    mask = ~torch.eye(5, dtype=torch.bool)
    predictions = tf2 @ tb.T
    old_target = predictions.mean(0) - .35 * (predictions[0] - predictions[1]).abs()
    residual = (f2 @ b.T) - (d * old_target).unsqueeze(0)
    assert torch.equal(twin["fb_off_diagonal_loss"], .5 * residual[:, mask].square().sum(0).mean())
    assert torch.equal(twin["fb_diagonal_loss"], -residual.diagonal(dim1=-2, dim2=-1).sum(0).mean())


@pytest.mark.parametrize("kwargs", [{"num_forward_networks": 0}, {"num_forward_networks": 3},
                                    {"num_forward_networks": True}, {"policy_distribution": "invalid"},
                                    {"policy_distribution": "censored_gaussian", "actor_std": 0},
                                    {"policy_distribution": "censored_gaussian", "actor_std": 1e-30}])
def test_invalid_model_config(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [{"temperature": 0}, {"temperature": -1}, {"temperature": True},
                                    {"temperature": float("nan")}, {"temperature": float("inf")},
                                    {"policy_samples": 0}, {"policy_samples": 1.1}, {"policy_samples": True},
                                    {"weighting": "other"}, {"normalize_advantage": 1}, {"extra": 1}])
def test_invalid_advantage_config(kwargs):
    with pytest.raises(ValueError, match="advantage_weighting"):
        TrainConfig(advantage_weighting=kwargs)


def test_invalid_objective_combinations_and_batch():
    with pytest.raises(ValueError, match="actor_objective"):
        TrainConfig(actor_objective="both")
    with pytest.raises(ValueError, match="requires fb_pessimism"):
        FBAgent(ModelConfig(num_forward_networks=1), TrainConfig(fb_pessimism=.2))
    with pytest.raises(ValueError, match="requires policy_distribution"):
        FBAgent(ModelConfig(), TrainConfig(actor_objective="advantage_weighted"))
    with pytest.raises(ValueError, match="two transitions"):
        advantage_weights(torch.zeros(1), AdvantageWeightingConfig())
    with pytest.raises(ValueError, match="finite"):
        advantage_weights(torch.tensor([0., torch.nan]), AdvantageWeightingConfig())


def test_sampling_matches_policy_and_legacy_noise_exactly():
    torch.manual_seed(18)
    states, z = torch.randn(4, 3), torch.randn(4, 2)
    new = LatentActor(3, 3, 2, 12, 2, policy_distribution="censored_gaussian",
                      actor_std=.8, noise_clip=0.)
    mean = new.mean(states, z)
    rng = torch.get_rng_state()
    assert torch.equal(new(states, z), mean)
    assert torch.equal(torch.get_rng_state(), rng)
    batched = new.sample_n(states, z, 32)
    torch.set_rng_state(rng)
    expanded = mean.unsqueeze(1).expand(-1, 32, -1)
    expected = (expanded + torch.randn_like(expanded, dtype=torch.float64) * .8).clamp(-1, 1).float()
    assert torch.equal(batched, expected) and batched.shape == (4, 32, 3)
    assert (batched == 1).any() and (batched == -1).any()
    torch.set_rng_state(rng)
    drawn = new.sample(states, z)
    torch.set_rng_state(rng)
    torch.testing.assert_close(drawn, new.sample_n(states, z, 1).squeeze(1), rtol=0, atol=0)
    with pytest.raises(ValueError, match="positive integer"):
        new.sample_n(states, z, 0)

    legacy = LatentActor(3, 3, 2, 12, 2, actor_std=.7, noise_clip=.15)
    rng = torch.get_rng_state()
    drawn = legacy.sample(states, z)
    torch.set_rng_state(rng)
    old_mean = legacy.mean(states, z)
    raw = old_mean + (torch.randn_like(old_mean) * .7).clamp(-.15, .15)
    expected = raw + (raw.clamp(-1 + 1e-6, 1 - 1e-6) - raw).detach()
    assert torch.equal(drawn, expected)
    with pytest.raises(ValueError, match="likelihood"):
        legacy.log_prob(states, z, torch.zeros_like(drawn))


def test_censored_likelihood_matches_density_and_exact_boundary_masses():
    actor = LatentActor(3, 3, 2, 8, 1, policy_distribution="censored_gaussian", actor_std=.3).double()
    with torch.no_grad():
        for p in actor.parameters():
            p.zero_()
        actor.net[-1].bias.copy_(torch.tensor([-.2, .3, .6], dtype=torch.float64).atanh())
    states, z = torch.zeros(3, 3, dtype=torch.float64), torch.zeros(3, 2, dtype=torch.float64)
    interior_near_boundary = torch.nextafter(torch.tensor(1., dtype=torch.float64), torch.tensor(0., dtype=torch.float64)).item()
    acts = torch.tensor([[-1., 0., 1.], [-1.000001, 0., 1.000001],
                         [-1., 0., interior_near_boundary]], dtype=torch.float64)
    log_prob = actor.log_prob(states, z, acts)
    expected = []
    for row in acts.clamp(-1, 1).tolist():
        total = 0.
        for action, mean in zip(row, [-.2, .3, .6]):
            if action in (-1, 1):
                total += math.log(.5 * math.erfc((1 - action * mean) / (.3 * math.sqrt(2))))
            else:
                total += -.5 * ((action - mean) / .3)**2 - math.log(.3 * math.sqrt(2 * math.pi))
        expected.append(total)
    torch.testing.assert_close(log_prob, torch.tensor(expected, dtype=torch.float64))
    assert log_prob.shape == (3,)
    with pytest.raises(ValueError, match="Replay actions"):
        actor.log_prob(states, z, acts + .001)


def test_extreme_censored_log_likelihood_and_gradients_are_finite():
    actor = LatentActor(3, 2, 2, 8, 1, policy_distribution="censored_gaussian", actor_std=1e-6)
    with torch.no_grad():
        for p in actor.parameters():
            p.zero_()
        actor.net[-1].bias.copy_(torch.tensor([-.99, .99]).atanh())
    state, z = torch.zeros(2, 3), torch.zeros(2, 2)
    values = actor.log_prob(state, z, torch.tensor([[1., -1.], [.99, -.99]]))
    assert torch.isfinite(values).all() and (values < -1e12).all()
    (-values.sum()).backward()
    for p in actor.parameters():
        assert torch.isfinite(p.grad).all()
    assert actor.net[-1].bias.grad.abs().min() > 1e8


@pytest.mark.parametrize("kind", ["wis", "iwis"])
def test_weights_against_direct_reference_and_extremes(kind):
    values = torch.tensor([-1., .4, .2, 1.], dtype=torch.float64, requires_grad=True)
    options = AdvantageWeightingConfig(weighting=kind, temperature=.6)
    expected = (values / .6).softmax(0)
    if kind == "iwis":
        expected = expected / (1 - expected)
        expected = expected / expected.sum()
    actual = advantage_weights(values, options)
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad
    for raw, temperature, normalized in [
        ([1e308, -1e308, 0.], 1e-310, False),
        ([-1e308, 1e308, 1e308], 1., False),
        ([1e308, -1e308, 0.], 1., True),
        ([1e308, 1e308, 1e308], 1., True),
    ]:
        extreme = advantage_weights(torch.tensor(raw, dtype=torch.float64),
                                    AdvantageWeightingConfig(weighting=kind, temperature=temperature,
                                                             normalize_advantage=normalized))
        assert torch.isfinite(extreme).all() and (extreme >= 0).all()
        assert extreme.sum() == pytest.approx(1.)
        if raw[0] == raw[1] == raw[2]:
            torch.testing.assert_close(extreme, torch.full_like(extreme, 1/3))
    normalized = advantage_weights(values, AdvantageWeightingConfig(weighting=kind, normalize_advantage=True))
    centered = ((values - values.mean()) / (values.std(correction=0) + 1e-8)).detach()
    torch.testing.assert_close(normalized, advantage_weights(centered, AdvantageWeightingConfig(weighting=kind)))


def test_vectorized_advantage_q_reduction_and_weighted_loss():
    sample_actions = torch.tensor([[[.1], [.3]], [[.4], [.6]]])
    states, z, actions = torch.tensor([[1.], [2.]]), torch.tensor([[1.], [-1.]]), torch.tensor([[.5], [.2]])
    bias = torch.tensor(.4, requires_grad=True)

    def forward(states, actions, z):
        assert not torch.is_grad_enabled()
        return torch.stack((states + actions, states - 2 * actions))

    class Actor:
        def sample_n(self, states, z, count):
            assert not torch.is_grad_enabled() and count == 2
            return sample_actions

        def log_prob(self, states, z, actions):
            assert not states.requires_grad and not z.requires_grad and not actions.requires_grad
            return bias + actions[:, 0]

        def mean(self, states, z):
            return torch.zeros_like(states)

    model = SimpleNamespace(actor=Actor(), forward_encoded=forward)
    q_demo, q_policy, samples = estimate_advantage(model, states, z, actions, 2)
    torch.testing.assert_close(q_demo, torch.tensor([0., -2.2]))
    torch.testing.assert_close(q_policy, torch.tensor([.6, -2.5]))
    assert torch.equal(samples, sample_actions)
    assert q_values(torch.tensor([[[1e20]], [[1.]]]), torch.ones(1, 1)).item() == 1.
    assert q_values(torch.tensor([[[2.]]]), torch.tensor([[3.]])).item() == 6.
    assert actor_loss(torch.tensor([[[2.]]]), torch.tensor([[3.]])).item() == -6.

    options = AdvantageWeightingConfig(policy_samples=2, weighting="wis")
    loss, _, stats = weighted_actor_loss(model, states.requires_grad_(), z.requires_grad_(),
                                         actions.requires_grad_(), options)
    weights = advantage_weights(q_demo.double() - q_policy.double(), options)
    torch.testing.assert_close(loss, -(weights * (.4 + actions[:, 0])).sum())
    assert stats["aw/effective_sample_size"].item() == pytest.approx(1 / weights.square().sum().item())
    assert stats["aw/effective_sample_fraction"].item() == pytest.approx(stats["aw/effective_sample_size"].item()/2)
    loss.backward()
    assert bias.grad.item() == pytest.approx(-1.)
    assert states.grad is z.grad is actions.grad is None


def test_aw_gradients_reach_only_actor(visual_manifest):
    from bfm.data.sharpa import SharpaDataset
    from bfm.data.visual_replay import VisualReplayBuffer
    from test_vision import mock_config

    replay = VisualReplayBuffer(SharpaDataset(visual_manifest, observation_profile="vision_proprio_v1"))
    model_config = ModelConfig(state_dim=16, action_dim=26, latent_dim=4, hidden_dim=16,
                               observation_profile="vision_proprio_v1", vision=mock_config(),
                               num_forward_networks=1, policy_distribution="censored_gaussian")
    agent = FBAgent(model_config, TrainConfig(actor_objective="advantage_weighted"))
    batch = replay.sample_transitions(4)
    x = agent.model.encode_observation(batch["observation"])
    z = agent.model.sample_z(4).requires_grad_()
    actions = batch["action"].requires_grad_()
    before = {name: p.clone() for name, p in agent.model.named_parameters()}
    metrics = agent.update_actor(x, z, encoded=True, recorded_actions=actions)
    for name, p in agent.model.named_parameters():
        if not name.startswith("actor."):
            assert p.grad is None and torch.equal(p, before[name])
    assert any(not torch.equal(p, before[name]) for name, p in agent.model.named_parameters()
               if name.startswith("actor."))
    assert all(p.grad is None for network in (agent.target_F, agent.target_B, agent.target_fusion)
               for p in network.parameters())
    assert z.grad is actions.grad is None
    assert all(torch.isfinite(value) for value in metrics.values())


def test_existing_presets_are_complete_and_keep_branch_settings():
    root = Path(__file__).resolve().parents[2] / "configs" / "fb"
    demonstration_presets = []
    base = yaml.safe_load((root/"vision_offline.yaml").read_text())
    for mode in ("random", "future_state", "episode"):
        cfg = yaml.safe_load((root/f"fb_aw_{mode}_offline.yaml").read_text())
        assert cfg["train"]["latent_sampling"]["mode"] == mode
        assert cfg["vision"] == base["vision"]
        assert all(cfg["model"][key] == base["model"][key]
                   for key in ("state_dim", "action_dim", "latent_dim", "hidden_dim", "hidden_layers"))
        settings = TrainConfig(**cfg["train"])
        model = ModelConfig(**cfg["model"], observation_profile=cfg["observation_profile"], vision=cfg["vision"])
        settings.validate_model(model)
        assert model.num_forward_networks == 1 and model.policy_distribution == "censored_gaussian"
        assert settings.actor_objective == "advantage_weighted"
        if mode == "random":
            assert settings.advantage_weighting.weighting == "wis"
            assert settings.advantage_weighting.policy_samples == 16
            assert settings.advantage_weighting.normalize_advantage
        else:
            assert settings.advantage_weighting.weighting == "iwis"
            cfg["train"]["latent_sampling"].pop("mode")
            demonstration_presets.append(cfg)
    assert demonstration_presets[0] == demonstration_presets[1]


def aw_config(cfg, mode, heads=1):
    return {**cfg, "model": {**cfg["model"], "num_forward_networks": heads,
                             "policy_distribution": "censored_gaussian"},
            "train": {"actor_objective": "advantage_weighted",
                      "advantage_weighting": {"policy_samples": 3},
                      "latent_sampling": {"mode": mode, "episode_refresh_interval": 2}}}


@pytest.mark.parametrize("mode,heads", [("random", 1), ("future_state", 1), ("episode", 1), ("random", 2)])
def test_visual_aw_training_validation_and_exact_resume(experiment, tmp_path, mode, heads):
    _, cfg = experiment
    cfg = aw_config(cfg, mode, heads)
    full = train({**cfg, "training_steps": 4})
    split = {**cfg, "training_steps": 2, "output_dir": str(tmp_path/"resumed")}
    checkpoint = train(split)
    resumed = train({**split, "training_steps": 4}, resume=checkpoint)
    a, b = load_payload(full), load_payload(resumed)
    for key in ("model", "target_F", "target_B", "target_fusion", "fb_optimizer", "actor_optimizer",
                "replay_rng", "rng", "train_config", "model_config"):
        assert_equal(a[key], b[key])
    if "latent_sampler" in a:
        sa, sb = [payload["latent_sampler"].copy() for payload in (a, b)]
        sa.pop("refresh_time", None)
        sb.pop("refresh_time", None)
        assert_equal(sa, sb)
    model, _ = load_model(full)
    assert len(model.forwards) == heads
    assert model.cfg.policy_distribution == "censored_gaussian"
    assert a["train_config"]["actor_objective"] == "advantage_weighted"
    logs = records(full.with_name("metrics.jsonl"))
    assert logs[-1]["aw/actor_loss"] == logs[-1]["actor_loss"]
    assert 0 < logs[-1]["aw/effective_sample_fraction"] <= 1
    aw_tags = {key for key in logs[-1] if key.startswith("aw/")}
    events = EventAccumulator(str(full.parent/"tensorboard")).Reload().Tags()["scalars"]
    assert aw_tags <= set(events)
    heldout = records(full.with_name("validation_metrics.jsonl"))
    assert "normalized_action_mse" in heldout[-1] and "fb_loss" in heldout[-1]
    bad = copy.deepcopy(split)
    bad["model"]["num_forward_networks"] = 3 - heads
    with pytest.raises(ValueError, match="Resume Forward Network count"):
        train({**bad, "training_steps": 5}, resume=resumed)
    bad = copy.deepcopy(split)
    bad["train"]["actor_objective"] = "fb"
    with pytest.raises(ValueError, match="Resume actor objective"):
        train({**bad, "training_steps": 5}, resume=resumed)


def test_aw_analysis_task_binding_and_deterministic_runtime(experiment, monkeypatch):
    manifest, cfg = experiment
    path = train({**aw_config(cfg, "random"), "training_steps": 1})
    result = analyze_experiment(path.parent, clusters=2, batch_size=3)
    assert all(row["status"] == "completed" for row in result["stages"].values()), result["stages"]
    runtime = VisualRuntime(path.with_name("best.pt"))
    task_file = path.parent / "analysis/best/task_z/task_z.pt"
    runtime.load_task(task_file, require_bound=True)

    from bfm.data.sharpa import SharpaDataset
    from bfm.data.visual_replay import VisualReplayBuffer

    monkeypatch.undo()
    replay = VisualReplayBuffer(SharpaDataset(manifest, observation_profile="vision_proprio_v1"))
    obs = replay.observations([0])
    rng = torch.get_rng_state()
    first = runtime.act({name: value[0] for name, value in obs.items()})
    second = runtime.act({name: value[0] for name, value in obs.items()})
    assert torch.equal(first, second) and first.shape == (26,) and (first.abs() <= 1).all()
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("heads", [1, 2])
def test_vanilla_cpu_and_legacy_checkpoint_defaults(manifest, tmp_path, heads):
    cfg = {"dataset_manifest": str(manifest), "output_dir": str(tmp_path/"vanilla"),
           "batch_size": 3, "training_steps": 2, "checkpoint_interval": 2,
           "model": {"hidden_dim": 8, "latent_dim": 3, "num_forward_networks": heads}}
    checkpoint = train(cfg)
    model, payload = load_model(checkpoint)
    assert len(model.forwards) == heads and model.cfg.policy_distribution == "legacy"
    assert not any(key.startswith("aw/") for key in records(checkpoint.with_name("metrics.jsonl"))[-1])
    if heads == 2:
        for key in ("num_forward_networks", "policy_distribution"):
            del payload["model_config"][key]
        for key in ("actor_objective", "advantage_weighting"):
            del payload["train_config"][key]
        torch.save(payload, checkpoint)
        model, payload = load_model(checkpoint)
        assert len(model.forwards) == 2
        data = BFMDataset(manifest)
        replay = BFMReplayBuffer(data.episodes)
        agent = FBAgent(ModelConfig(hidden_dim=8, latent_dim=3), TrainConfig())
        resume_agent(payload, agent, replay, data)
        assert agent.step == 2
        assert math.isfinite(agent.update(replay.sample_transitions(3))["actor_loss"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable for FB-AW smoke test")
def test_aw_cuda_smoke(manifest):
    data = BFMDataset(manifest)
    replay = BFMReplayBuffer(data.episodes)
    agent = FBAgent(ModelConfig(hidden_dim=16, latent_dim=4, num_forward_networks=1,
                               policy_distribution="censored_gaussian"),
                    TrainConfig(actor_objective="advantage_weighted"), "cuda")
    metrics = agent.update(replay.sample_transitions(4))
    assert math.isfinite(metrics["aw/actor_loss"])
