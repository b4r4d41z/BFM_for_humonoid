"""Independent visual fusion, normalized actor weighting and absolute-step scheduling."""
import copy
import sys
from pathlib import Path

import pytest
import torch

from bfm.fb.advantage_weighting import AdvantageWeightingConfig, advantage_weights, weighted_actor_loss
from bfm.fb.agent import FBAgent, TrainConfig, checked_step
from bfm.fb.checkpoint import load_model, load_payload
from bfm.fb.latents import episode_embeddings, save_task
from bfm.fb.losses import fb_loss
from bfm.fb.model import ModelConfig
from bfm.fb.runtime import VisualRuntime
from bfm.fb.trainer import train
from tools import train_from_zarr

from test_experiment_pipeline import assert_equal, experiment, records
from test_sharpa import source
from test_vision import mock_config

ROOT = Path(__file__).resolve().parents[2]


def agent(separate=True, heads=1, **aw):
    return FBAgent(ModelConfig(state_dim=16, action_dim=26, latent_dim=4, hidden_dim=16,
                               observation_profile='vision_proprio_v1', vision=mock_config(),
                               policy_distribution='censored_gaussian', num_forward_networks=heads,
                               separate_actor_fusion=separate),
                   TrainConfig(actor_objective='advantage_weighted', advantage_weighting=aw))


def raw_batch():
    def observation():
        return {'proprio': torch.randn(5, 116), **{c: torch.randint(256, (5, 14, 14, 3), dtype=torch.uint8)
                                                  for c in ('head', 'left_wrist', 'right_wrist')}}
    return {'observation': observation(), 'next_observation': observation(), 'action': torch.rand(5, 26)*2-1,
            'terminated': torch.tensor([0, 1, 0, 0, 1], dtype=torch.bool), 'duration': torch.full((5,), .1)}


@pytest.mark.parametrize('bad', [-.1, 1.01, True, float('nan'), float('inf'), '.3'])
def test_invalid_alpha(bad):
    with pytest.raises(ValueError, match='mixture_alpha'):
        AdvantageWeightingConfig(mixture_alpha=bad)


@pytest.mark.parametrize('field,value', [('warmup_steps', -1), ('transition_steps', True),
                                          ('warmup_steps', 1.5), ('diagnose_uniform_weights', 1)])
def test_invalid_schedule(field, value):
    with pytest.raises(ValueError, match=field):
        AdvantageWeightingConfig(**{field: value})


def test_schedule_and_defaults():
    defaults = AdvantageWeightingConfig()
    assert not ModelConfig().separate_actor_fusion and defaults.alpha_for_update(0) == 1
    for warm, ramp, expected in [(2, 2, [0, 0, .15, .3, .3]), (0, 2, [.15, .3, .3, .3, .3]),
                                 (2, 0, [0, 0, .3, .3, .3]), (0, 0, [.3]*5)]:
        config = AdvantageWeightingConfig(mixture_alpha=.3, warmup_steps=warm, transition_steps=ramp)
        assert [config.alpha_for_update(step) for step in range(5)] == pytest.approx(expected)
    with pytest.raises(ValueError, match='vision_proprio_v1'):
        ModelConfig(separate_actor_fusion=True)
    with pytest.raises(ValueError, match='boolean'):
        ModelConfig(separate_actor_fusion=1)
    with pytest.raises(ValueError, match='actor_objective'):
        TrainConfig(advantage_weighting={'warmup_steps': 10})


@pytest.mark.parametrize('kind', ['wis', 'iwis'])
@pytest.mark.parametrize('alpha', [0., .3, .5, 1.])
def test_mixture_matches_normalized_reference(monkeypatch, kind, alpha):
    model = agent().model
    fb_state, policy_state = torch.randn(5, 16, requires_grad=True), torch.randn(5, 16, requires_grad=True)
    z = model.sample_z(5).requires_grad_()
    actions = torch.rand(5, 26)*2-1
    q = torch.tensor([-.4, 500., 2., .01, -10.])
    config = AdvantageWeightingConfig(weighting=kind, mixture_alpha=alpha)
    def fixed(_m, states, latent, recorded, count, *, actor_states):
        assert alpha > 0 and torch.equal(actor_states, policy_state) and torch.equal(states, fb_state)
        return q, torch.zeros_like(q), actions[:, None]
    monkeypatch.setattr('bfm.fb.advantage_weighting.estimate_advantage', fixed)
    loss, _, metrics = weighted_actor_loss(model, fb_state, z, actions, config, actor_states=policy_state,
                                           diagnostics=True)
    weights = (1-alpha)/len(q) + alpha*advantage_weights(q.double(), config)
    assert weights.sum().item() == pytest.approx(1.)
    likelihood = model.actor.log_prob(policy_state, z, actions)
    torch.testing.assert_close(loss, -(weights*likelihood).sum())
    assert metrics['aw/final_effective_sample_size'] == pytest.approx(1/weights.square().sum())
    assert metrics['aw/final_weight_entropy'] == pytest.approx(torch.special.entr(weights).sum())
    assert ('aw/original_loss' in metrics) == (alpha > 0)
    loss.backward()
    assert policy_state.grad.norm() > 0 and z.grad is fb_state.grad is None


def test_uniform_diagnostics_do_not_perturb_rng_or_loss():
    a = agent(mixture_alpha=0., diagnose_uniform_weights=True)
    states, z = torch.randn(6, 16), a.model.sample_z(6)
    args = (a.model, states, z, torch.rand(6,26), a.cfg.advantage_weighting)
    rng = torch.get_rng_state()
    plain, samples, _ = weighted_actor_loss(*args, actor_states=states)
    diagnostic, _, metrics = weighted_actor_loss(*args, actor_states=states, diagnostics=True)
    assert torch.equal(plain, diagnostic) and samples is None and 'aw/original_loss' in metrics
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize('heads', [1, 2])
def test_optimizer_ownership_gradient_paths_and_bootstrap(heads, monkeypatch):
    a = agent(heads=heads)
    m = a.model
    assert_equal(m.actor_fusion.state_dict(), m.observation_encoder.fusion.state_dict())
    assert {id(p) for p in a.fb_parameters}.isdisjoint(id(p) for p in a.actor_parameters)
    assert set(a.actor_optimizer.param_groups[0]['params']) == set(m.actor.parameters()) | set(m.actor_fusion.parameters())
    assert set(a.fb_optimizer.param_groups[0]['params']) == (set(m.forwards.parameters()) | set(m.backward.parameters())
                                                             | set(m.observation_encoder.fusion.parameters()))
    batch = raw_batch()
    with torch.no_grad():
        m.actor_fusion.fuse[-1].bias.add_(2)
        a.target_fusion.fuse[-1].bias.sub_(1)
        prepared = m.prepare_observation(batch['next_observation'])
        next_actor, next_target = m.actor_fusion(*prepared), a.target_fusion(*prepared)
    actor_calls, target_calls = [], []
    hook = m.actor.register_forward_pre_hook(lambda _, args: actor_calls.append(args[0].detach().clone()))
    target_hook = a.target_F[0].register_forward_pre_hook(lambda _, args: target_calls.append(args[0][:, :16]))
    prior = [p.clone() for p in a.actor_parameters]
    loss, _, _ = a._fb_batch(batch, .1)
    checked_step(loss, a.fb_optimizer, a.fb_parameters, 10)
    hook.remove()
    target_hook.remove()
    torch.testing.assert_close(actor_calls[0], next_actor)
    torch.testing.assert_close(target_calls[0], next_target)
    assert all(p.grad is None and torch.equal(p, old) for p, old in zip(a.actor_parameters, prior))
    assert any(p.grad.norm() > 0 for p in m.observation_encoder.fusion.parameters())
    prior = [p.clone() for p in a.fb_parameters]
    with torch.no_grad():
        prepared = m.prepare_observation(batch['observation'])
        fb_state, actor_state = m.observation_encoder.fusion(*prepared), m.actor_fusion(*prepared)
    original_forward = m.forward_encoded
    def check_q(states, actions, z):
        assert not torch.is_grad_enabled()
        torch.testing.assert_close(states, fb_state.repeat_interleave(len(states)//len(fb_state), dim=0))
        return original_forward(states, actions, z)
    monkeypatch.setattr(m, 'forward_encoded', check_q)
    original_sample = m.actor.sample_n
    def sample(states, z, count):
        assert not torch.is_grad_enabled()
        torch.testing.assert_close(states, actor_state)
        return original_sample(states, z, count)
    monkeypatch.setattr(m.actor, 'sample_n', sample)
    metrics = a.update_actor(batch['observation'], m.sample_z(5), recorded_actions=batch['action'], diagnostics=True)
    assert all(p.grad is None and torch.equal(p, old) for p, old in zip(a.fb_parameters, prior))
    assert metrics['actor/fusion_gradient_norm'] > 0 and metrics['actor/head_gradient_norm'] > 0
    assert all(p.grad is None for p in a.target_fusion.parameters())


def test_fb_diagnostic_definitions_and_z_sensitivity():
    a = agent()
    batch = raw_batch()
    seen = []
    handle = a.model.observation_encoder.backbone.register_forward_hook(lambda *_: seen.append(1))
    pair = a.model.sample_z(2)
    metrics = a.fb_diagnostics(batch, policy_dt=.1, z=a.model.sample_z(5), sensitivity_z=pair)
    handle.remove()
    # 15 camera frames fit the mock encoder's feature batch; each endpoint batch is encoded once.
    assert len(seen) == 2
    with torch.no_grad():
        acts = [a.model.act(batch['observation'], z.expand(5,-1)) for z in pair]
    assert metrics['actor/z_action_rms'] == pytest.approx((acts[0]-acts[1]).square().mean().sqrt().item())
    b = torch.eye(3)*3**.5
    f = torch.ones(1,3,3)
    _, metrics = fb_loss(f, b, 2*f, b, torch.ones(3,1), diagnostics=True)
    assert metrics['backward/moment_identity_rms'] < 1e-6
    assert metrics['backward/effective_rank'] == pytest.approx(3)
    assert metrics['fb/prediction_rms'] == pytest.approx(3**.5)
    assert metrics['fb/td_target_rms'] == pytest.approx(2*3**.5)
    assert metrics['fb/relative_td_residual'] == pytest.approx(.5)


VARIANTS = [(False, 1., 0, 0), (False, 0., 0, 0), (True, 1., 0, 0), (True, 0., 0, 0),
            (True, .3, 0, 0), (True, .3, 1, 2)]


def settings(cfg, separate, alpha, warm, ramp, latent='random'):
    cfg = copy.deepcopy(cfg)
    cfg['training_steps'] = 3
    cfg['model'].update(policy_distribution='censored_gaussian', num_forward_networks=1,
                        separate_actor_fusion=separate)
    cfg['train'] = dict(actor_objective='advantage_weighted', latent_sampling={'mode': latent},
                        advantage_weighting=dict(weighting='wis', mixture_alpha=alpha,
                                                 warmup_steps=warm, transition_steps=ramp))
    return cfg


@pytest.mark.parametrize('variant', VARIANTS)
def test_cached_visual_ablations(experiment, variant):
    _, cfg = experiment
    cfg = settings(cfg, *variant)
    path = train(cfg)
    model, payload = load_model(path)
    assert (model.actor_fusion is not None) == variant[0]
    rows = records(path.with_name('metrics.jsonl'))
    assert [r['aw/mixture_alpha'] for r in rows] == pytest.approx([0, .15, .3] if variant[-1] else [variant[1]]*3)
    assert payload['clip_counts']['updates'] == 3
    for row in rows:
        assert row['fb/fusion_gradient_norm'] > 0 and 0 <= row['fb/clip_frequency'] <= 1
        assert row['actor/head_gradient_norm'] > 0 and 0 <= row['actor/clip_frequency'] <= 1
        assert ('actor/fusion_gradient_norm' in row) == variant[0]
        assert row['actor_loss'] == row['aw/actor_loss']
    val = records(path.with_name('validation_metrics.jsonl'))[-1]
    assert 'fb/relative_td_residual' in val and 'normalized_action_mse' in val
    assert val['aw/mixture_alpha'] == rows[-1]['aw/mixture_alpha']


@pytest.mark.parametrize('interruption', [1, 2])
def test_resume_warmup_and_ramp(experiment, tmp_path, interruption):
    _, cfg = experiment
    cfg = settings(cfg, True, .3, 1, 2, 'future_state')
    full = load_payload(train(cfg))
    cfg['output_dir'] = str(tmp_path/'resumed')
    ckpt = train(dict(cfg, training_steps=interruption))
    resumed = load_payload(train(cfg, resume=ckpt))
    for key in ['model', 'fb_optimizer', 'actor_optimizer', 'target_F', 'target_B', 'target_fusion',
                'rng', 'replay_rng', 'step', 'clip_counts']:
        assert_equal(full[key], resumed[key])
    cfg['training_steps'] += 1
    changed = copy.deepcopy(cfg)
    changed['model']['separate_actor_fusion'] = False
    with pytest.raises(ValueError, match='Resume architecture'):
        train(changed, resume=ckpt)
    cfg['train']['advantage_weighting']['warmup_steps'] = 0
    with pytest.raises(ValueError, match='Resume actor objective'):
        train(cfg, resume=ckpt)


def test_checkpoint_task_and_runtime_encoder_routing(experiment, tmp_path, monkeypatch):
    manifest, cfg = experiment
    path = train(settings(cfg, True, .3, 1, 2))
    runtime = VisualRuntime(path)
    def forbidden(*args):
        raise AssertionError('Actor fusion used while computing task embeddings')
    with monkeypatch.context() as patch:
        patch.setattr(runtime.model.actor_fusion, 'forward', forbidden)
        episodes = episode_embeddings(runtime, manifest, batch_size=3)
        task = tmp_path/'task_z.pt'
        save_task(runtime, episodes, task)
        runtime.load_task(task, require_bound=True)
    monkeypatch.undo()  # Permit the mock RGB backbone for runtime.
    obs = raw_batch()['observation']
    obs = {key: value[:1] for key, value in obs.items()}
    def no_fb(*args):
        raise AssertionError('policy path used FB fusion')
    monkeypatch.setattr(runtime.model.observation_encoder.fusion, 'forward', no_fb)
    torch.testing.assert_close(runtime.act(obs), runtime.model.act(obs, runtime.z)[0])
    assert 'actor_fusion.fuse.0.weight' in load_payload(path)['model']


def test_legacy_visual_aw_checkpoint_defaults(experiment, tmp_path):
    from bfm.data.sharpa import SharpaDataset
    from bfm.data.visual_replay import VisualReplayBuffer
    from bfm.fb.checkpoint import resume_agent

    manifest, cfg = experiment
    cfg = settings(cfg, False, 1., 0, 0)
    path = train(cfg)
    model, payload = load_model(path)
    del payload['model_config']['separate_actor_fusion']
    for key in ('mixture_alpha', 'warmup_steps', 'transition_steps', 'diagnose_uniform_weights'):
        del payload['train_config']['advantage_weighting'][key]
    del payload['clip_counts']
    legacy = tmp_path/'legacy.pt'
    torch.save(payload, legacy)
    loaded, _ = load_model(legacy)
    assert loaded.actor_fusion is None
    assert_equal(loaded.state_dict(), model.state_dict())
    data = SharpaDataset(manifest, observation_profile=loaded.cfg.observation_profile)
    reused = FBAgent(loaded.cfg, TrainConfig(**payload['train_config']), initialize_pretrained=False)
    reused.clip_counts = {'updates': 9, 'fb': 2, 'actor': 1}
    resume_agent(payload, reused, VisualReplayBuffer(data), data)
    assert reused.clip_counts == {'updates': 0, 'fb': 0, 'actor': 0}
    assert load_payload(train(dict(cfg, training_steps=4), resume=legacy))['clip_counts']['updates'] == 1


def test_ablation_cli_override_only_requested_fields(experiment, monkeypatch):
    manifest, _ = experiment
    received = []
    monkeypatch.setattr('bfm.fb.trainer.train', lambda config, **kw: received.append(config))
    args = ['train_from_zarr.py', str(manifest.parent), '--config', str(ROOT/'configs/fb/fb_aw_random_offline.yaml')]
    for separate, alpha, warm, ramp in VARIANTS:
        options = ['--separate-actor-fusion' if separate else '--no-separate-actor-fusion',
                   '--mixture-alpha', str(alpha), '--aw-warmup-steps', str(warm), '--aw-transition-steps', str(ramp)]
        monkeypatch.setattr(sys, 'argv', args + options)
        train_from_zarr.main()
        cfg = received[-1]
        assert cfg['model']['separate_actor_fusion'] == separate
        aw = TrainConfig(**cfg['train']).advantage_weighting
        assert (aw.mixture_alpha, aw.warmup_steps, aw.transition_steps) == (alpha, warm, ramp)
        assert cfg['train']['latent_sampling']['mode'] == 'random'
        assert cfg['training_steps'] == 300000 and cfg['batch_size'] == 128
    monkeypatch.setattr(sys, 'argv', args + ['--latent-mode', 'future_state'])
    train_from_zarr.main()
    assert received[-1]['train']['latent_sampling']['mode'] == 'future_state'


@pytest.mark.parametrize('latent', ['episode', 'global_mixed'])
def test_cached_reference_modes_with_separate_fusion(experiment, latent):
    _, cfg = experiment
    cfg = settings(cfg, True, .3, 1, 1, latent)
    payload = load_payload(train(cfg))
    assert payload['train_config']['latent_sampling']['mode'] == latent
    assert payload['latent_sampler']['episode_ids'] == ['store0', 'store1', 'store2']
    assert payload['step'] == 3


def test_separate_vanilla_policy_updates_only_its_parameters():
    a = FBAgent(agent().model.cfg, TrainConfig(actor_objective='fb'))
    batch = raw_batch()
    before = [p.clone() for p in a.fb_parameters]
    stats = a.update_actor(batch['observation'], a.model.sample_z(5), diagnostics=True)
    assert stats['actor/fusion_gradient_norm'] > 0
    assert all(p.grad is None and torch.equal(p, initial) for p, initial in zip(a.fb_parameters, before))
