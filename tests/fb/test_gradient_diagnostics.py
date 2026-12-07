"""Exercise the audit against a restored cached visual checkpoint."""
import copy
import csv
import hashlib
import json
import sys

import pytest
import torch

from bfm.fb.losses import fb_loss
from bfm.fb.trainer import train
from tools import diagnose_fb_gradients as diagnostic
from test_experiment_pipeline import assert_equal, experiment
from test_sharpa import source


def test_fb_gradients_match_closed_form():
    torch.manual_seed(17)
    n, d = 7, 3
    f, tf = [torch.randn(2, n, d, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    b, tb = [torch.randn(n, d, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    disc = torch.linspace(0, .99, n, dtype=f.dtype)[:, None]
    weight = .7
    loss, terms = fb_loss(f, b, tf, tb, disc, ortho_coef=weight)
    grads = diagnostic.component_gradients(loss, terms, [f, b], weight)
    with torch.no_grad():
        targets = (tf @ tb.T).mean(0)
        td = f @ b.T - disc * targets
        td.diagonal(dim1=-2, dim2=-1).zero_()
        gram = b @ b.T
        gram.fill_diagonal_(0)
        scale = n * (n-1)
        expected = {
            'off_diagonal': (td @ b / scale, (td.transpose(-2, -1) @ f).sum(0) / scale),
            'diagonal': (-b.expand_as(f)/n, -f.sum(0)/n),
            'orthogonality': (torch.zeros_like(f), weight * (2*gram @ b/scale - 2*b/n)),
        }
        for name, pair in expected.items():
            for actual, want in zip(grads[name], pair):
                torch.testing.assert_close(actual, want, rtol=0, atol=1e-12)
        for index, actual in enumerate(grads['total']):
            torch.testing.assert_close(actual, sum(pair[index] for pair in expected.values()), rtol=0, atol=1e-12)
    assert tf.grad is tb.grad is f.grad is b.grad is None


def test_adam_trials_restore_parameters_and_moments():
    agent = diagnostic.FBAgent(diagnostic.ModelConfig(hidden_dim=8, latent_dim=3), diagnostic.TrainConfig())
    params, optimizer = agent.fb_parameters, agent.fb_optimizer
    for p in params:
        p.grad = torch.ones_like(p)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    weights = [p.clone() for p in params]
    state = copy.deepcopy(optimizer.state_dict())
    gradient = tuple(torch.full_like(p, .5) for p in params)
    row = {}
    diagnostic.adam_trials(agent, gradient, diagnostic.parameter_groups(agent), [0., .1], [1.], row)
    assert row['adam/clip=0/scale=1/fb/post'] == pytest.approx(row['adam/clip=0/scale=1/pre'])
    assert row['adam/clip=0.1/scale=1/fb/post'] == pytest.approx(.1, rel=1e-5)
    assert row['adam/clip=0.1/scale=1/fb/delta'] > 0
    assert all(torch.equal(p, w) and p.grad is None for p, w in zip(params, weights))
    assert_equal(optimizer.state_dict(), state)


def test_real_cli_100_batches_from_checkpoint(experiment, monkeypatch):
    _, cfg = experiment
    cfg['training_steps'] = 1
    cfg['validation']['enabled'] = False
    cfg['model']['separate_actor_fusion'] = True
    cfg['train'] = {'latent_sampling': {'mode': 'future_state'}}
    ckpt = train(cfg)
    initial = hashlib.sha256(ckpt.read_bytes()).digest()
    output = ckpt.parent/'gradient_audit'
    monkeypatch.setattr(sys, 'argv', ['diagnose_fb_gradients.py', str(ckpt), '--batches', '100', '--clip', '0',
                                     '1', '--output', str(output), '--expect-run-id', ckpt.parent.name])
    diagnostic.main()
    assert hashlib.sha256(ckpt.read_bytes()).digest() == initial
    result = json.loads((output/'results.json').read_text())
    assert len(result['batches']) == 100 and result['metadata']['model_config']['separate_actor_fusion']
    row = result['batches'][0]
    assert row['gradient/orthogonality/forward'] == 0
    assert row['gradient/total/fusion/camera_projections.head.0'] > 0
    assert 'input/observation/features/head/rms' in row
    assert 'activation/obs/fusion/camera_projections.head.1/saturation' in row
    assert row['cosine/off_diagonal:diagonal/fusion'] is not None
    with (output/'batches.csv').open(newline='') as stream:
        assert len(list(csv.DictReader(stream))) == 100


def test_training_scale_fp32_residual_matches_fp64():
    torch.manual_seed(34)
    f = torch.randn(1, 128, 32) * 11 + 5
    b = torch.randn(128, 32)
    target_f = f + .1 * torch.randn_like(f)
    target_b = b + .1 * torch.randn_like(b)
    discount = torch.full((128, 1), .993322)
    calculations = []
    for dtype in (torch.float32, torch.float64):
        f_fit, b_fit = [x.to(dtype).detach().requires_grad_() for x in (f, b)]
        loss, stats = fb_loss(f_fit, b_fit, target_f.to(dtype), target_b.to(dtype),
                              discount.to(dtype), diagnostics=True)
        grads = torch.autograd.grad(loss, (f_fit, b_fit))
        calculations.append((stats['fb/td_residual_rms'], *(x.double() for x in grads)))
    for x, ref in zip(*calculations):
        torch.testing.assert_close(x, ref, atol=4e-6, rtol=1e-5)
