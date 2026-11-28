"""Small cached visual experiments with held-out validation and analysis."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from bfm.data.feature_cache import build_cache
from bfm.data.sharpa import SharpaDataset
from bfm.data.splits import generate_split
from bfm.fb.checkpoint import load_payload
from bfm.fb.observation import MockBackbone, ObservationEncoder
from bfm.fb.runtime import checkpoint_digest
from bfm.fb.trainer import train
from bfm.fb.validation import PeriodicValidation
from tools.analyze_experiment import analyze_experiment
from tools.evaluate_from_zarr import evaluate

from test_real_audit import multi_manifest
from test_sharpa import source
from test_vision import mock_config

PROFILE = 'vision_proprio_v1'


@pytest.fixture
def experiment(source, tmp_path, monkeypatch):
    raw = tmp_path / 'dataset'
    raw.mkdir()
    manifest = multi_manifest(source, raw, [
        ('train', True), ('train', True), ('train', True),
        ('train', False), ('validation', True), ('test', True),
    ])
    dataset = SharpaDataset(manifest, split='all', observation_profile=PROFILE)
    build_cache(dataset, ObservationEncoder(mock_config()), raw/'feature_cache')

    def forbidden(*_args):
        raise AssertionError('Cached validation and analysis must not run DINO')

    monkeypatch.setattr(MockBackbone, 'forward', forbidden)
    cfg = dict(dataset_schema='sharpa_v3', dataset_manifest=str(manifest), output_dir=str(tmp_path/'run'),
               observation_profile=PROFILE, vision=mock_config(), batch_size=3, training_steps=5,
               checkpoint_interval=2, logging_interval=1, reference_count=4,
               model={'hidden_dim': 16, 'latent_dim': 4},
               validation={'enabled': True, 'interval': 2, 'batch_size': 3})
    return manifest, cfg


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def assert_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for entry, expected in zip(a, b):
            assert_equal(entry, expected)
    else:
        assert a == b


def test_periodic_validation_is_deterministic_and_preserves_training(experiment, tmp_path):
    _, cfg = experiment
    checkpoint = train(cfg)
    run = checkpoint.parent
    disabled = train({**cfg, 'validation': {'enabled': False}, 'output_dir': str(tmp_path/'disabled')})
    for key in ('model', 'target_F', 'target_B', 'target_fusion', 'fb_optimizer', 'actor_optimizer',
                'rng', 'replay_rng', 'step', 'reference_states'):
        assert_equal(load_payload(checkpoint)[key], load_payload(disabled)[key])
    assert records(run/'metrics.jsonl') == records(disabled.parent/'metrics.jsonl')
    assert not (disabled.parent/'best.pt').exists()
    assert not (disabled.parent/'validation_metrics.jsonl').exists()

    logged = records(run/'validation_metrics.jsonl')
    assert [row['step'] for row in logged] == [2, 4, 5]
    for row in logged:
        assert row['subset'] == 'validation'
        assert row['reference_episode_ids'] == ['store0', 'store1', 'store2']
        assert [episode['episode_id'] for episode in row['episodes']] == ['store4']
        assert all(torch.isfinite(torch.tensor(row[key])) for key in
                   ('normalized_action_mse', 'normalized_action_mae', 'fb_loss', 'left_hand_mae'))
    assert load_payload(checkpoint)['training_episode_ids'] == ['store0', 'store1', 'store2', 'store3']
    best = min(logged, key=lambda row: row['normalized_action_mse'])
    metadata = json.loads((run/'checkpoint_selection.json').read_text())
    assert metadata['best_training_step'] == best['step'] == load_payload(run/'best.pt')['step']
    assert metadata['best_validation_score'] == best['normalized_action_mse']
    scalar_tags = EventAccumulator(str(run/'tensorboard')).Reload().Tags()['scalars']
    for tag in ('action_mse', 'action_mae', 'left_arm_mae', 'right_arm_mae', 'left_hand_mae',
                'right_hand_mae', 'episode_count', 'transition_count', 'fb_loss'):
        assert f'validation/{tag}' in scalar_tags


def test_resume_retains_the_actual_best_checkpoint(experiment, monkeypatch):
    _, cfg = experiment
    real = PeriodicValidation.evaluate

    def scored(self, agent):
        before = real(self, agent)
        assert before == real(self, agent)
        return {**before, 'normalized_action_mse': {1: .4, 2: .3, 3: .5, 4: .1}[agent.step]}

    monkeypatch.setattr(PeriodicValidation, 'evaluate', scored)
    cfg['validation']['interval'] = 1
    last = train({**cfg, 'training_steps': 2})
    best = last.with_name('best.pt')
    first_digest = checkpoint_digest(best)
    train({**cfg, 'training_steps': 3}, resume=last)
    assert checkpoint_digest(best) == first_digest
    assert load_payload(last)['checkpoint_selection']['best_training_step'] == 2
    train({**cfg, 'training_steps': 4}, resume=last)
    assert load_payload(best)['step'] == 4
    assert load_payload(last)['checkpoint_selection']['best_validation_score'] == .1


def test_validation_requires_subset_and_successful_train(experiment):
    manifest, cfg = experiment
    generate_split(manifest, count=(5, 0, 1))
    with pytest.raises(ValueError, match='No validation episodes'):
        train(cfg)
    with pytest.raises(ValueError, match='successful Train'):
        train({**cfg, 'outcome': 'failed'})


def test_automated_analysis_checkpoint_binding_and_optional_stages(experiment):
    manifest, cfg = experiment
    last = train({**cfg, 'training_steps': 2})
    run = last.parent
    best_digest = checkpoint_digest(run/'best.pt')
    selection_before = (run/'checkpoint_selection.json').read_bytes()
    report = analyze_experiment(run, clusters=2, batch_size=3)
    expected = {'inputs', 'global_task_z', 'episode_z', 'clusters', 'pca', 'frequency',
                'reward_weighted_z', 'reward_comparison', 'test_evaluation', 'training_curves'}
    assert set(report['stages']) == expected
    assert all(row['status'] == 'completed' for row in report['stages'].values()), report['stages']
    output = run/'analysis/best'
    for relative in ('task_z/reference_embeddings.pt', 'latent_analysis/episode_z.pt',
                     'cluster_analysis/cluster_0_task_z.pt', 'frequency_analysis/frequency_heatmap.svg',
                     'reward_analysis/reward_diagnostics.json'):
        assert (output/relative).is_file()
    task = output/'task_z/task_z.pt'
    saved = torch.load(task, weights_only=True)
    assert saved['checkpoint_sha256'] == best_digest
    test_report = json.loads((output/'evaluation/test_metrics.json').read_text())
    assert test_report['subset'] == 'test' and test_report['episode_count'] == 1
    assert test_report['episodes'][0]['episode_id'] == 'store5'
    assert [ref['episode_id'] for ref in test_report['task_references']] == ['store0', 'store1', 'store2']
    assert evaluate(run/'best.pt', manifest, task, split='validation')['episodes'][0]['episode_id'] == 'store4'

    other = analyze_experiment(run, checkpoint='last', clusters=5, annotations=run/'missing.json')
    assert other['stages']['clusters']['status'] == other['stages']['reward_weighted_z']['status'] == 'skipped'
    assert other['stages']['test_evaluation']['status'] == 'completed'
    assert (run/'analysis/last/analysis_report.json').is_file()
    assert (run/'checkpoint_selection.json').read_bytes() == selection_before
    assert checkpoint_digest(run/'best.pt') == best_digest
    with pytest.raises(FileExistsError, match='--overwrite'):
        analyze_experiment(run)
    with pytest.raises(FileNotFoundError, match='best.pt'):
        analyze_experiment(run/'missing')

    generate_split(manifest, count=(4, 1, 1), seed=18)
    invalid = analyze_experiment(run, overwrite=True)
    assert invalid['stages']['inputs']['status'] == 'failed'
    assert invalid['stages']['test_evaluation']['status'] == 'skipped'
    assert list((run/'analysis').glob('best.previous-*'))


@pytest.mark.parametrize('tool', ['prepare_dataset', 'train_from_zarr', 'analyze_experiment', 'evaluate_from_zarr'])
def test_pipeline_cli_help(tool):
    path = Path(__file__).resolve().parents[2] / 'tools' / f'{tool}.py'
    result = subprocess.run([sys.executable, str(path), '--help'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_action_metrics_weight_transitions_and_use_contract_groups():
    from types import SimpleNamespace

    from bfm.contracts.sharpa import GROUPS
    from bfm.fb.offline_evaluation import action_metrics

    predicted = torch.zeros(3, 26)
    predicted[0, GROUPS['left_arm']] = 1
    predicted[1:, GROUPS['right_hand']] = .5
    data = SimpleNamespace(ids=['short', 'long'], roots=[{'action': [None]}, {'action': [None, None]}])
    replay = SimpleNamespace(dataset=data, data={'action': torch.zeros_like(predicted)}, observations=lambda rows: rows)
    model = SimpleNamespace(cfg=SimpleNamespace(action_dim=26),
                            act=lambda rows, z, deterministic: predicted[rows])
    metrics = action_metrics(model, replay, torch.zeros(1, 4), batch_size=1)
    assert metrics['normalized_action_mse'] == pytest.approx((7 + 2*6*.25) / (3*26))
    assert metrics['left_arm_mae'] == pytest.approx(1/3)
    assert metrics['right_hand_mae'] == pytest.approx(1/3)
    assert not metrics['right_arm_mae'] and not metrics['left_hand_mae']
    assert metrics['episodes'][0]['left_arm_mae'] == 1
    assert metrics['episodes'][1]['right_hand_mae'] == .5
