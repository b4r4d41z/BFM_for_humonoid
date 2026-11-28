"""Episode-level splits and dataset-local features through preparation and consumers."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from bfm.data import mcap
from bfm.data.feature_cache import FeatureCache, build_cache, feature_identity
from bfm.data.sharpa import SharpaDataset
from bfm.data.splits import SUBSETS, episode_counts, generate_split
from bfm.data.visual_replay import VisualReplayBuffer
from bfm.fb.checkpoint import load_payload
from bfm.fb.latents import episode_embeddings, save_task
from bfm.fb.observation import MockBackbone, ObservationEncoder
from bfm.fb.runtime import VisualRuntime
from bfm.fb.trainer import train
from tools import prepare_dataset
from tools.evaluate_from_zarr import evaluate
from test_real_audit import multi_manifest
from test_recordings_workflow import raw
from test_sharpa import source
from test_vision import mock_config


PROFILE = 'vision_proprio_v1'


def test_ratio_count_and_assignment_validation(source, tmp_path):
    manifest = multi_manifest(source, tmp_path)
    assert episode_counts(120) == (96, 12, 12)
    assert episode_counts(5) == (4, 1, 0)
    assert episode_counts(7, ratio=(.5, .25, .25)) == (3, 2, 2)
    for counts in [(2, 1, 0), (4, 0, 1), (-1, 3, 2)]:
        with pytest.raises(ValueError, match='summing to 4'):
            generate_split(manifest, count=counts)
    with pytest.raises(ValueError, match='summing to 1'):
        generate_split(manifest, ratio=(.8, .1, .2))

    path = generate_split(manifest, count=(2, 1, 1), seed=42, dataset_name='orange_left')
    original = path.read_bytes()
    split = json.loads(original)
    assert split['dataset_name'] == 'orange_left'
    assert split['counts'] == dict(zip(SUBSETS, (2, 1, 1)))
    assignment = sum(split['splits'].values(), [])
    assert len(assignment) == len(set(assignment)) == split['total_episodes'] == 4
    assert set(assignment) == {f'store{i}' for i in range(4)}
    assert not set(SharpaDataset(manifest).ids).intersection(split['splits']['test'])
    assert path == generate_split(manifest)

    spec = json.loads(manifest.read_text())
    spec['episodes'].reverse()
    manifest.write_text(json.dumps(spec))
    generate_split(manifest, count=(2, 1, 1), seed=42, replace=True)
    assert path.read_bytes() == original

    split['splits']['test'] = split['splits']['validation']
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match='Stale or invalid'):
        SharpaDataset(manifest)
    generate_split(manifest, count=(2, 1, 1), seed=4, replace=True)
    spec['episodes'].pop()
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='Stale or invalid'):
        SharpaDataset(manifest)
    with pytest.raises(ValueError, match='summing to 3 episodes'):
        generate_split(manifest, count=(2, 1, 1))



def test_shared_cache_and_held_out_consumers(source, tmp_path, monkeypatch):
    manifest = multi_manifest(source, tmp_path)
    full = SharpaDataset(manifest, split='all', observation_profile=PROFILE)
    encoder = ObservationEncoder(mock_config())
    directory = build_cache(full, encoder, tmp_path/'feature_cache')
    index = directory/'index.json'
    current_index = index.read_bytes()
    # Simulate the format of a previously published full-coverage v1 index.
    old_index = dict(version=1, dataset_fingerprint=full.fingerprint,
                     entries=json.loads(current_index)['entries'], feature_identity=feature_identity(encoder))
    split_path = generate_split(manifest, count=(2, 1, 1), seed=4)
    split = json.loads(split_path.read_text())['splits']
    assert len(list((directory/'episodes').glob('*/features.npy'))) == 4
    for subset in SUBSETS:
        data = SharpaDataset(manifest, split=subset, observation_profile=PROFILE)
        assert set(data.ids) == set(split[subset])
        replay = VisualReplayBuffer(data)
        rows = np.arange(replay.offsets[-1] - 1, -1, -1)
        index.write_text(json.dumps(old_index))
        legacy = FeatureCache(directory, data, encoder)
        index.write_bytes(current_index)
        replay.feature_cache = FeatureCache(directory, data, encoder)
        direct = VisualReplayBuffer(data)
        for prefix in ('obs', 'next_obs'):
            expected = encoder.features(direct.observations(rows, prefix))
            observations = replay.observations(rows, prefix)
            torch.testing.assert_close(observations['proprio'], direct.observations(rows, prefix)['proprio'])
            for camera in encoder.cfg.cameras:
                key = f'features/{camera}'
                torch.testing.assert_close(observations[key], expected[camera])
                torch.testing.assert_close(observations[key], legacy.observations(rows, prefix)[key])

    def no_backbone(*args, **kwargs):
        raise AssertionError('Prepared consumers must use cached features')

    monkeypatch.setattr(MockBackbone, 'forward', no_backbone)
    train_data = SharpaDataset(manifest, observation_profile=PROFILE)
    replay = VisualReplayBuffer(train_data)
    cfg = dict(dataset_schema='sharpa_v3', observation_profile=PROFILE, vision=mock_config(),
               dataset_manifest=str(manifest), batch_size=2, training_steps=1, reference_count=30,
               checkpoint_interval=1, model={'hidden_dim': 16, 'latent_dim': 4})
    checkpoint = train({**cfg, 'output_dir': str(tmp_path/'run1')})
    train({**cfg, 'output_dir': str(tmp_path/'run2')})
    saved = load_payload(checkpoint)
    assert set(saved['training_episode_ids']) == set(split['train'])
    torch.testing.assert_close(saved['reference_states'],
                               replay.data['evaluation_state'][saved['reference_indices']])
    states = torch.cat([replay.data['observation'], replay.data['next_observation']]).double()
    torch.testing.assert_close(saved['model']['normalizer.mean'], states.mean(0).float())
    torch.testing.assert_close(saved['model']['normalizer.std'], states.std(0, correction=0).clamp_min(1e-3).float())

    runtime = VisualRuntime(checkpoint)
    assert not runtime.model.observation_encoder.backbone.training
    assert all(not p.requires_grad for p in runtime.model.observation_encoder.backbone.parameters())
    train_episodes = episode_embeddings(runtime, manifest, 3)
    assert {e['episode_id'] for e in train_episodes} == set(split['train'])
    assert {e['episode_id'] for e in episode_embeddings(runtime, manifest, 3, 'validation')} == set(split['validation'])
    with pytest.raises(ValueError, match='train or validation'):
        episode_embeddings(runtime, manifest, split='test')
    with pytest.raises(ValueError, match='not in the train'):
        episode_embeddings(runtime, next(r.store.path for i, r in zip(full.ids, full.roots) if i in split['test']))

    task = tmp_path/'task.pt'
    assert any(e['success'] for e in train_episodes)
    save_task(runtime, train_episodes, task)
    result = evaluate(checkpoint, manifest, task, batch_size=2)
    assert [e['episode_id'] for e in result['episodes']] == split['test']
    assert np.isfinite(result['normalized_action_mse'])
    cache_before = {p: p.stat().st_mtime_ns for p in directory.rglob('*') if p.is_file()}
    root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, str(root/'tools/split_dataset.py'), str(manifest),
                    '--split-count', '2', '1', '1', '--split-seed', '42'], check=True)
    assert index.read_bytes() == current_index
    assert {p: p.stat().st_mtime_ns for p in directory.rglob('*') if p.is_file()} == cache_before
    changed = SharpaDataset(manifest, observation_profile=PROFILE)
    assert changed.ids != train_data.ids
    FeatureCache(directory, changed, encoder)
    with pytest.raises(ValueError, match='overlap'):
        evaluate(checkpoint, manifest, task)


def test_prepare_cli_success_reuse_and_failed_stage(source, tmp_path, monkeypatch, capsys):
    inputs, output = tmp_path/'raw', tmp_path/'prepared'
    for identity in ('a', 'b', 'c'):
        raw(inputs, source, identity)

    def read_fixture(episode):
        records = copy.deepcopy(source[0])
        metadata = json.loads((episode/'episode.json').read_text())
        bag_metadata = yaml.safe_load((episode/'bag/metadata.yaml').read_text())
        return records, metadata, bag_metadata, {}

    monkeypatch.setattr(mcap, 'read_records', read_fixture)
    config = tmp_path/'vision.yaml'
    config.write_text(yaml.safe_dump({'observation_profile': PROFILE, 'vision': mock_config()}))
    arguments = ['prepare_dataset.py', '--input', str(inputs), '--output', str(output),
                 '--contract', 'v3', '--config', str(config), '--device', 'cpu', '--split-count', '1', '1', '1']
    monkeypatch.setattr(sys, 'argv', [*arguments[:-3], '3', '1', '1'])
    with pytest.raises(SystemExit) as exc:
        prepare_dataset.main()
    assert exc.value.code == 1
    assert 'dataset splitting failed' in capsys.readouterr().err
    assert not (output/'split.json').exists()
    assert not (output/'feature_cache').exists()

    monkeypatch.setattr(sys, 'argv', [*arguments, '--batch-size', '0'])
    with pytest.raises(SystemExit) as exc:
        prepare_dataset.main()
    assert exc.value.code == 1
    assert 'DINOv2 feature cache generation failed' in capsys.readouterr().err
    assert (output/'split.json').exists()
    assert not (output/'feature_cache/index.json').exists()

    monkeypatch.setattr(sys, 'argv', arguments)
    prepare_dataset.main()
    assert (output/'feature_cache/index.json').is_file()
    assert len(list(output.glob('*.zarr'))) == 3
    assert not list(output.rglob('*.mcap'))
    assert (output/'split.json').is_file()
    prepare_dataset.main()
    assert 'REUSED' in capsys.readouterr().out

    bad_output = tmp_path/'partial'
    raw(inputs, source, 'bad')
    (inputs/'bad/episode.json').write_text('{}')
    arguments[4] = str(bad_output)
    prepare_dataset.main()
    assert 'Continuing with validated episodes' in capsys.readouterr().err
    summary = json.loads((bad_output/'preparation_summary.json').read_text())
    assert summary['conversion']['excluded'] == 1
    assert summary['conversion']['failures'][0]['failure']['message']
    assert summary['conversion']['discovered'] == 4
    assert summary['conversion']['converted'] == 3
    assert summary['conversion']['total_valid_transitions'] == 27
    assert sum(row['transition_count'] for row in summary['subsets'].values()) == 27
    assert json.loads((bad_output/'split.json').read_text())['total_episodes'] == 3
    original = (bad_output/'split.json').read_bytes()
    entries = {p: p.stat().st_mtime_ns for p in (bad_output/'feature_cache').rglob('features.npy')}
    prepare_dataset.main()
    assert (bad_output/'split.json').read_bytes() == original
    assert {p: p.stat().st_mtime_ns for p in entries} == entries

    arguments[2] = str(inputs/'bad')
    arguments[4] = str(tmp_path/'all_failed')
    with pytest.raises(SystemExit) as exc:
        prepare_dataset.main()
    assert exc.value.code == 1
    assert 'No successfully converted recordings' in capsys.readouterr().err
    assert not (Path(arguments[4])/'split.json').exists()

    arguments[2] = str(inputs)
    arguments[4] = str(tmp_path/'fatal')
    arguments[6] = 'decoupled-v4'
    with pytest.raises(SystemExit) as exc:
        prepare_dataset.main()
    assert exc.value.code == 1
    assert 'Requested dataset contract differs' in capsys.readouterr().err
    assert not (Path(arguments[4])/'feature_cache').exists()


def test_cli_split_options_are_mutually_exclusive():
    root = Path(__file__).resolve().parents[2]
    process = subprocess.run([sys.executable, str(root/'tools/prepare_dataset.py'), '--input', 'unused',
                              '--split-ratio', '.8', '.1', '.1', '--split-count', '8', '1', '1'],
                             capture_output=True, text=True)
    assert process.returncode == 2
    assert 'not allowed with argument' in process.stderr
