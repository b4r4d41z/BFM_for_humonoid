"""Analyze one visual BFM checkpoint and independently evaluate its Test subset."""
import argparse
import json
import math
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def analyze_experiment(run_dir, *, checkpoint='best', device='cpu', dataset=None, feature_cache=None,
                       batch_size=16, clusters=3, frequency_bins=128, reward=None, annotations=None,
                       beta=1., hand='either', scale_m=.1, overwrite=False):
    import torch

    from bfm.data.dataset_info import describe_dataset, write_json
    from bfm.data.feature_cache import FeatureCache, find_cache
    from bfm.data.sharpa import SharpaDataset
    from bfm.data.visual_replay import VisualReplayBuffer
    from bfm.fb.cluster_analysis import build_clusters
    from bfm.fb.experiment_curves import plot_curves
    from bfm.fb.frequency_analysis import InsufficientTemporalData, analyze_frequency
    from bfm.fb.latent_analysis import analyze, visualize_analysis
    from bfm.fb.latents import embed_episodes, save_task
    from bfm.fb.offline_evaluation import check_contract, evaluate_bound, heldout_replay
    from bfm.fb.reward_weighted_z import build, compare_tasks
    from bfm.fb.runtime import VisualRuntime, checkpoint_digest

    if checkpoint not in ('best', 'last'):
        raise ValueError('Checkpoint must be best or last')
    if clusters < 1 or batch_size < 1 or frequency_bins < 8:
        raise ValueError('Analysis requires positive cluster/batch counts and at least eight frequency bins')
    if not math.isfinite(beta) or beta < 0 or not math.isfinite(scale_m) or scale_m <= 0:
        raise ValueError('Analysis requires finite beta >= 0 and scale_m > 0')
    run = Path(run_dir).resolve()
    selected = run / f'{checkpoint}.pt'
    if not selected.is_file():
        raise FileNotFoundError(f'Requested checkpoint does not exist: {selected}')
    output = run / 'analysis' / checkpoint
    if output.exists():
        if not overwrite:
            raise FileExistsError(f'{output} already exists; use --overwrite to archive it and rerun')
        output.rename(output.with_name(f'{checkpoint}.previous-{uuid.uuid4().hex[:12]}'))
    output.mkdir(parents=True, exist_ok=False)
    stages = {}
    report = {'run_dir': str(run), 'checkpoint': str(selected), 'checkpoint_role': checkpoint,
              'stages': stages, 'analysis_options': {'batch_size': batch_size, 'clusters': clusters,
                  'frequency_bins': frequency_bins, 'reward': reward or ('goal_proximity' if annotations is None else None),
                  'reward_annotations': str(annotations) if annotations is not None else None,
                  'beta': beta, 'hand': hand, 'scale_m': scale_m}}

    class Unavailable(ValueError):
        pass

    def stage(name, operation, *, requires=()):
        missing = [key for key in requires if stages[key]['status'] != 'completed']
        if missing:
            stages[name] = {'status': 'skipped', 'reason': 'Unavailable prerequisite: ' + ', '.join(missing)}
            return None
        try:
            result = operation()
        except (Unavailable, InsufficientTemporalData) as exc:
            stages[name] = {'status': 'skipped', 'reason': str(exc)}
            return None
        except Exception as exc:
            stages[name] = {'status': 'failed', 'reason': f'{type(exc).__name__}: {exc}'}
            return None
        stages[name] = {'status': 'completed'}
        return result

    def load_inputs():
        selected_digest = checkpoint_digest(selected)
        runtime = VisualRuntime(selected, device)
        if selected_digest != runtime.checkpoint_sha256:
            raise ValueError('Checkpoint changed while loading; analyze a stable checkpoint')
        payload = runtime.payload
        run_config = run / 'config.json'
        cfg = {**(json.loads(run_config.read_text()) if run_config.is_file() else {}),
               **payload.get('run_config', {})}
        info_file = run / 'dataset_info.json'
        prior = payload.get('dataset_info') or (json.loads(info_file.read_text()) if info_file.is_file() else {})
        source = dataset or prior.get('manifest_path') or cfg.get('dataset_manifest')
        if not source:
            raise ValueError('Dataset was missing from the run metadata; supply --dataset')
        source = Path(source)
        if not source.is_absolute():
            source = ROOT / source
        prior_cache = prior.get('feature_cache') or {}
        cache_path = find_cache(source, feature_cache or prior_cache.get('path') or cfg.get('feature_cache'))
        observed = describe_dataset(source, cache_path)
        for key in ('manifest_sha256', 'split_sha256'):
            if key in prior and observed[key] != prior[key]:
                raise ValueError(f'Dataset identity differs from checkpoint: {key}')
        if prior_cache:
            current = observed['feature_cache']
            if current is None or any(prior_cache[key] != current[key] for key in ('feature_identity', 'index_sha256')):
                raise ValueError('Feature cache identity differs from the training run')
        data = SharpaDataset(source, split='train', observation_profile='vision_proprio_v1',
                            outcome=cfg.get('outcome', 'all'))
        check_contract(data, payload['schema_version'], payload['contract'],
                       control=payload.get('control'), execution=payload.get('execution'))
        if data.fingerprint != payload['dataset_fingerprint'] or data.ids != payload['training_episode_ids']:
            raise ValueError('Train source fingerprint or episode IDs differ from checkpoint')
        replay = VisualReplayBuffer(data, cameras=runtime.model.observation_encoder.cfg.cameras)
        if cache_path is not None:
            replay.feature_cache = FeatureCache(cache_path, data, runtime.model.observation_encoder)
        observed.update(dataset_fingerprint=data.fingerprint, training_episode_ids=data.ids,
                        source_revision=prior.get('source_revision'), source_dirty=prior.get('source_dirty'))
        report.update(checkpoint_sha256=runtime.checkpoint_sha256, checkpoint_step=payload['step'],
                      checkpoint_selection=payload.get('checkpoint_selection'), dataset=observed,
                      training_config=cfg, model_config=payload['model_config'])
        return runtime, source, cache_path, replay

    inputs = stage('inputs', load_inputs)
    z_path = output / 'task_z' / 'task_z.pt'
    latent_path = output / 'latent_analysis'
    artifact = latent_path / 'episode_z.pt'
    cluster_path = output / 'cluster_analysis'

    def global_task():
        runtime, _, _, replay = inputs
        embeddings = embed_episodes(runtime.model, replay.dataset, replay.feature_cache,
                                    batch_size, successful_only=True)
        task = save_task(runtime, embeddings, z_path)
        torch.save({'checkpoint_sha256': runtime.checkpoint_sha256, 'episodes': embeddings},
                   z_path.with_name('reference_embeddings.pt'))
        return task, embeddings

    task_artifacts = stage('global_task_z', global_task, requires=('inputs',))

    def episode_analysis():
        runtime, source, _, _ = inputs
        analyze(runtime, source, z_path, latent_path, embeddings=task_artifacts[1])

    stage('episode_z', episode_analysis, requires=('global_task_z',))

    def cluster_analysis():
        if clusters > len(task_artifacts[1]):
            raise Unavailable(f'Requested {clusters} clusters for {len(task_artifacts[1])} successful Train episodes')
        runtime, source, _, _ = inputs
        build_clusters(runtime, source, artifact, cluster_path, clusters, embeddings=task_artifacts[1])

    stage('clusters', cluster_analysis, requires=('episode_z',))

    def pca():
        if len(task_artifacts[1]) < 2:
            raise Unavailable('Episode PCA requires at least two successful Train episodes')
        visualize_analysis(artifact, output / 'visualizations' / 'episode_pca',
                           cluster_path if stages['clusters']['status'] == 'completed' else None)

    stage('pca', pca, requires=('episode_z',))

    def frequency():
        runtime, source, _, _ = inputs
        analyze_frequency(runtime, source, artifact, output / 'frequency_analysis',
                          bins=frequency_bins, embeddings=task_artifacts[1])

    stage('frequency', frequency, requires=('episode_z',))

    def reward_weighted():
        if annotations is not None and not Path(annotations).is_file():
            raise Unavailable(f'Reward annotations are unavailable: {annotations}')
        runtime, source, _, _ = inputs
        weighted = output / 'reward_analysis' / 'reward_weighted_task_z.pt'
        try:
            result = build(runtime, source, weighted, component=(reward or 'goal_proximity') if annotations is None else None,
                           annotations=annotations, beta=beta, hand=hand, scale_m=scale_m,
                           embeddings=task_artifacts[1])
        except ValueError as exc:
            if str(exc).startswith(('Constant rewards', 'Reward-weighted B cancels')):
                raise Unavailable(str(exc)) from exc
            raise
        write_json(weighted.with_name('reward_diagnostics.json'),
                   {'reward_definition': result['reward_definition'], **result['reward_diagnostics']})
        return weighted

    weighted = stage('reward_weighted_z', reward_weighted, requires=('global_task_z',))

    def reward_comparison():
        runtime, _, _, replay = inputs
        cluster_tasks = (sorted(cluster_path.glob('cluster_*_task_z.pt'))
                         if stages['clusters']['status'] == 'completed' else [])
        compare_tasks(runtime, z_path, weighted, cluster_tasks, weighted.parent / 'comparison', replay=replay)

    stage('reward_comparison', reward_comparison, requires=('reward_weighted_z',))

    def test():
        runtime, source, cache_path, _ = inputs
        replay = heldout_replay(source, 'test', runtime.model.observation_encoder, cache_path)
        result = evaluate_bound(runtime, replay, task_artifacts[0], split='test', batch_size=batch_size)
        folder = output / 'evaluation'
        folder.mkdir()
        write_json(folder / 'test_metrics.json', result)

    stage('test_evaluation', test, requires=('global_task_z',))

    def curves():
        selection_path = run / 'checkpoint_selection.json'
        selection = (json.loads(selection_path.read_text()) if selection_path.is_file()
                     else report.get('checkpoint_selection') or {})
        if not plot_curves(run, output / 'visualizations' / 'training_curves', selection.get('best_training_step')):
            raise Unavailable('No plottable training or validation metric records')

    stage('training_curves', curves)
    report_path = output / 'analysis_report.json'
    report['artifacts'] = sorted(['analysis_report.json', *(str(p.relative_to(output))
                                  for p in output.rglob('*') if p.is_file())])
    write_json(report_path, report)
    print(report_path)
    for name, result in stages.items():
        print(f'{name}: {result["status"]}' + (f' ({result["reason"]})' if 'reason' in result else ''))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', choices=('best', 'last'), default='best')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--feature-cache', type=Path)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--clusters', type=int, default=3)
    parser.add_argument('--frequency-bins', type=int, default=128)
    reward = parser.add_mutually_exclusive_group()
    reward.add_argument('--reward', choices=('goal_proximity', 'approach'), help='Positional proxy; default: goal_proximity')
    reward.add_argument('--annotations', type=Path)
    parser.add_argument('--beta', type=float, default=1.)
    parser.add_argument('--hand', choices=('either', 'left', 'right'), default='either')
    parser.add_argument('--scale-m', type=float, default=.1)
    parser.add_argument('--overwrite', action='store_true', help='Archive the prior analysis and rerun')
    args = parser.parse_args()
    try:
        report = analyze_experiment(**vars(args))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Analysis failed: {exc}\n')
    return int(any(result['status'] == 'failed' for result in report['stages'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
