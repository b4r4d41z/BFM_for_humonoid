"""Summarize matched E08 and decoupled logs without checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def descriptives(values):
    x = np.asarray(values)
    return {k: float(v) for k, v in zip(('median', 'p95', 'max'), np.quantile(x, [.5, .95, 1]))}


def log_summary(run):
    rows = jsonl(run/'metrics.jsonl')
    validation = jsonl(run/'validation_metrics.jsonl')
    keys = ['gradient_norm', 'fb/fusion_gradient_norm', 'fb/forward_gradient_norm', 'fb/backward_gradient_norm',
            'actor_gradient_norm', 'forward_prediction_norm', 'backward_embedding_norm',
            'fb_off_diagonal_loss', 'fb_diagonal_loss', 'backward_orthogonality_loss', 'fb_loss',
            'fb/prediction_rms', 'fb/td_target_rms', 'fb/td_residual_rms', 'fb/relative_td_residual',
            'backward/effective_rank', 'backward/moment_identity_rms', 'backward/moment_eigen_mean',
            'aw/action_mse', 'aw/effective_sample_fraction', 'aw/advantage_std', 'aw/q_demo_mean']
    clip = load(run/'config.json')['train']['gradient_clip_norm']
    windows = {}
    for start, end in ((0, 5000), (5000, 20000), (20000, 75000), (75000, 150000), (140000, 150000)):
        subset = [r for r in rows if start < r['step'] <= end]
        windows[f'{start}-{end}'] = {
            'rows': len(subset),
            'log_gradient_log_offdiag_correlation': float(np.corrcoef(
                np.log([r['gradient_norm'] for r in subset]), np.log([r['fb_off_diagonal_loss'] for r in subset]))[0, 1]),
            'fb_clipped_logged': float(np.mean([r['gradient_norm'] > clip for r in subset])),
            'actor_clipped_logged': float(np.mean([r['actor_gradient_norm'] > clip for r in subset])),
            **{key: descriptives([r[key] for r in subset]) for key in keys if key in subset[0]}}
        if 'fb/fusion_gradient_norm' in subset[0]:
            windows[f'{start}-{end}']['fusion_squared_share'] = descriptives([
                (r['fb/fusion_gradient_norm']/r['gradient_norm'])**2 for r in subset])
    val_keys = ['normalized_action_mse', 'normalized_action_mae', 'left_hand_mae', 'right_hand_mae',
                'left_arm_mae', 'right_arm_mae', 'fb_off_diagonal_loss', 'fb_loss',
                'actor/z_action_rms', 'actor/z_pair_cosine', 'fb/relative_td_residual']
    return {'train_rows': len(rows), 'windows': windows, 'first': rows[0], 'last': rows[-1],
            'validation': [{k: r[k] for k in ['step', *val_keys] if k in r} for r in validation],
            'selection': load(run/'checkpoint_selection.json')}


def gram(path):
    with path.open(newline='') as stream:
        data = list(csv.DictReader(stream))
    ids = sorted(row['episode_id'] for row in data)
    lookup = {r['episode_id']: r for r in data}
    return ids, np.array([[float(lookup[i][j]) for j in ids] for i in ids])


def gram_summary(a, b):
    ids_a, x = gram(a/'latent_analysis/pairwise_cosine_similarity.csv')
    ids_b, y = gram(b/'latent_analysis/pairwise_cosine_similarity.csv')
    assert ids_a == ids_b
    off = np.triu_indices(len(x), 1)
    cx = x - x.mean(0) - x.mean(1)[:, None] + x.mean()
    cy = y - y.mean(0) - y.mean(1)[:, None] + y.mean()

    def rank(matrix):
        eigen = np.linalg.eigvalsh(matrix).clip(0)
        p = eigen[eigen > 1e-7] / eigen.sum()
        return float(np.exp(-(p * np.log(p)).sum()))

    return dict(episodes=len(x), pearson=float(np.corrcoef(x[off], y[off])[0, 1]),
                centered_kernel_alignment=float((cx*cy).sum()/(np.linalg.norm(cx)*np.linalg.norm(cy))),
                offdiag_difference_rms=float(np.mean((x[off]-y[off])**2)**.5),
                effective_rank=[rank(cx), rank(cy)])


def sensitivity(analysis):
    path = analysis/'reward_analysis/comparison/action_comparison.csv'
    with path.open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream)]
    alternatives = [row for row in rows if row['method'] != 'EpisodeBalancedZ']
    return dict(episode=rows[0]['episode_id'], steps=sorted(set(int(row['timestep']) for row in rows)),
                l2_mean=float(np.mean([float(row['l2']) for row in alternatives])),
                l2_max=max(float(row['l2']) for row in alternatives),
                joint_rms=float(np.mean([float(row['l2'])**2 for row in alternatives])/26)**.5,
                mae_by_group={k: float(np.mean([float(row[k]) for row in alternatives]))
                              for k in ['left_arm_mae', 'right_arm_mae', 'left_hand_mae', 'right_hand_mae']})


def held_out(a, b):
    e, d = [load(path/'evaluation/test_metrics.json') for path in (a, b)]
    assert e['dataset_fingerprint'] == d['dataset_fingerprint']
    rows_e, rows_d = [sorted(data['episodes'], key=lambda row: row['episode_id']) for data in (e, d)]
    assert [(r['episode_id'], r['transitions']) for r in rows_e] == [(r['episode_id'], r['transitions']) for r in rows_d]
    weights = np.array([row['transitions'] for row in rows_e])
    draws = np.random.default_rng(42).integers(len(weights), size=(20000, len(weights)))
    result = {}
    for key in ['normalized_action_mse', 'normalized_action_mae', 'left_arm_mae', 'left_hand_mae',
                'right_arm_mae', 'right_hand_mae']:
        diffs = np.array([y[key]-x[key] for x, y in zip(rows_e, rows_d)])
        bootstrap = (diffs[draws]*weights[draws]).sum(1) / weights[draws].sum(1)
        result[key] = dict(e08=e[key], decoupled=d[key], better_episodes=int((diffs < 0).sum()),
                           delta_ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
                           largest_episode_deltas=sorted(zip([r['episode_id'] for r in rows_e], diffs.tolist()),
                                                         key=lambda pair: abs(pair[1]), reverse=True)[:3])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiments', type=Path)
    args = parser.parse_args()
    runs = [args.experiments/name for name in ('E08', 'decoupled')]
    analyses = [run/'analysis/last' for run in runs]
    result = {run.name: log_summary(run) for run in runs}
    result.update(episode_z_geometry=gram_summary(*analyses),
                  sensitivity={run.name: sensitivity(analysis) for run, analysis in zip(runs, analyses)},
                  held_out=held_out(*analyses))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
