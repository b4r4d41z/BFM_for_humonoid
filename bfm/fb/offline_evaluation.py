"""Read-only action agreement on held-out Sharpa recordings."""
import math

import numpy as np
import torch

from bfm.contracts.sharpa import GROUPS
from bfm.data.feature_cache import FeatureCache
from bfm.data.sharpa import SharpaDataset
from bfm.data.visual_replay import VisualReplayBuffer

HELD_OUT = ('validation', 'test')


def check_contract(data, schema, contract, *, control=None, execution=None):
    if data.schema_version != schema or data.contract.to_dict() != contract:
        raise ValueError('Evaluation dataset/checkpoint contract mismatch')
    if schema == '4.1.0' and data.control_metadata != control:
        raise ValueError('Evaluation dataset/checkpoint controller configuration mismatch')
    if schema == '4.0.0' and any(root.attrs['execution'] != execution for root in data.roots):
        raise ValueError('Evaluation dataset/checkpoint executor configuration mismatch')


def heldout_replay(source, split, encoder, cache=None):
    if split not in HELD_OUT:
        raise ValueError('Offline evaluation requires the validation or test subset')
    data = SharpaDataset(source, split=split, observation_profile='vision_proprio_v1')
    replay = VisualReplayBuffer(data, cameras=encoder.cfg.cameras)
    if cache is not None:
        replay.feature_cache = FeatureCache(cache, data, encoder)
    return replay


def check_overlap(data, training_ids, reference_ids):
    overlap = set(data.ids).intersection(set(training_ids) | set(reference_ids))
    if overlap:
        raise ValueError(f'Evaluation episodes overlap checkpoint training or task references: {sorted(overlap)}')


@torch.inference_mode()
def action_metrics(model, replay, z, batch_size):
    """Weight aggregate errors by transition count, including short final batches."""
    if batch_size < 1:
        raise ValueError('Positive evaluation batch size required')

    def averages(sums, size):
        return {'normalized_action_mse': float(sums[0]) / (size * model.cfg.action_dim),
                'normalized_action_mae': float(sums[1]) / (size * model.cfg.action_dim),
                **{f'{name}_mae': float(sums[i + 2]) / (size * (sl.stop - sl.start))
                   for i, (name, sl) in enumerate(GROUPS.items())}}

    episodes = []
    offset = 0
    totals = np.zeros(2 + len(GROUPS))
    for identity, root in zip(replay.dataset.ids, replay.dataset.roots):
        size = len(root['action'])
        sums = np.zeros_like(totals)
        for start in range(offset, offset + size, batch_size):
            rows = np.arange(start, min(start + batch_size, offset + size))
            predicted = model.act(replay.observations(rows), z.expand(len(rows), -1), deterministic=True)
            recorded = replay.data['action'][rows].to(predicted.device)
            residual = (predicted - recorded).double()
            absolute = residual.abs()
            sums += torch.stack([residual.square().sum(), absolute.sum(),
                                 *[absolute[:, sl].sum() for sl in GROUPS.values()]]).cpu().numpy()
        offset += size
        totals += sums
        episodes.append({'episode_id': identity, 'transitions': size, **averages(sums, size)})
    metrics = averages(totals, offset)
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError('Nonfinite offline action metrics')
    return {**metrics, 'episode_count': len(episodes), 'transition_count': offset,
            'transitions': offset, 'episodes': episodes}


def evaluate_bound(runtime, replay, task, *, split, batch_size):
    payload = runtime.payload
    data = replay.dataset
    check_contract(data, payload['schema_version'], payload['contract'],
                   control=payload.get('control'), execution=payload.get('execution'))
    if not isinstance(task, dict) or task.get('checkpoint_sha256') != runtime.checkpoint_sha256:
        raise ValueError('Offline evaluation requires task z bound to this checkpoint')
    references = task.get('references', [])
    check_overlap(data, payload['training_episode_ids'], (entry['episode_id'] for entry in references))
    with torch.inference_mode():
        result = action_metrics(runtime.model, replay, runtime.task(task['z']), batch_size)
    return {'subset': split, 'checkpoint_sha256': runtime.checkpoint_sha256,
            'dataset_fingerprint': data.fingerprint, 'task_method': task.get('method'),
            'task_references': references, **result}
