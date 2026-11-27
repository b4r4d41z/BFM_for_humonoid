"""Report offline action error on held-out Sharpa test episodes."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def evaluate(checkpoint, source, task_z, *, device='cpu', batch_size=16, feature_cache=None):
    import numpy as np
    import torch

    from bfm.data.feature_cache import FeatureCache, find_cache
    from bfm.data.sharpa import SharpaDataset
    from bfm.data.visual_replay import VisualReplayBuffer
    from bfm.fb.runtime import VisualRuntime

    if batch_size < 1:
        raise ValueError('Positive evaluation batch size required')
    data = SharpaDataset(source, split='test', observation_profile='vision_proprio_v1')
    runtime = VisualRuntime(checkpoint, device)
    payload = runtime.payload
    if (data.schema_version != payload['schema_version']
            or data.contract.to_dict() != payload['contract']):
        raise ValueError('Test dataset/checkpoint contract mismatch')
    if data.schema_version == '4.1.0' and data.control_metadata != payload['control']:
        raise ValueError('Test dataset/checkpoint controller configuration mismatch')
    if data.schema_version == '4.0.0' and any(root.attrs['execution'] != payload['execution'] for root in data.roots):
        raise ValueError('Test dataset/checkpoint executor configuration mismatch')

    task = torch.load(task_z, map_location='cpu', weights_only=True)
    if not isinstance(task, dict) or task.get('checkpoint_sha256') != runtime.checkpoint_sha256:
        raise ValueError('Offline evaluation requires task z bound to this checkpoint')
    reference_ids = {entry['episode_id'] for entry in task.get('references', [])}
    overlap = set(data.ids).intersection(set(payload['training_episode_ids']) | reference_ids)
    if overlap:
        raise ValueError(f'Test episodes overlap checkpoint training or task references: {sorted(overlap)}')

    replay = VisualReplayBuffer(data)
    cache = find_cache(data.manifest_path, feature_cache)
    if cache is not None:
        replay.feature_cache = FeatureCache(cache, data, runtime.model.observation_encoder)
    episodes = []
    offset, total_error = 0, 0.0
    with torch.inference_mode():
        z = runtime.task(task['z'])
        for identity, root in zip(data.ids, data.roots):
            size = len(root['action'])
            error = 0.0
            for start in range(offset, offset + size, batch_size):
                rows = np.arange(start, min(start + batch_size, offset + size))
                predicted = runtime.model.act(replay.observations(rows), z.expand(len(rows), -1))
                recorded = replay.data['action'][rows].to(predicted.device)
                error += (predicted - recorded).square().sum(dtype=torch.float64).item()
            offset += size
            total_error += error
            episodes.append({'episode_id': identity, 'transitions': size,
                             'normalized_action_mse': error / (size * runtime.model.cfg.action_dim)})
    return {'subset': 'test', 'checkpoint_sha256': runtime.checkpoint_sha256,
            'dataset_fingerprint': data.fingerprint, 'transitions': offset, 'episodes': episodes,
            'normalized_action_mse': total_error / (offset * runtime.model.cfg.action_dim)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zarr', type=Path, help='Dataset directory or manifest')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--task-z', type=Path, required=True)
    parser.add_argument('--feature-cache', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', type=Path, help='Write JSON to this file')
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.zarr, args.task_z, device=args.device,
                      batch_size=args.batch_size, feature_cache=args.feature_cache)
    report = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output is None:
        print(report, end='')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)


if __name__ == '__main__':
    main()
