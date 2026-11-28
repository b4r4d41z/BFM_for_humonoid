"""Report offline action error on held-out Sharpa episodes."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def evaluate(checkpoint, source, task_z, *, device='cpu', batch_size=16, feature_cache=None, split='test'):
    import torch

    from bfm.data.feature_cache import find_cache
    from bfm.fb.offline_evaluation import evaluate_bound, heldout_replay
    from bfm.fb.runtime import VisualRuntime

    runtime = VisualRuntime(checkpoint, device)
    replay = heldout_replay(source, split, runtime.model.observation_encoder, find_cache(source, feature_cache))
    task = torch.load(task_z, map_location='cpu', weights_only=True)
    return evaluate_bound(runtime, replay, task, split=split, batch_size=batch_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zarr', type=Path, help='Dataset directory or manifest')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--task-z', type=Path, required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='test')
    parser.add_argument('--feature-cache', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', type=Path, help='Write JSON to this file')
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.zarr, args.task_z, device=args.device,
                      batch_size=args.batch_size, feature_cache=args.feature_cache, split=args.split)
    report = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output is None:
        print(report, end='')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)


if __name__ == '__main__':
    main()
