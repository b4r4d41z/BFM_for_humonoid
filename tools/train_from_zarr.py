"""Train visual FB from already-converted Zarr; never open raw recordings."""
import argparse
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    import yaml
    from bfm.data.feature_cache import find_cache
    from bfm.data.splits import manifest_path
    from bfm.data.training import validate_training
    from bfm.fb.trainer import train
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zarr', type=Path)
    parser.add_argument('--feature-cache', type=Path, help='Validated persistent frozen DINO features')
    parser.add_argument('--config', type=Path, help='Defaults to the run config on resume or vision_offline.yaml')
    parser.add_argument('--device', help='Torch device, for example cpu, cuda, or cuda:0')
    parser.add_argument('--resume', type=Path, help='Resume a checkpoint in its existing experiment directory')
    parser.add_argument('--validation', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--validation-interval', type=int, help='Enable validation at this interval')
    parser.add_argument('--validation-batch-size', type=int)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--feature-batch-size', type=int)
    parser.add_argument('--reference-count', type=int)
    parser.add_argument('--separate-actor-fusion', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--mixture-alpha', type=float)
    parser.add_argument('--aw-warmup-steps', type=int)
    parser.add_argument('--aw-transition-steps', type=int)
    parser.add_argument('--latent-mode', choices=['random', 'future_state', 'episode', 'global_mixed'])
    args = parser.parse_args()
    config = args.config or (args.resume.resolve().with_name('config.json') if args.resume else
                             ROOT/'configs/fb/vision_offline.yaml')
    cfg = yaml.safe_load(config.read_text())
    if args.separate_actor_fusion is not None:
        cfg.setdefault('model', {})['separate_actor_fusion'] = args.separate_actor_fusion
    for key, value in [('mixture_alpha', args.mixture_alpha), ('warmup_steps', args.aw_warmup_steps),
                       ('transition_steps', args.aw_transition_steps)]:
        if value is not None:
            cfg.setdefault('train', {}).setdefault('advantage_weighting', {})[key] = value
    if args.latent_mode is not None:
        cfg.setdefault('train', {}).setdefault('latent_sampling', {})['mode'] = args.latent_mode
    cache = args.feature_cache or cfg.get('feature_cache')
    if cfg.get('observation_profile') == 'vision_proprio_v1':
        cache = find_cache(args.zarr, cache)
    if cache is not None:
        cfg['feature_cache'] = str(Path(cache).resolve())
    manifest = manifest_path(args.zarr) if cache is not None else validate_training(args.zarr)
    cfg['dataset_manifest'] = str(manifest)
    cfg['output_dir'] = str(args.resume.resolve().parent if args.resume else ROOT/'runs/fb/zarr'/uuid.uuid4().hex)
    if args.validation is not None or args.validation_interval is not None or args.validation_batch_size is not None:
        validation = cfg.setdefault('validation', {})
        if args.validation_interval is not None:
            validation.update(enabled=True, interval=args.validation_interval)
        if args.validation is not None:
            validation['enabled'] = args.validation
        if args.validation_batch_size is not None:
            validation['batch_size'] = args.validation_batch_size
    cfg['device'] = (args.device or (cfg.get('device') if args.resume else None)
                     or ('cuda' if torch.cuda.is_available() else 'cpu'))
    for argument, key in [('steps', 'training_steps'), ('batch_size', 'batch_size'), ('reference_count', 'reference_count')]:
        if getattr(args, argument) is not None:
            cfg[key] = getattr(args, argument)
    if args.feature_batch_size is not None:
        cfg.setdefault('vision', {})['feature_batch_size'] = args.feature_batch_size
    backbone = cfg.get('vision', {}).get('backbone_id')
    if backbone and (ROOT/backbone).is_dir():
        cfg['vision']['backbone_id'] = str((ROOT/backbone).resolve())
    print(f'Training {manifest} on {cfg["device"]}; output {cfg["output_dir"]}', flush=True)
    print(f'Saved {train(cfg, resume=args.resume)}', flush=True)


if __name__ == '__main__':
    main()
