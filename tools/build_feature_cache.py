"""Build disposable frozen DINO features without changing canonical RGB Zarr."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


DEFAULT_CONFIG = ROOT/'configs/fb/vision_offline.yaml'


def add_cache_arguments(parser):
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--device', help='Torch device, for example cpu, cuda, or cuda:0')
    parser.add_argument('--batch-size', type=int, default=16, help='Observation batch and DINO forward chunk size')


def build_dataset_cache(source, *, output=None, config=DEFAULT_CONFIG, device=None, batch_size=16):
    import torch
    import yaml
    from bfm.data.feature_cache import build_cache, default_cache
    from bfm.data.sharpa import SharpaDataset
    from bfm.fb.observation import ObservationEncoder

    cfg = yaml.safe_load(config.read_text())
    if cfg.get('observation_profile') != 'vision_proprio_v1':
        raise ValueError('Cache requires vision_proprio_v1')
    if batch_size < 1:
        raise ValueError('Cache requires a positive batch size')
    data = SharpaDataset(source, split='all', observation_profile='vision_proprio_v1')
    vision = dict(cfg.get('vision', {}), feature_batch_size=batch_size)
    if (ROOT/vision.get('backbone_id', '')).is_dir() and vision.get('backbone_id'):
        vision['backbone_id'] = str((ROOT/vision['backbone_id']).resolve())
    torch.use_deterministic_algorithms(True)
    encoder = ObservationEncoder(vision).to(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    return build_cache(data, encoder, output or default_cache(source), batch_size=batch_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zarr', type=Path)
    parser.add_argument('--output', type=Path, help='Default: feature_cache beside the manifest')
    add_cache_arguments(parser)
    args = parser.parse_args()
    print(build_dataset_cache(args.zarr, output=args.output, config=args.config,
                              device=args.device, batch_size=args.batch_size))


if __name__ == '__main__':
    main()
