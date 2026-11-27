"""Generate or explicitly replace split.json for an existing Sharpa dataset."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bfm.data.splits import add_split_arguments, generate_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zarr', type=Path, help='Dataset directory or manifest')
    parser.add_argument('--dataset-name')
    add_split_arguments(parser)
    args = parser.parse_args()
    try:
        print(generate_split(args.zarr, ratio=args.split_ratio, count=args.split_count,
                             seed=args.split_seed, dataset_name=args.dataset_name, replace=True))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Dataset splitting failed: {exc}\n')


if __name__ == '__main__':
    main()
