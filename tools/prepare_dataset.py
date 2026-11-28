"""Convert MCAP, assign episode splits, then build one dataset-wide DINO cache."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bfm.data.dataset_info import describe_dataset, write_json
from bfm.data.splits import add_split_arguments, generate_split
from tools.build_feature_cache import add_cache_arguments, build_dataset_cache
from tools.convert_recordings import DESTINATIONS, add_contract_argument, convert_recordings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Zarr dataset directory')
    parser.add_argument('--dataset-name', help='Defaults to the output directory name')
    add_contract_argument(parser)
    add_split_arguments(parser)
    add_cache_arguments(parser)
    args = parser.parse_args()
    if args.dataset_name and (Path(args.dataset_name).name != args.dataset_name or args.dataset_name in ('.', '..')):
        parser.error('--dataset-name must be a single directory name')
    destination = args.output or ROOT/DESTINATIONS[args.contract]
    if args.output is None and args.dataset_name:
        destination /= args.dataset_name

    stage = 'MCAP-to-Zarr conversion'
    try:
        manifest, failed = convert_recordings(args.input, args.contract, destination)
        report_path = manifest.parent / 'conversion_report.json'
        if failed:
            print(f'Continuing with validated episodes after {failed} recording failures. See {report_path}.', file=sys.stderr)
        stage = 'dataset splitting'
        generate_split(manifest, ratio=args.split_ratio, count=args.split_count,
                               seed=args.split_seed, dataset_name=args.dataset_name)
        stage = 'DINOv2 feature cache generation'
        cache = build_dataset_cache(manifest, config=args.config, device=args.device, batch_size=args.batch_size)
        stage = 'preparation summary'
        details = describe_dataset(manifest, cache)
        conversion = json.loads(report_path.read_text())
        summary = conversion['summary']
        details['conversion'] = {
            'report_path': str(report_path),
            'discovered': summary['total_recordings'],
            'converted': summary['converted'],
            'reused': summary['reused'],
            'excluded': summary['failed'],
            'failures': [{key: row[key] for key in ('path', 'episode_id', 'failure')}
                         for row in conversion['recordings'] if row['status'] == 'FAILED'],
            'total_valid_transitions': sum(row['transition_count'] for row in details['subsets'].values()),
        }
        write_json(manifest.parent / 'preparation_summary.json', details)
    except Exception as exc:
        parser.exit(1, f'{stage} failed: {exc}\n')
    print(json.dumps({**details, 'feature_cache': str(cache)}, indent=2))


if __name__ == '__main__':
    main()
