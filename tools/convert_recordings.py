"""Convert raw recordings independently; never initialize a training model."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


DESTINATIONS = {
    'v3': 'data/zarr',
    'v4': 'data/zarr_15hz',
    'decoupled-v4': 'data/zarr_decoupled_v4',
}


def add_contract_argument(parser):
    parser.add_argument('--contract', choices=DESTINATIONS, default='decoupled-v4')


def convert_recordings(recordings, contract, output=None):
    import json
    import yaml
    from bfm.data.recordings import prepare

    policy = yaml.safe_load((ROOT/'configs/data_conversion/sharpa_v3.yaml').read_text())
    architecture = {'v3': None, 'v4': 'executor_v1', 'decoupled-v4': 'decoupled_teleoperation_v1'}
    manifest = prepare(recordings, output or ROOT/DESTINATIONS[contract], policy,
                       expected_version=3 if contract == 'v3' else 4,
                       expected_architecture=architecture[contract])
    failed = json.loads((manifest.parent/'conversion_report.json').read_text())['summary']['failed']
    return manifest, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recordings', type=Path)
    parser.add_argument('--output', type=Path)
    add_contract_argument(parser)
    args = parser.parse_args()

    from bfm.data.recordings import NoSuccessfulRecordings
    try:
        manifest, failed = convert_recordings(args.recordings, args.contract, args.output)
    except NoSuccessfulRecordings:
        return 1
    print(manifest)
    return int(failed > 0)


if __name__ == '__main__':
    raise SystemExit(main())
