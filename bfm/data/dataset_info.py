"""Read identities and episode counts from a prepared Sharpa dataset."""
import json
import os
from pathlib import Path
import tempfile

from .feature_cache import file_digest
from .splits import SUBSETS, episode_catalog, manifest_path, read_split


def describe_dataset(source, cache=None):
    manifest = manifest_path(source).resolve()
    spec = json.loads(manifest.read_text())
    catalog = episode_catalog(manifest, spec)
    split = read_split(manifest, catalog)
    ids = (split['splits'] if split is not None else
           {subset: [identity for identity, (_, role) in catalog.items() if role == subset]
            for subset in SUBSETS})
    subsets = {
        name: {'episode_ids': members, 'episode_count': len(members),
               'transition_count': sum(len(catalog[i][0]['action']) for i in members)}
        for name, members in ids.items()
    }
    info = {
        'dataset_name': split['dataset_name'] if split is not None else spec['dataset_id'],
        'dataset_id': spec['dataset_id'],
        'manifest_path': str(manifest), 'manifest_sha256': file_digest(manifest),
        'split_path': str(manifest.with_name('split.json')) if split is not None else None,
        'split_sha256': file_digest(manifest.with_name('split.json')) if split is not None else None,
        'split_seed': split.get('seed') if split is not None else None,
        'subsets': subsets, 'feature_cache': None,
    }
    if cache is not None:
        directory = Path(cache).resolve()
        index = directory / 'index.json'
        identity = json.loads(index.read_text())
        info['feature_cache'] = {'path': str(directory), 'index_sha256': file_digest(index),
                                 'feature_identity': identity['feature_identity']}
    return info


def write_json(path, value):
    """Publish a complete machine-readable report alongside its artifacts."""
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
