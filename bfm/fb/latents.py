"""Post-training reference task inference, callback-based search, and diagnostics."""

import csv
import html
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
import zarr
from tqdm import tqdm

from bfm.contracts.vision import CAMERAS, proprioception
from bfm.data.feature_cache import FeatureCache, find_cache
from bfm.data.sharpa import SharpaDataset, validate
from bfm.data.splits import SHARPA_SCHEMAS, manifest_path


def retained_endpoints(root):
    """Original full-trajectory ordering; shared next/obs endpoints appear once."""
    endpoints = {}
    for prefix, key in [('obs', 'record_ns'), ('next_obs', 'next_record_ns')]:
        for row, time in enumerate(root[key][:]):
            endpoints[int(time)] = (prefix, row)
    return [(time, *endpoints[time]) for time in sorted(endpoints)]


def episode_embeddings(runtime, source, batch_size=8, split='train', feature_cache=None):
    if batch_size < 1:
        raise ValueError('Positive embedding batch size required')
    if split not in ('train', 'validation'):
        raise ValueError('Task references use train or validation episodes')

    source = Path(source).resolve()
    single = source.is_dir() and source.suffix == '.zarr'
    manifest = manifest_path(source.parent if single else source)
    cache_path = find_cache(manifest, feature_cache)
    if manifest.is_file():
        spec = json.loads(manifest.read_text())
        if spec.get('schema_version') not in SHARPA_SCHEMAS or not spec.get('dataset_id'):
            raise ValueError('Unsupported reference manifest schema/split')
        data = SharpaDataset(manifest, split=split, observation_profile='vision_proprio_v1')
    else:
        if split != 'train':
            raise ValueError('Validation references require a dataset manifest')
        paths = [source] if single else sorted(source.glob('*.zarr'))
        if not paths:
            raise ValueError('No reference Zarr episodes')
        with tempfile.TemporaryDirectory() as tmp:
            temporary = Path(tmp) / 'references.json'
            temporary.write_text(json.dumps({
                'schema_version': zarr.open_group(str(paths[0]), mode='r').attrs['schema_version'],
                'dataset_id': 'task-references',
                'episodes': [{'path': str(p), 'split': 'train'} for p in paths],
            }))
            data = SharpaDataset(temporary, observation_profile='vision_proprio_v1')

    runtime_schema=runtime.payload.get('schema_version')
    if '4.1.0' in (data.schema_version,runtime_schema) and data.schema_version!=runtime_schema:
        raise ValueError('Reference dataset/checkpoint architecture mismatch')
    if data.schema_version=='4.1.0' and data.control_metadata!=runtime.payload.get('control'):
        raise ValueError('Reference dataset/checkpoint controller configuration mismatch')
    cache = FeatureCache(cache_path, data, runtime.model.observation_encoder) if cache_path else None
    episodes = embed_episodes(runtime.model, data, cache, batch_size, store=source if single else None)
    if not episodes:
        raise ValueError(f'{source} is not in the {split} reference subset')
    return episodes


@torch.no_grad()
def embed_episodes(model, dataset, cache, batch_size, *, successful_only=False, store=None, progress=True):
    """Encode retained endpoints with the current backward map."""
    selected_roots = [(index, root) for index, root in enumerate(dataset.roots)
                      if (store is None or Path(root.store.path).resolve() == store)
                      and (not successful_only or root.attrs.get('success') is True)]
    episodes = []

    for episode_idx, (index, root) in enumerate(selected_roots, 1):
        if cache is None:
            validate(root)

        # Full retained trajectory, including final next_obs; shared endpoints
        # appear once. Segments are averaged together within the source episode.
        points = [(prefix, row) for _, prefix, row in retained_endpoints(root)]
        chunks = []

        for start in tqdm(
            range(0, len(points), batch_size),
            desc=f'Episode {episode_idx}/{len(selected_roots)}',
            unit='batch', disable=not progress,
        ):
            selected = points[start:start + batch_size]

            obs = {
                'proprio': np.stack(
                    [
                        proprioception(
                            root.attrs['joint_names'],
                            root[f'{p}/joint_position'][r],
                            root[f'{p}/joint_velocity'][r],
                        )
                        for p, r in selected
                    ]
                )
            }

            if cache is not None:
                obs.update(cache.episode_observations(index, selected))
            else:
                obs.update({c: np.stack([root[f'{p}/images/{c}'][r] for p, r in selected])
                            for c in CAMERAS})

            chunks.append(model.backward_map(obs).cpu())

        embeddings = torch.cat(chunks)

        if not torch.isfinite(embeddings).all():
            raise ValueError('Nonfinite B embeddings')

        episodes.append(
            {
                'episode_id': root.attrs['source_episode_id'],
                'success': root.attrs.get('success'),
                'embeddings': embeddings,
                'path': str(root.store.path),
            }
        )

    return episodes


def replay_episode_endpoints(replay, episode):
    """Use existing retained endpoints, indexed into the replay's loaded observations."""
    start, stop = replay.source_offsets[episode:episode + 2]
    roots = getattr(replay.dataset, "roots", None)
    if roots is None:
        # Measured-v2 stores contain a single contiguous trajectory.
        return (("obs", np.array([start])), ("next_obs", np.arange(start, stop)))
    points = retained_endpoints(roots[episode])
    return tuple((prefix, np.array([start + row for _, name, row in points if name == prefix], dtype=np.int64))
                 for prefix in ("obs", "next_obs"))


@torch.no_grad()
def replay_episode_mean(model, replay, endpoints, batch_size):
    """Reduce backward embeddings in bounded batches on the model device."""
    total = torch.zeros(model.cfg.latent_dim, device=model.device)
    count = 0
    for prefix, indices in endpoints:
        for start in range(0, len(indices), batch_size):
            rows = indices[start:start + batch_size]
            embeddings = model.backward_map(replay.observations(rows, prefix))
            if embeddings.shape != (len(rows), model.cfg.latent_dim):
                raise ValueError("Invalid episode backward embedding dimensions")
            total += embeddings.sum(dim=0)
            count += len(rows)
    if not count or not torch.isfinite(total).all():
        raise ValueError("No usable finite embeddings for the successful episode")
    return total / count


def balanced_task(model, episodes):
    """EpisodeBalancedZ: equal episode means, then the original projection."""
    successful = [
        e for e in episodes
        if e['success'] is True
    ]

    if not successful or any(
        not len(e['embeddings'])
        for e in successful
    ):
        raise ValueError(
            'No usable successful reference trajectories'
        )

    means = torch.stack([episode['embeddings'].mean(0) for episode in successful])
    return project_balanced_task(model, means).cpu()


def project_balanced_task(model, episode_means):
    """Project once after giving each unprojected episode mean equal weight."""
    return model.project_z(episode_means.mean(0, keepdim=True).to(model.device)).detach()


# Additive public name; existing callers and saved method identifiers stay valid.
EpisodeBalancedZ = balanced_task


def save_task(runtime, episodes, output):
    z = balanced_task(runtime.model, episodes)

    payload = {
        'z': z,
        'checkpoint_sha256': runtime.checkpoint_sha256,
        'latent_dim': runtime.model.cfg.latent_dim,
        'method': 'episode_balanced_full_trajectory_B_v1',
        'references': [
            {
                'episode_id': e['episode_id'],
                'states': len(e['embeddings']),
                'path': e['path'],
            }
            for e in episodes
            if e['success'] is True
        ],
    }

    Path(output).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(payload, output)

    return payload


def candidates(runtime, count, seed=0):
    if count < 1:
        raise ValueError(
            'Positive candidate count required'
        )

    device = runtime.model.device

    with torch.random.fork_rng(
        devices=[device.index or 0]
        if device.type == 'cuda'
        else []
    ):
        torch.manual_seed(seed)

        vectors = (
            runtime.model
            .sample_z(count)
            .detach()
            .cpu()
        )

    return {
        'checkpoint_sha256': runtime.checkpoint_sha256,
        'vectors': vectors,
        'ids': [
            f'z-{i:06d}'
            for i in range(count)
        ],
        'seed': seed,
        'method': 'model.sample_z',
    }


def rank_candidates(runtime, proposal, rollout):
    if (
        proposal['checkpoint_sha256']
        != runtime.checkpoint_sha256
    ):
        raise ValueError(
            'Candidate checkpoint mismatch'
        )

    vectors = proposal['vectors']
    ids = proposal['ids']

    if (
        vectors.shape
        != (len(ids), runtime.model.cfg.latent_dim)
        or not len(ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(
            'Invalid candidate dimensions/IDs'
        )

    if (
        not torch.isfinite(vectors).all()
        or not torch.allclose(
            vectors.norm(dim=-1),
            torch.full(
                (len(ids),),
                runtime.model.cfg.latent_dim ** .5,
            ),
            atol=1e-5,
        )
    ):
        raise ValueError(
            'Candidates must use model.sample_z spherical normalization'
        )

    scores = [
        float(
            rollout(
                identity,
                z.clone(),
            )
        )
        for identity, z in zip(ids, vectors)
    ]

    if not np.isfinite(scores).all():
        raise ValueError(
            'Rollout scores must be finite'
        )

    order = sorted(
        range(len(ids)),
        key=lambda i: (-scores[i], ids[i]),
    )

    best = order[0]

    return {
        'z': vectors[best:best + 1],
        'checkpoint_sha256': runtime.checkpoint_sha256,
        'latent_dim': runtime.model.cfg.latent_dim,
        'method': 'random_z_rollout_search',
        'ranking': [
            {
                'id': ids[i],
                'score': scores[i],
            }
            for i in order
        ],
    }


def pca(points):
    points = np.asarray(
        points,
        dtype=np.float64,
    )

    if (
        points.ndim != 2
        or len(points) < 2
        or points.shape[1] < 2
        or not np.isfinite(points).all()
    ):
        raise ValueError(
            'PCA needs at least two finite latent vectors'
        )

    centered = points - points.mean(0)

    _, _, axes = np.linalg.svd(
        centered,
        full_matrices=False,
    )

    return centered @ axes[:2].T


def visualize(points, labels, output, method='pca'):
    if len(points) != len(labels):
        raise ValueError(
            'One metadata label per latent point required'
        )

    if method == 'pca':
        coordinates = pca(points)

    elif method == 'umap':
        try:
            from umap import UMAP
        except ImportError as exc:
            raise ImportError(
                'Optional umap-learn is not installed; use PCA'
            ) from exc

        coordinates = UMAP(
            random_state=0
        ).fit_transform(
            np.asarray(points)
        )

    else:
        raise ValueError(
            'Unknown projection method'
        )

    if not np.isfinite(coordinates).all():
        raise ValueError(
            'Nonfinite projected coordinates'
        )

    output = Path(output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.with_suffix('.csv').open(
        'w',
        newline='',
    ) as stream:
        writer = csv.writer(stream)

        writer.writerow(
            ['x', 'y', 'metadata']
        )

        for xy, label in zip(
            coordinates,
            labels,
        ):
            writer.writerow(
                [
                    *xy,
                    json.dumps(
                        label,
                        sort_keys=True,
                    ),
                ]
            )

    xy = (
        (
            coordinates
            - coordinates.min(0)
        )
        / (
            np.ptp(
                coordinates,
                axis=0,
            )
            + 1e-12
        )
        * 560
        + 20
    )

    palette = [
        '#2563eb',
        '#16a34a',
        '#dc2626',
        '#9333ea',
        '#ea580c',
    ]

    groups = sorted(
        {
            str(
                label.get(
                    'source',
                    'unknown',
                )
            )
            for label in labels
        }
    )

    marks = [
        (
            f'<circle cx="{x:.3f}" '
            f'cy="{600-y:.3f}" '
            f'r="4" '
            f'fill="{palette[groups.index(str(label.get("source", "unknown"))) % len(palette)]}">'
            f'<title>{html.escape(json.dumps(label))}</title>'
            f'</circle>'
        )
        for (x, y), label in zip(
            xy,
            labels,
        )
    ]

    output.with_suffix('.svg').write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'width="600" height="600">'
        + ''.join(marks)
        + '</svg>'
    )

    return coordinates