"""Measure FB gradients and counterfactual Adam updates from a frozen checkpoint."""
import argparse
from collections import defaultdict
import copy
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bfm.data.feature_cache import FeatureCache, find_cache
from bfm.data.sharpa import SharpaDataset
from bfm.data.splits import manifest_path
from bfm.data.visual_replay import VisualReplayBuffer
from bfm.fb.agent import FBAgent, TrainConfig
from bfm.fb.checkpoint import load_payload, resume_agent
from bfm.fb.losses import reduce_forward
from bfm.fb.model import ModelConfig
from bfm.fb.runtime import checkpoint_digest


def stats(values, saturation=False):
    x = values.detach().flatten().double()
    if not len(x):
        return {}
    absolute = x.abs()
    measurements = dict(mean=float(x.mean()), rms=float(x.square().mean().sqrt()),
                        p95_abs=float(absolute.quantile(.95)), max_abs=float(absolute.max()))
    if saturation:
        measurements['saturation'] = float((absolute > .99).double().mean())
    return measurements


def add_stats(row, prefix, values, *, saturation=False):
    result = stats(values, saturation)
    row.update({f'{prefix}/{name}': value for name, value in result.items()})


def parameter_groups(agent):
    ids = {id(parameter): i for i, parameter in enumerate(agent.fb_parameters)}
    groups = {'fb': list(ids.values())}
    modules = {'forward': agent.model.forwards, 'backward': agent.model.backward}
    if agent.target_fusion is not None:
        modules['fusion'] = agent.model.observation_encoder.fusion
    for name, module in modules.items():
        groups[name] = [ids[id(p)] for p in module.parameters()]
        if name == 'fusion':
            for layer, child in module.named_modules():
                if list(child.parameters(recurse=False)):
                    groups[f'fusion/{layer}'] = [ids[id(p)] for p in child.parameters(recurse=False)]
    return groups


def norm(vector, indices):
    return vector[indices].norm()


def component_gradients(loss, metrics, parameters, ortho_coef):
    components = {
        'off_diagonal': metrics['fb_off_diagonal_loss'],
        'diagonal': metrics['fb_diagonal_loss'],
        'orthogonality': ortho_coef * metrics['backward_orthogonality_loss'],
        'total': loss,
    }
    gradients = {}
    for label, objective in components.items():
        values = torch.autograd.grad(objective, parameters, allow_unused=True, retain_graph=label != 'total')
        gradients[label] = tuple(torch.zeros_like(p) if g is None else g.detach()
                                 for g, p in zip(values, parameters))
    return gradients


def adam_trials(agent, total_gradient, groups, thresholds, scales, row):
    """Each trial starts from the same parameters and saved Adam moments."""
    parameters, optimizer = agent.fb_parameters, agent.fb_optimizer
    with torch.no_grad():
        original = [p.detach().clone() for p in parameters]
        saved_adam = copy.deepcopy(optimizer.state_dict())
        parameter_norms = torch.stack([p.norm() for p in original])
        try:
            for threshold in thresholds:
                for scale in scales:
                    label = f'adam/clip={threshold:g}/scale={scale:g}'
                    optimizer.load_state_dict(copy.deepcopy(saved_adam))
                    for p, initial, g in zip(parameters, original, total_gradient):
                        p.copy_(initial)
                        p.grad = g.mul(scale)
                    pre = torch.nn.utils.clip_grad_norm_(
                        parameters, threshold if threshold > 0 else math.inf, error_if_nonfinite=True)
                    post = torch.stack([p.grad.norm() for p in parameters])
                    optimizer.step()
                    delta = torch.stack([(p - initial).norm() for p, initial in zip(parameters, original)])
                    row[f'{label}/pre'] = float(pre)
                    row[f'{label}/clipped'] = int(0 < threshold < pre)
                    row[f'{label}/ratio'] = float(post.norm() / pre) if pre > 0 else None
                    for name, indices in groups.items():
                        row[f'{label}/{name}/post'] = float(norm(post, indices))
                        row[f'{label}/{name}/delta'] = float(norm(delta, indices))
                        base = norm(parameter_norms, indices)
                        row[f'{label}/{name}/relative_delta'] = float(norm(delta, indices) / base) if base > 0 else None
        finally:
            for parameter, initial in zip(parameters, original):
                parameter.copy_(initial)
            optimizer.zero_grad(set_to_none=True)
            optimizer.load_state_dict(saved_adam)


def diagnose_batch(agent, batch, policy_dt, groups, thresholds, scales, *, activations=True):
    row, handles, outputs = {}, [], defaultdict(list)

    def observe(name, module):
        def hook(_module, _args, value):
            outputs[name].append(value.detach())
        handles.append(module.register_forward_hook(hook))

    if activations and agent.target_fusion is not None:
        for name, module in agent.model.observation_encoder.fusion.named_modules():
            if not list(module.children()):
                observe(f'fusion/{name}', module)
    observe('target_b', agent.target_B)
    for i, module in enumerate(agent.target_F):
        observe(f'target_f/{i}', module)
    try:
        loss, metrics, (_, forwards, backwards, z, _, _, _, _) = agent._fb_batch(
            batch, policy_dt, diagnostics=True)
    finally:
        for handle in handles:
            handle.remove()

    row.update({key: float(value.detach()) for key, value in {'fb_loss': loss, **metrics}.items()})
    with torch.no_grad():
        target_f = torch.stack([outputs[f'target_f/{i}'][0] for i in range(len(agent.target_F))])
        discount = agent.cfg.discount ** (batch['duration'].to(forwards) / policy_dt)
        terminal = batch['terminated'].to(forwards.device)
        truncated = batch['truncated'].to(forwards.device) if 'truncated' in batch else torch.zeros_like(terminal)
        discount *= ~terminal
        target = reduce_forward(target_f @ outputs['target_b'][0].T, agent.cfg.fb_pessimism)
        predictions = forwards @ backwards.T
        residual = predictions - (discount[:, None] * target).unsqueeze(0)
        off = ~torch.eye(len(z), device=z.device, dtype=torch.bool)
        for name, values in {
            'residual/off': residual[:, off], 'residual/diag': residual.diagonal(dim1=-2, dim2=-1),
            'residual/terminated_off': residual[:, off & terminal[:, None]],
            'residual/truncated_off': residual[:, off & truncated[:, None]],
            'residual/continuing_off': residual[:, off & ~(terminal | truncated)[:, None]],
            'score/target_gap_off': (predictions - target)[:, off],
            'score/discount_correction_off': ((1 - discount[:, None]) * target)[off],
            'discount': discount, 'duration': batch['duration'],
            'representation/forward_norm': forwards.norm(dim=-1),
            'representation/backward_norm': backwards.norm(dim=-1),
            'representation/target_forward_norm': target_f.norm(dim=-1),
            'representation/target_backward_norm': outputs['target_b'][0].norm(dim=-1),
            'representation/z_norm': z.norm(dim=-1),
        }.items():
            add_stats(row, name, values)
        row['terminated_fraction'] = float(terminal.float().mean())
        row['truncated_fraction'] = float(truncated.float().mean())
        row['unique_transition_fraction'] = len(np.unique(batch['indices'])) / len(z) if 'indices' in batch else None
        if activations:
            for name, tensors in outputs.items():
                if not name.startswith('fusion/'):
                    continue
                layer = agent.model.observation_encoder.fusion.get_submodule(name.removeprefix('fusion/'))
                for endpoint, values in zip(('obs', 'next_obs'), tensors):
                    add_stats(row, f'activation/{endpoint}/{name}', values,
                              saturation=isinstance(layer, torch.nn.Tanh))
            for endpoint in ('observation', 'next_observation'):
                value = batch[endpoint]
                if isinstance(value, dict):
                    for name, tensor in value.items():
                        add_stats(row, f'input/{endpoint}/{name}', tensor)
                    add_stats(row, f'input/{endpoint}/proprio_normalized',
                              agent.model.normalizer(value['proprio'].to(forwards)))
    gradients = component_gradients(loss, metrics, agent.fb_parameters, agent.cfg.orthonormalization_coefficient)
    # Reduce each tensor once. Aggregate by parameter indices without flattening the whole model.
    for label, vector in gradients.items():
        norms = torch.stack([g.norm() for g in vector])
        for name, indices in groups.items():
            row[f'gradient/{label}/{name}'] = float(norm(norms, indices))
    for left, right in combinations(('off_diagonal', 'diagonal', 'orthogonality'), 2):
        dots = torch.stack([(a.double() * b).sum() for a, b in zip(gradients[left], gradients[right])])
        for name, indices in groups.items():
            product = row[f'gradient/{left}/{name}'] * row[f'gradient/{right}/{name}']
            cosine = float(dots[indices].sum()) / product if product > 0 else None
            row[f'cosine/{left}:{right}/{name}'] = max(-1., min(1., cosine)) if cosine is not None else None
    if thresholds:
        adam_trials(agent, gradients['total'], groups, thresholds, scales, row)
    if any(x is not None and not math.isfinite(x) for x in row.values()):
        raise FloatingPointError('Non-finite diagnostic result')
    return row


def write_results(output, metadata, rows):
    output.mkdir(parents=True, exist_ok=False)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    summary = {}
    for key in columns:
        values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
        if values and key != 'batch':
            summary[key] = dict(n=len(values), median=float(np.median(values)),
                                p95=float(np.quantile(values, .95)), max=float(max(values)))
            if key.endswith('/clipped'):
                summary[key]['fraction'] = float(np.mean(values))
    (output / 'results.json').write_text(json.dumps(
        {'metadata': metadata, 'summary': summary, 'batches': rows}, allow_nan=False, indent=2) + '\n')
    with (output / 'batches.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def real_run(args):
    payload = load_payload(args.checkpoint)
    config = payload['run_config']
    ids = {config.get('experiment_id'), Path(config.get('output_dir', '')).name}
    if args.expect_run_id is not None and args.expect_run_id not in ids:
        raise ValueError('Checkpoint experiment_id and run directory differ from --expect-run-id')
    model = ModelConfig(**payload['model_config'])
    if model.observation_profile != 'vision_proprio_v1':
        raise ValueError('Real diagnostics require visual Sharpa data and a frozen feature cache')
    train = TrainConfig(**payload['train_config'])
    source = args.dataset or config.get('dataset_manifest')
    if not source:
        raise ValueError('Supply --dataset or a checkpoint containing run_config.dataset_manifest')
    source = manifest_path(source).resolve()
    data = SharpaDataset(source, split='train', outcome=config.get('outcome', 'all'),
                         observation_profile=model.observation_profile)
    if data.ids != payload['training_episode_ids']:
        raise ValueError('Train episode IDs do not match checkpoint')
    replay = VisualReplayBuffer(data, config.get('seed', 0), cameras=model.vision['cameras'])
    agent = FBAgent(model, train, args.device, initialize_pretrained=False)
    resume_agent(payload, agent, replay, data)
    cache = find_cache(source, args.feature_cache or config.get('feature_cache'))
    if cache is None:
        raise ValueError('Existing compatible feature cache required; pass --feature-cache')
    replay.feature_cache = FeatureCache(cache, data, agent.model.observation_encoder)
    thresholds = sorted(set([train.gradient_clip_norm, *args.clip]))
    groups = parameter_groups(agent)
    size = args.batch_size if args.batch_size is not None else config['batch_size']
    if size < 2:
        raise ValueError('Batch size must be at least two')
    rows = []
    for i in range(args.batches):
        batch = replay.sample_transitions(size, include_indices=True)
        rows.append({'batch': i, **diagnose_batch(agent, batch, data.contract.policy_dt,
                                                  groups, thresholds, args.loss_scale)})
        if (i + 1) % 10 == 0 or i + 1 == args.batches:
            print(f'Completed {i+1}/{args.batches} diagnostic batches', file=sys.stderr)
    metadata = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_digest(args.checkpoint),
                    step=agent.step, run_config=config, model_config=payload['model_config'],
                    train_config=payload['train_config'], dataset=str(source), dataset_fingerprint=data.fingerprint,
                    feature_cache=str(cache.resolve()), policy_dt=data.contract.policy_dt,
                    batch_size=size, batches=args.batches, device=str(args.device), torch_version=str(torch.__version__),
                    matmul_precision=torch.get_float32_matmul_precision(),
                    cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32,
                    protocol='Sequential replay draws, independent single Adam steps from restored checkpoint parameters and moments')
    write_results(args.output, metadata, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--dataset', type=Path, help='Train manifest or its directory, overriding checkpoint path')
    parser.add_argument('--feature-cache', type=Path, help='Existing compatible cache, overriding checkpoint path')
    parser.add_argument('--expect-run-id', help='Require this experiment_id or run directory name in checkpoint metadata')
    parser.add_argument('--device', type=torch.device, default=torch.device('cpu'))
    parser.add_argument('--batch-size', type=int, help='Defaults to checkpoint batch size')
    parser.add_argument('--batches', type=int, default=100)
    parser.add_argument('--clip', type=float, nargs='*', default=[0.], help='Additional Adam clip bounds, 0 disables')
    parser.add_argument('--loss-scale', type=float, nargs='+', default=[1.])
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    args.loss_scale = sorted(set(args.loss_scale))
    if args.batches < 1 or any(not math.isfinite(v) or v < 0 for v in args.clip):
        parser.error('Use a positive batch count and finite nonnegative clip thresholds')
    if any(not math.isfinite(v) or v <= 0 for v in args.loss_scale):
        parser.error('Loss scales must be finite and positive')
    if args.output.exists():
        parser.error('Output directory already exists')
    real_run(args)


if __name__ == '__main__':
    main()
