"""Read-only periodic validation for the visual FB trainer."""
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from .agent import TrainConfig
from .checkpoint import load_payload, restore_rng, rng_state
from .latent_sampler import validation_latents
from .latents import balanced_task, embed_episodes
from .model import ModelConfig
from .offline_evaluation import action_metrics, check_contract, check_overlap, heldout_replay


@dataclass(frozen=True)
class ValidationConfig:
    enabled: bool = False
    interval: int = 10000
    batch_size: int = 64
    selection_metric: str = 'normalized_action_mse'
    save_best: bool = True

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.save_best) is not bool:
            raise ValueError('Validation enabled and save_best must be boolean')
        if type(self.interval) is not int or self.interval < 1 or type(self.batch_size) is not int or self.batch_size < 2:
            raise ValueError('Validation requires interval >= 1 and batch_size >= 2')
        if self.selection_metric != 'normalized_action_mse':
            raise ValueError('Validation selection_metric must be normalized_action_mse')


class PeriodicValidation:
    def __init__(self, training, cache, source, cache_path, encoder, config):
        self.config = config
        self.training = training
        self.cache = cache
        self.references = [identity for identity, root in zip(training.ids, training.roots)
                           if root.attrs.get('success') is True]
        if not self.references:
            raise ValueError('Validation requires usable successful Train reference episodes')
        self.replay = heldout_replay(source, 'validation', encoder, cache_path)
        check_contract(self.replay.dataset, training.schema_version, training.contract.to_dict(),
                       control=getattr(training, 'control_metadata', None),
                       execution=training.roots[0].attrs.get('execution'))
        check_overlap(self.replay.dataset, training.ids, self.references)
        size = int(self.replay.offsets[-1])
        # The same fixed rows and torch seed are used at every checkpoint.
        count = max(2, min(config.batch_size, size))
        self.indices = np.random.default_rng(42).choice(size, count, replace=size < 2)
        self.conditioned_indices = np.random.default_rng(42).integers(size, size=count)

    @torch.no_grad()
    def evaluate(self, agent):
        model = agent.model
        modes = [(module, module.training) for module in model.modules()]
        rng = rng_state()
        try:
            model.eval()
            episodes = embed_episodes(model, self.training, self.cache, self.config.batch_size,
                                      successful_only=True, progress=False)
            z = balanced_task(model, episodes)
            result = action_metrics(model, self.replay, z, self.config.batch_size)
            torch.manual_seed(42)
            config = agent.cfg.latent_sampling
            rows = self.indices if config.mode == 'random' else self.conditioned_indices
            diagnostic_z = validation_latents(model, config, self.replay, rows, episodes,
                                              seed=42, global_z=z)
            # Fixed validation observations, two Train-derived tasks. Skip a degenerate pair.
            means = torch.stack([episode['embeddings'].mean(0) for episode in episodes]).to(model.device)
            indices = torch.where(means.norm(dim=-1) >= 1e-8)[0]
            usable = means[indices]
            pair = None
            if len(usable) > 1:
                directions = model.project_z(usable)
                global_z = z.to(model.device)
                cosine = torch.nn.functional.cosine_similarity(directions, global_z, dim=-1)
                farthest = cosine.argmin()
                if cosine[farthest] < 1 - 1e-6:
                    pair = (global_z, directions[farthest])
                    result['sensitivity_train_episode_id'] = episodes[int(indices[farthest])]['episode_id']
                    result['actor/z_pair_cosine'] = float(cosine[farthest])
            diagnostic = agent.fb_diagnostics(self.replay.transitions(rows),
                                              policy_dt=self.training.contract.policy_dt, z=diagnostic_z, sensitivity_z=pair)
            if not all(np.isfinite(value) for value in diagnostic.values()):
                raise FloatingPointError('Nonfinite validation FB diagnostics')
            return {'step': agent.step, 'subset': 'validation', 'reference_episode_ids': self.references,
                    'dataset_fingerprint': self.replay.dataset.fingerprint, 'latent_sampling_mode': config.mode,
                    **result, **diagnostic}
        finally:
            for module, mode in modes:
                module.training = mode
            restore_rng(rng)


def checkpoint_selection(output, resume, payload, validator):
    """Recover the metric from the actual best checkpoint or its saved history."""
    selection = {
        'selection_metric': validator.config.selection_metric,
        'validation_interval': validator.config.interval,
        'validation_fingerprint': validator.replay.dataset.fingerprint,
        'best_validation_score': None, 'best_training_step': None,
    }

    def checked(saved):
        prior = saved.get('checkpoint_selection')
        if prior is None:
            return None
        for key in ('selection_metric', 'validation_fingerprint'):
            if prior[key] != selection[key]:
                raise ValueError(f'Resume validation identity differs: {key}')
        return prior

    prior = checked(payload) if payload else None
    best_path = output / 'best.pt'
    if best_path.exists() and not resume:
        raise FileExistsError('Existing best.pt requires --resume or a new run directory')
    source_best = Path(resume).resolve().with_name('best.pt') if resume else None
    paths = dict.fromkeys(path for path in (best_path, source_best) if path is not None and path.is_file())
    chosen = None
    if prior is not None:
        for key in ('best_validation_score', 'best_training_step'):
            selection[key] = prior[key]
    for path in paths:
        candidate = load_payload(path)
        saved = checked(candidate)
        if (saved is None or saved['best_training_step'] != candidate['step']
                or saved['best_validation_score'] is None
                or candidate['dataset_fingerprint'] != payload['dataset_fingerprint']
                or ModelConfig(**candidate['model_config']) != ModelConfig(**payload['model_config'])
                or TrainConfig(**candidate['train_config']) != TrainConfig(**payload['train_config'])
                or candidate['run_config'].get('experiment_id') != payload['run_config'].get('experiment_id')):
            raise ValueError(f'Best checkpoint is incompatible with resume: {path}')
        if chosen is None or saved['best_validation_score'] < chosen[0]:
            chosen = (saved['best_validation_score'], path, saved['best_training_step'])

    if chosen is not None:
        score, path, step = chosen
        if selection['best_validation_score'] is not None and score > selection['best_validation_score']:
            raise ValueError('Best checkpoint is worse than the best score saved in the resume state')
        selection.update(best_validation_score=score, best_training_step=step)
        if path != best_path:
            with tempfile.TemporaryDirectory(dir=output) as directory:
                staged = Path(directory) / 'best.pt'
                shutil.copyfile(path, staged)
                os.replace(staged, best_path)
    elif selection['best_training_step'] is not None and validator.config.save_best:
        raise ValueError('Cannot recover best.pt recorded in the resume checkpoint')
    return selection
