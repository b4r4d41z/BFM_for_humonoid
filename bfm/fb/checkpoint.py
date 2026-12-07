from dataclasses import asdict
import os
from pathlib import Path
import random
import uuid

import numpy as np
import torch

from bfm.contracts.kuavo import KuavoContract, STATE_DIM, STATE_FIELDS
from bfm.data.schema import SCHEMA_VERSION
from .agent import TrainConfig
from .model import FBModel, ModelConfig


def rng_state():
    n = np.random.get_state()
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python": random.getstate(), "numpy": (n[0], n[1].tolist(), n[2], n[3], n[4])}


def restore_rng(state):
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))


def save_checkpoint(path, agent, replay, dataset, reference_states, reference_indices, run_config, *,
                    selection=None, dataset_info=None):
    payload = {
        "format": ("vanilla_fb_sharpa_decoupled_v4" if dataset.schema_version == "4.1.0" else "vanilla_fb_sharpa_v4" if dataset.schema_version == "4.0.0" else "vanilla_fb_sharpa_v3") if getattr(dataset, "schema_version", None) in ("3.0.0","4.0.0","4.1.0") else "vanilla_fb_v1",
        "schema_version": getattr(dataset, "schema_version", SCHEMA_VERSION),
        "model_config": asdict(agent.model.cfg), "train_config": asdict(agent.cfg),
        "model": agent.model.state_dict(), "target_F": agent.target_F.state_dict(), "target_B": agent.target_B.state_dict(),
        "fb_optimizer": agent.fb_optimizer.state_dict(), "actor_optimizer": agent.actor_optimizer.state_dict(),
        "step": agent.step, "clip_counts": dict(agent.clip_counts), "rng": rng_state(), "replay_rng": replay.state_dict(),
        "contract": dataset.contract.to_dict(), "state_fields": getattr(dataset, "state_fields", list(STATE_FIELDS)),
        "dataset_fingerprint": dataset.fingerprint, "training_episode_ids": dataset.ids,
        "dataset_manifest": dataset.manifest, "run_config": run_config,
        "reference_states": reference_states.cpu(), "reference_indices": reference_indices,
    }
    sampler_state = agent.latent_sampler.state_dict()
    if sampler_state is not None:
        payload["latent_sampler"] = sampler_state
    if getattr(dataset,'schema_version',None)=='4.0.0':
        payload['execution']=dataset.roots[0].attrs['execution']
        if any(r.attrs['execution']!=payload['execution'] for r in dataset.roots):raise ValueError('Mixed executor configurations')
    if getattr(dataset,'schema_version',None)=='4.1.0':
        payload['control_architecture']='decoupled_teleoperation_v1'
        payload['robot']='kuavo_s40_sharpa'
        payload['control']=dataset.control_metadata
    if selection is not None:
        payload['checkpoint_selection'] = selection
    if dataset_info is not None:
        payload['dataset_info'] = dataset_info
    payload['observation_profile'] = agent.model.cfg.observation_profile
    if agent.model.observation_encoder is not None:
        payload['observation_identity'] = agent.model.observation_encoder.identity()
        payload['target_fusion'] = agent.target_fusion.state_dict()
        # Compact backward reference embeddings are enough for reward inference;
        # avoid embedding thousands of raw RGB frames in every checkpoint.
        with torch.no_grad():
            payload['reference_backward'] = torch.cat([
                agent.model.backward_map(replay.observations(reference_indices[i:i+32], 'next_obs')).cpu()
                for i in range(0, len(reference_indices), 32)])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}-{uuid.uuid4().hex}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_payload(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") in ("vanilla_fb_sharpa_v3","vanilla_fb_sharpa_v4","vanilla_fb_sharpa_decoupled_v4"):
        from bfm.contracts.sharpa import contract_for, FIELDS
        version="4.1.0" if payload["format"]=="vanilla_fb_sharpa_decoupled_v4" else "4.0.0" if payload["format"].endswith("v4") else "3.0.0"
        if payload.get("schema_version") != version or payload.get("contract") != contract_for(version).to_dict() or payload.get("state_fields") != list(FIELDS):
            raise ValueError("Sharpa checkpoint contract/order mismatch")
        if version=='4.0.0':
            from bfm.contracts.sharpa import execution_configuration
            execution_configuration(payload['execution'])
        if version=='4.1.0':
            from bfm.contracts.sharpa import DECOUPLED, decoupled_identity
            c=payload.get('control',{})
            if (payload.get('control_architecture')!=DECOUPLED or payload.get('robot')!='kuavo_s40_sharpa'
                    or c!=decoupled_identity(c.get('physics_hz')) or c.get('control_architecture')!=DECOUPLED
                    or c.get('execution_acknowledgements') is not False or c.get('policy_hz')!=15
                    or type(c.get('physics_hz')) is not int or c['physics_hz']<=0 or 'execution' in payload):
                raise ValueError('Invalid decoupled checkpoint control identity')
        cfg = ModelConfig(**payload["model_config"])
        TrainConfig(**payload["train_config"]).validate_model(cfg)
        if payload.get('observation_profile') != cfg.observation_profile:
            raise ValueError('Checkpoint observation profile mismatch; old collection-v2 checkpoints are unsupported')
        if cfg.observation_profile == 'vision_proprio_v1':
            from .observation import VisionConfig
            vision = asdict(VisionConfig(**cfg.vision))
            if payload.get('observation_identity') != {'observation_profile': cfg.observation_profile, **vision}:
                raise ValueError('Checkpoint visual configuration/identity mismatch')
            if cfg.state_dim != vision['embedding_dim'] or cfg.action_dim != 26:
                raise ValueError('Visual embedding/action dimension mismatch')
            if payload.get('reference_backward') is None or 'target_fusion' not in payload:
                raise ValueError('Visual checkpoint missing reward references/target fusion')
        elif (cfg.state_dim, cfg.action_dim) != (56, 26):
            raise ValueError("Sharpa task56 checkpoint requires 56D states and 26D actions")
        return payload
    if payload.get("format") != "vanilla_fb_v1" or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported FB checkpoint/schema")
    if payload.get("state_fields") != list(STATE_FIELDS):
        raise ValueError("Checkpoint state ordering mismatch")
    cfg = ModelConfig(**payload["model_config"])
    TrainConfig(**payload["train_config"]).validate_model(cfg)
    if (cfg.state_dim, cfg.action_dim) != (STATE_DIM, 8):
        raise ValueError("Checkpoint does not match KUAVO state/action view")
    KuavoContract(**payload["contract"])
    return payload


def load_model(path, device="cpu", *, expected_profile=None, expected_vision=None):
    payload = load_payload(path)
    cfg = ModelConfig(**payload['model_config'])
    if expected_profile is not None and expected_profile != cfg.observation_profile:
        raise ValueError('Checkpoint observation profile differs from requested runtime')
    if expected_vision is not None and expected_vision != cfg.vision:
        raise ValueError('Checkpoint visual configuration differs from requested runtime')
    model = FBModel(cfg, initialize_pretrained=False).to(device)
    model.load_state_dict(payload["model"])
    if model.observation_encoder is not None:
        from .observation import weights_digest
        if weights_digest(model.observation_encoder.backbone) != cfg.vision['weights_sha256']:
            raise ValueError('Frozen backbone weights checksum mismatch')
    model.eval().requires_grad_(False)
    return model, payload


def resume_agent(payload, agent, replay, dataset):
    if payload["dataset_fingerprint"] != dataset.fingerprint or payload["contract"] != dataset.contract.to_dict():
        raise ValueError("Resume dataset/contract differs from checkpoint")
    # Parse legacy checkpoints with the original random sampling default.
    saved_train = TrainConfig(**payload["train_config"])
    if saved_train.latent_sampling != agent.cfg.latent_sampling:
        raise ValueError("Resume latent sampling configuration differs from checkpoint")
    saved_model = ModelConfig(**payload["model_config"])
    if (saved_model.num_forward_networks != agent.model.cfg.num_forward_networks
            or saved_model.policy_distribution != agent.model.cfg.policy_distribution):
        raise ValueError("Resume Forward Network count or policy distribution differs from checkpoint")
    if (saved_train.actor_objective != agent.cfg.actor_objective
            or saved_train.advantage_weighting != agent.cfg.advantage_weighting):
        raise ValueError("Resume actor objective or advantage weighting configuration differs from checkpoint")
    if saved_model != agent.model.cfg or saved_train != agent.cfg:
        raise ValueError("Resume architecture or optimizer configuration mismatch")
    agent.model.load_state_dict(payload["model"])
    if agent.model.observation_encoder is not None:
        from .observation import weights_digest
        if weights_digest(agent.model.observation_encoder.backbone) != agent.model.cfg.vision['weights_sha256']:
            raise ValueError('Resume frozen backbone weights checksum mismatch')
    agent.target_F.load_state_dict(payload["target_F"])
    agent.target_B.load_state_dict(payload["target_B"])
    if agent.target_fusion is not None:
        agent.target_fusion.load_state_dict(payload['target_fusion'])
    agent.fb_optimizer.load_state_dict(payload["fb_optimizer"])
    agent.actor_optimizer.load_state_dict(payload["actor_optimizer"])
    agent.step = payload["step"]
    # Older checkpoints did not measure clipping. Count from the first measured update.
    counts = payload.get("clip_counts", dict.fromkeys(agent.clip_counts, 0))
    if (not isinstance(counts, dict) or counts.keys() != agent.clip_counts.keys()
            or any(type(n) is not int or n < 0 for n in counts.values())
            or not max(counts["fb"], counts["actor"]) <= counts["updates"] <= agent.step):
        raise ValueError("Invalid gradient clipping counts in checkpoint")
    agent.clip_counts = dict(counts)
    if agent.latent_sampler.replay is None:
        agent.latent_sampler.bind(replay, seed=payload["run_config"].get("seed", 0))
    agent.latent_sampler.load_state_dict(payload.get("latent_sampler"), step=agent.step)
    replay.load_state_dict(payload["replay_rng"])
    restore_rng(payload["rng"])
