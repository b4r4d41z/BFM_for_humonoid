"""Reward-free offline FB training. No task rewards are computed here."""
from dataclasses import asdict
import json
from pathlib import Path
import random
import shutil
import subprocess
import uuid
from contextlib import ExitStack

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from bfm.data.dataset import BFMDataset
from bfm.data.replay_buffer import BFMReplayBuffer
from .agent import FBAgent, TrainConfig
from .model import ModelConfig
from .checkpoint import save_checkpoint, load_payload, resume_agent
from .validation import PeriodicValidation, ValidationConfig, checkpoint_selection


def train(config, *, resume=None):
    allowed = {
        "dataset_schema",
        "dataset_manifest",
        "output_dir",
        "seed",
        "device",
        "batch_size",
        "training_steps",
        "checkpoint_interval",
        "logging_interval",
        "reference_count",
        "reference_seed",
        "model",
        "train",
        "observation_profile",
        "vision",
        "outcome",
        "feature_cache",
        "allow_sampled_control_approximation",
        "validation",
        "experiment_id",
    }
    if set(config) - allowed:
        raise ValueError(f"Unknown training keys: {set(config)-allowed}")

    cfg = {
        "seed": 0,
        "device": "cpu",
        "batch_size": 256,
        "training_steps": 100000,
        "checkpoint_interval": 10000,
        "logging_interval": 100,
        "reference_count": 4096,
        "reference_seed": 17,
        "model": {},
        "train": {},
        **config,
    }

    if cfg["batch_size"] < 2 or any(
        cfg[k] < 1
        for k in (
            "training_steps",
            "checkpoint_interval",
            "logging_interval",
            "reference_count",
        )
    ):
        raise ValueError("Positive training counts and batch_size>=2 required")

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)

    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)

    if not resume and (output / "metrics.jsonl").exists():
        raise FileExistsError(
            "Output already contains a run; use --resume or a new output directory"
        )

    schema = cfg.get(
        "dataset_schema", "measured_v2"
    )  # Explicit old programmatic compatibility.
    profile = cfg.get("observation_profile", "task56")
    visual = profile == "vision_proprio_v1"

    validation_cfg = ValidationConfig(**cfg.get("validation", {}))
    if validation_cfg.enabled and not visual:
        raise ValueError("Periodic validation requires visual Sharpa training")

    if profile not in ("task56", "vision_proprio_v1") or (
        visual and schema not in ("sharpa_v3","sharpa_v4","sharpa_decoupled_v4")
    ):
        raise ValueError("Observation profile incompatible with dataset schema")

    if schema in ("sharpa_v3","sharpa_v4","sharpa_decoupled_v4"):
        from bfm.data.sharpa import SharpaDataset

        data = SharpaDataset(
            cfg["dataset_manifest"],
            split="train",
            observation_profile=profile,
            outcome=cfg.get("outcome", "all"),
        )
        if data.schema_version != ({'sharpa_v3':'3.0.0','sharpa_v4':'4.0.0','sharpa_decoupled_v4':'4.1.0'}[schema]):raise ValueError('Training dataset schema mismatch')
    elif schema == "measured_v2":
        data = BFMDataset(cfg["dataset_manifest"], split="train")
    else:
        raise ValueError(
            "dataset_schema must be sharpa_v3 or legacy measured_v2"
        )

    if schema=='sharpa_decoupled_v4' and cfg.get('allow_sampled_control_approximation') is not True:
        raise ValueError('Decoupled snapshots require explicit allow_sampled_control_approximation=true; history is not an exact held action')
    if visual:
        from bfm.data.feature_cache import find_cache
        from bfm.data.visual_replay import VisualReplayBuffer
        from .observation import VisionConfig

        cache_path = find_cache(data.manifest_path, cfg.get("feature_cache"))
        if cache_path is not None:
            cfg["feature_cache"] = str(cache_path.resolve())
        vision = asdict(VisionConfig(**cfg.get("vision", {})))
        replay = VisualReplayBuffer(
            data,
            cfg["seed"],
            cameras=vision["cameras"],
        )
        state_dim = vision["embedding_dim"]
    else:
        if cfg.get("feature_cache"):
            raise ValueError("Feature cache requires vision_proprio_v1")
        if cfg.get("vision"):
            raise ValueError("task56 cannot have vision configuration")

        replay = BFMReplayBuffer(data.episodes, cfg["seed"], dataset=data)
        vision, state_dim = {}, replay.data["observation"].shape[-1]

    requested = {
        "state_dim": state_dim,
        "action_dim": replay.data["action"].shape[-1],
        **cfg["model"],
        "observation_profile": profile,
        "vision": vision,
    }

    if (
        requested["state_dim"] != state_dim
        or requested["action_dim"] != replay.data["action"].shape[-1]
    ):
        raise ValueError("Model dimensions disagree with measured dataset")

    payload = load_payload(resume) if resume else None

    if payload and visual:
        # Reuse checkpoint-contained weights without redownloading the backbone.
        saved = payload["model_config"]["vision"]

        for k, value in cfg.get("vision", {}).items():
            if (
                k == "revision"
                and value
                == payload["run_config"]
                .get("vision", {})
                .get("revision")
            ):
                continue  # Original requested alias already resolved in model_config.

            if saved.get(k) != value:
                raise ValueError(
                    f"Resume visual configuration mismatch: {k}"
                )

        requested["vision"] = saved

    model_cfg = ModelConfig(**requested)

    agent = FBAgent(
        model_cfg,
        TrainConfig(**cfg["train"]),
        cfg["device"],
        initialize_pretrained=not bool(resume),
    )

    if not resume:
        agent.latent_sampler.bind(replay, seed=cfg["seed"])
    refs, ref_ids = replay.reference_states(
        cfg["reference_count"],
        cfg["reference_seed"],
    )

    if resume:
        for k in (
            "batch_size",
            "seed",
            "reference_count",
            "reference_seed",
        ):
            if payload["run_config"][k] != cfg[k]:
                raise ValueError(
                    f"Resume changes deterministic setting {k}"
                )

        resume_agent(
            payload,
            agent,
            replay,
            data,
        )

        refs, ref_ids = (
            payload["reference_states"],
            payload["reference_indices"],
        )

        if cfg["training_steps"] <= agent.step:
            raise ValueError(
                "training_steps must exceed the resumed checkpoint step"
            )
    else:
        agent.model.normalizer.fit(
            torch.cat(
                (
                    replay.data["observation"],
                    replay.data["next_observation"],
                )
            )
        )

    if cfg.get("feature_cache"):
        from bfm.data.feature_cache import FeatureCache
        replay.feature_cache = FeatureCache(cfg["feature_cache"], data, agent.model.observation_encoder)

    agent.latent_sampler.prepare(agent.step)
    dataset_info = None
    validator = None
    selection = payload.get("checkpoint_selection") if payload else None
    if visual:
        from bfm.data.dataset_info import describe_dataset, write_json

        cfg["dataset_manifest"] = str(data.manifest_path)
        dataset_info = describe_dataset(data.manifest_path, cfg.get("feature_cache"))
        source = Path(__file__).resolve().parents[2]
        revision = None
        dirty = None
        if shutil.which("git"):
            revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source, capture_output=True,
                                      text=True, check=False).stdout.strip() or None
            if revision is not None:
                status = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=source,
                                        capture_output=True, check=False).returncode
                dirty = {0: False, 1: True}.get(status)
        dataset_info.update(dataset_fingerprint=data.fingerprint, training_episode_ids=data.ids,
                            source_revision=revision, source_dirty=dirty,
                            latent_sampling=asdict(agent.cfg.latent_sampling))

    if validation_cfg.enabled:
        validator = PeriodicValidation(data, replay.feature_cache, data.manifest_path, cfg.get("feature_cache"),
                                       agent.model.observation_encoder, validation_cfg)
        selection = checkpoint_selection(output.resolve(), resume, payload, validator)
        cfg["validation"] = asdict(validation_cfg)
    if dataset_info is not None:
        write_json(output / "dataset_info.json", dataset_info)
    cfg["experiment_id"] = ((payload["run_config"].get("experiment_id") if payload else None)
                            or cfg.get("experiment_id") or uuid.uuid4().hex)
    cfg["model"] = asdict(agent.model.cfg)
    cfg["train"] = asdict(agent.cfg)
    cfg["observation_profile"] = profile

    (output / "config.json").write_text(
        json.dumps(cfg, indent=2)
    )

    writer = SummaryWriter(
        log_dir=str(output / "tensorboard")
    )

    try:
        with ExitStack() as stack:
            log = stack.enter_context((output / "metrics.jsonl").open("a"))
            if validator is not None:
                val_log = stack.enter_context((output / "validation_metrics.jsonl").open("a"))
            while agent.step < cfg["training_steps"]:
                next_step = agent.step + 1
                log_step = (next_step % cfg["logging_interval"] == 0
                            or next_step == 1 or next_step == cfg["training_steps"])
                metrics = agent.update(
                    replay.sample_transitions(
                        cfg["batch_size"], include_indices=agent.cfg.latent_sampling.mode != "random"
                    ),
                    policy_dt=data.contract.policy_dt,
                    latent_metrics=log_step,
                )

                if log_step:
                    record = {
                        "step": agent.step,
                        **metrics,
                    }

                    line = json.dumps(
                        record,
                        allow_nan=False,
                    )

                    print(
                        line,
                        flush=True,
                    )

                    log.write(line + "\n")
                    log.flush()

                    for key, value in metrics.items():
                        if isinstance(
                            value,
                            (int, float, np.integer, np.floating),
                        ):
                            writer.add_scalar(
                                key,
                                float(value),
                                agent.step,
                            )
                        elif torch.is_tensor(value) and value.numel() == 1:
                            writer.add_scalar(
                                key,
                                value.detach().item(),
                                agent.step,
                            )

                    writer.flush()

                if validator is not None and (agent.step % validation_cfg.interval == 0
                                              or agent.step == cfg["training_steps"]):
                    record = validator.evaluate(agent)
                    score = float(record[validation_cfg.selection_metric])
                    improved = (selection["best_validation_score"] is None
                                or score < selection["best_validation_score"])
                    if improved and validation_cfg.save_best:
                        selection.update(best_validation_score=score, best_training_step=agent.step)
                        save_checkpoint(output / "best.pt", agent, replay, data, refs, ref_ids, cfg,
                                        selection=selection, dataset_info=dataset_info)
                    write_json(output / "checkpoint_selection.json", selection)
                    val_log.write(json.dumps(record, allow_nan=False) + "\n")
                    val_log.flush()
                    aliases = {"normalized_action_mse": "action_mse", "normalized_action_mae": "action_mae"}
                    for key, value in record.items():
                        if key not in ("step", "transitions") and isinstance(value, (float, int, np.floating)):
                            writer.add_scalar(f"validation/{aliases.get(key, key)}", float(value), agent.step)
                    writer.flush()

                if (
                    agent.step % cfg["checkpoint_interval"] == 0
                    or agent.step == cfg["training_steps"]
                ):
                    save_checkpoint(
                        output / "last.pt",
                        agent,
                        replay,
                        data,
                        refs,
                        ref_ids,
                        cfg,
                        selection=selection,
                        dataset_info=dataset_info,
                    )
    finally:
        writer.flush()
        writer.close()

    return output / "last.pt"