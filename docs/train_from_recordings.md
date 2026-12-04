# Raw recordings to visual FB training

From the repository root, with `requirements-vision.txt` installed and the local
`models/dinov2-small` Git LFS weights materialized:

```bash
python tools/prepare_dataset.py --input /path/to/raw_recordings \
  --dataset-name orange_left --split-count 100 10 10 --split-seed 42 --device cuda:0
python tools/train_from_zarr.py data/zarr_decoupled_v4/orange_left \
  --device cuda:0 --steps 300000 --batch-size 64 --reference-count 1024 \
  --validation-interval 10000
python tools/analyze_experiment.py --run-dir runs/fb/zarr/<experiment_id> \
  --checkpoint best --device cuda:0
```

Preparation converts the recordings, assigns whole episodes, and then builds one
frozen DINOv2 cache for every episode. The default contract is decoupled-v4.
Use `--contract v4` or `--contract v3` for other recordings and select a matching
training configuration with `--config`. The default output follows the contract's
existing Zarr directory, with an optional dataset-name subdirectory. Use
`--output /path/to/prepared` to set the complete dataset directory. Raw recordings
stay at the input path.

Conversion accepts a raw episode directory or a directory containing episodes
with `episode.json`. It reads authoritative `recording_code.commit_sha`, calls the
strict converter, validates each store, and writes the existing Sharpa manifest.
Preparation attempts every recording unless a fatal error interrupts the batch.
Recording-local failures are listed with their reasons in `conversion_report.json`.
Preparation continues with the validated stores. Incompatible contracts, stale
or corrupt destinations, and batches with no usable episodes halt preparation.
`preparation_summary.json` records the conversion counts, exclusions, subset
episode/transition counts, split seed and dataset paths.

```text
data/zarr_decoupled_v4/orange_left/
  episode-<sha256 of source episode ID>.zarr/
  manifest.json
  conversion_report.json
  preparation_summary.json
  split.json
  feature_cache/
```

Use `--split-ratio 0.8 0.1 0.1` or provide three exact counts that sum to the
number of converted episodes. The defaults are 80/10/10 and seed 42. Ratio
rounding assigns remaining episodes by largest fractional remainder, breaking
ties in train, validation, test order. Small datasets can have empty subsets.
A saved split is reused when preparation is repeated with the same inputs and
assignments. A stale split must be explicitly regenerated before loading a subset.

For independent stages or existing converted data:

```bash
python tools/convert_recordings.py /path/to/raw_recordings --output /path/to/prepared
python tools/split_dataset.py /path/to/prepared --split-ratio 0.8 0.1 0.1 --split-seed 42
python tools/build_feature_cache.py /path/to/prepared --device cuda:0
```

Running `split_dataset.py` on an existing dataset replaces its assignment file.
It reads the manifest and source episode IDs and leaves Zarr stores and cached
embeddings in place. Legacy Sharpa manifests without a sidecar still use their
inline assignments. Legacy measured-v2 training is unaffected.

Recorder-time freshness defaults are centralized in
`configs/data_conversion/sharpa_v3.yaml`: 150 ms for each required source, matching
the existing Sharpa conversion guide. Camera skew is measured; a hard skew limit
is optional there. Independently arriving observations always use causal MCAP
receive-time selection. Policy cadence remains in the declared simulation clock.

The callback-rate collection-v3 metadata declares that bounded targets are
published on source callbacks and actions snapshot the latest target. Such a
command remains in force until replaced, regardless of receive-time distance to a
policy tick. Association uses the latest causal command and exact raw source header
plus `clamp(raw)==action`. A reordered arm publication requires the latest causal
raw identity and must precede the next policy record. Legacy recordings keep their
existing association rules. No controller-frequency or message-count assumption
is made; invalid canonical actions/provenance still abort conversion.

Progress prints one completion line per recording: `CONVERTED`,
`CONVERTED_WITH_SKIPS`, `REUSED`, or `FAILED`, with transitions or the failure.
Recording-local validation/MCAP errors are reported and subsequent inputs continue.
Failed recordings never contribute a new store or manifest entry. The destination's
`conversion_report.json` is written atomically, with per-recording identity/path,
status, total/excluded Actions, exclusion reasons and IDs, transitions, segments,
and exception type/message. Counts unavailable before decoding are JSON null.
A final summary repeats failed inputs and totals only successful/reused inputs.
The standalone conversion CLI exits 1 if any input failed. The unified preparation
CLI and Python `prepare()` API continue when a validated dataset is available. If no valid stores remain, all inputs are still
processed and reported, then `NoSuccessfulRecordings` is raised without publishing
an empty training manifest.

Invalid global settings, destination I/O/permissions, cancellation, unknown errors,
corrupt existing manifests/stores, duplicate identities and incompatible destination
contracts still abort. Existing artifacts with changed source/policy/converter keys
also abort: move them aside explicitly or use a fresh destination. A failed raw
source already represented by an existing store is likewise a destination conflict;
its old manifest is preserved, never silently republished as a successful new input.
Reports distinguish an aborted batch from a completed batch with recording failures.
Completed earlier stores remain valid and reusable. Temporary conversions are
removed on ordinary failures; even after process termination their hidden temporary
directories are never discovered as final stores. An existing store is validated
and its source metadata, raw MCAP bytes, conversion policy and converter version
must match before reuse; changed sources require explicitly moving the old output
aside. The original valid store is never overwritten.

The stand-alone converter preserves inline manifest assignments and assigns
new episodes to train in the manifest. Dataset loading uses `split.json` when
present. Converted stores from the previous revision can be split and cached
in place using the standalone commands. The converter's existing code-version
check still applies if you ask it to reuse a store from another revision.

Training loads only the train subset for Replay Buffer transitions, normalization,
and checkpoint references. To load validation independently, construct
`SharpaDataset(path, split="validation", observation_profile="vision_proprio_v1")`.
A `VisualReplayBuffer` can use the same `FeatureCache` with this dataset. Loading a
subset does not fit normalization or update a model.

Each training invocation starts a new run under `runs/fb/zarr/`; it does not overwrite
or silently resume training. For explicit resume use the existing low-level trainer.
On CPU or limited GPUs, a short real pretrained smoke run is:

```bash
python tools/train_from_zarr.py data/zarr_decoupled_v4/orange_left \
  --device cpu --steps 3 --batch-size 2 --feature-batch-size 1 --reference-count 2
```

`--config` optionally selects an existing training YAML. Count/device overrides are
optional diagnostics; normal use needs no output path, manifest, SHA or age flags.


## Training latent sampling

Set `train.latent_sampling` in the YAML passed to the existing training command
with `--config`. Omitting `latent_sampling` uses the original random spherical
sampler. For a mixture of random and Global Task Z conditioning, use the
FB-AW global-mixed preset. [Global-aligned latent sampling](fb_aw.md#global-aligned-latent-sampling)

```yaml
train:
  latent_sampling:
    mode: random
    episode_refresh_interval: 1000
```

```yaml
train:
  latent_sampling:
    mode: future_state
    episode_refresh_interval: 1000
```

```yaml
train:
  latent_sampling:
    mode: episode
    episode_refresh_interval: 1000
```

Merge the selected block into your training YAML to retain the other optimizer
settings. The interval must be a positive integer. It only schedules refreshes
in `episode` mode.

- `random` uses the existing Gaussian draw projected to radius `sqrt(latent_dim)`.
- `future_state` independently draws one later retained observation per replay
  row from its own segment. The current transition's next observation is the
  earliest candidate. The last transition can only choose its own final next
  observation, including at a terminal or truncation. Each update recomputes
  the chosen states' latents through the current encoder and backward network.
- `episode` averages the current backward embeddings for each successful Train
  episode and projects the mean once. It counts the shared endpoints of adjacent
  transitions once and includes the final next observation of each retained
  segment. A successful row uses its own episode latent. Rows whose episode
  lacks a positive success label draw independently and uniformly from the
  successful Train pool. The configured outcome filter still determines which
  rows are sampled. This mode requires at least one eligible episode with
  `success: true` and the existing shared feature cache for visual training.

Demonstration conditioning runs without gradients and uses the same detached
latent for the online forward prediction, target action and forward prediction,
and actor update. Training rows are sampled independently with replacement.
Given the current model and episode cache, a row's latent depends only on that
row and its own draw. The demonstration RNG uses a separate stream derived from
the experiment seed. Other rows' next observations still supply
the FB reference columns, and the diagonal uses each transition's actual next
observation. The FB loss and optimization schedule are unchanged.

In episode mode the cache is initialized after normalization and before the
first update. It is refreshed before the next update after each configured
number of completed steps. A refresh processes successful episodes in bounded
batches using cached DINOv2 features. This adds a periodic pass through the
successful episodes. Future-state mode instead adds one backward-encoding batch
per update. Both modes reuse the dataset's feature cache when available. The
frozen feature cache retains its existing format and identity. There is no random
latent fallback for missing or degenerate demonstration embeddings.

Checkpoints save the effective sampling configuration, the demonstration
sampler RNG, and the episode pool and refresh step when applicable. Resume uses
these saved values and rejects changes to the sampling configuration. Older
checkpoints resume with the default random configuration.

Validation action metrics keep their success-labeled Train reference task.
Validation FB diagnostics use fixed seeded draws separate from training. In
future-state mode the diagnostic uses futures from the held-out rows' own
segments. In episode mode it independently draws from the current successful
Train episode directions for each held-out row. Neither operation updates the
training RNG, sampler, cache, or model. The Test split is excluded from
training and periodic validation.

TensorBoard and `metrics.jsonl` report latent mean and population standard
deviation of the norm, mean pairwise cosine, per-coordinate population variance,
and effective rank at the regular logging steps. Effective rank is the
exponential of the entropy of the normalized centered covariance eigenvalues
and is zero for a constant batch. Demonstration modes also report the number of
distinct conditioning episodes sampled in the batch. Episode logs include
the latest refresh step, its wall-clock duration in seconds, and mean
`1 - cosine(old, new)` drift over matching episodes after a second refresh.
Wall-clock duration varies across otherwise identical runs.

## Training, validation and experiment analysis

Validation is opt-in for visual Sharpa training. `--validation` enables it at the
default interval of 10,000 steps. `--validation-interval N` enables it and sets the
interval. `--validation-batch-size N` controls the action and fixed FB diagnostic
batches. The final training step is also evaluated. Equivalent YAML:

```yaml
validation:
  enabled: true
  interval: 10000
  batch_size: 64
  selection_metric: normalized_action_mse
  save_best: true
```

The current backward map recomputes EpisodeBalancedZ using the successful Train
episodes available to that run. Normalized action MSE, MAE and contract-group MAE
are transition-weighted over all Validation episodes, with per-episode values
included in `validation_metrics.jsonl`. The FB diagnostic uses fixed seeded validation rows and bootstrap policy noise
with the selected latent sampling strategy. It uses
the current online and target networks with the training loss implementation.
A one-transition Validation set repeats its only row for the two-row FB estimator.
Validation restores the model mode and RNG and leaves optimizer and replay state
untouched. Validation requires a nonempty Validation subset and successful Train
references. Use the prepared cache to reuse frozen features across checkpoints.

Action agreement is a proxy for policy quality. Task success and simulator
performance require separate evaluation. FB loss describes the fitted objective.
View live training and validation metrics with:

```bash
tensorboard --logdir runs/fb/zarr --host 0.0.0.0 --port 6006
```

The run records its resolved config in `config.json` and dataset/cache
identities in `dataset_info.json`. `last.pt` follows the existing checkpoint
schedule. With `save_best` enabled, `best.pt` advances only when Validation MSE
strictly improves. The score, step and validation interval are recorded in
`checkpoint_selection.json` and the checkpoints. Resume with:

```bash
python tools/train_from_zarr.py "$DATASET" --resume "$RUN/last.pt" --steps 310000
```

Post-training analysis defaults to `--checkpoint best`. Select `--checkpoint last`
explicitly to analyze that checkpoint. `--dataset` and `--feature-cache` support
relocated inputs and verify their recorded identities. The analysis reuses
successful Train embeddings for task inference, episode and cluster analysis,
PCA, policy-time spectral analysis, and reward weighting. Set `--clusters N`
and optionally `--reward approach` or `--annotations rewards.json`. The default
`goal_proximity` is a positional proxy for reward-weighted analysis. The analysis
then evaluates the selected model and Train-derived global task on Test.

Each result is written under `$RUN/analysis/best/` or `$RUN/analysis/last/`.
`analysis_report.json` lists completed, skipped and failed stages and their
artifacts. This includes standalone SVG training curves with a best-step marker
when available. `--overwrite` archives the previous analysis directory before
rerunning. Checkpoint files and selection history are read-only to analysis.
Use Validation to choose the checkpoint before running the final Test evaluation.

## Post-training task inference and external simulator runtime

```text
raw MCAP -> prepare_dataset.py -> Zarr + manifest + split + feature cache
-> train_from_zarr.py -> last.pt
-> successful reference trajectories -> build_task_z.py -> task_z.pt
-> run_policy_ros.py -> ROS2 -> external Isaac simulator
```

Training Zarr contains actions, measured q/dq (adapted to 116D proprio), three
RGB views and their next observations, durations/timestamps, terminal/truncation
flags and reference-state sidecars. DINO weights, Python code and model YAML are
external resources, not episode arrays. A saved checkpoint contains the inference
model weights and preprocessing/normalization identity as before.

```bash
python tools/build_task_z.py --checkpoint runs/.../last.pt \
  --references data/zarr_decoupled_v4/orange_left --output task_z/sorting_fruit.pt \
  --embeddings-out task_z/reference_embeddings.pt
python tools/run_policy_ros.py --checkpoint runs/.../last.pt \
  --task-z task_z/sorting_fruit.pt --device cuda
```

References may be a supported manifest, a directory of Zarr stores, or one store.
Task Z and latent analysis use train episodes by default. Use `--subset validation`
for validation references or diagnostics. These commands pick up the shared cache
automatically and also accept `--feature-cache` for a custom cache location.
Only episodes explicitly labelled success=true contribute to the task vector.
The label is consumed as supplied, not independently certified by this tool.
All retained states along each source trajectory, including final next_obs and
unique shared endpoints, are encoded through the checkpoint's own visual encoder
and B. Missing/rejected raw frames cannot be reconstructed from Zarr. State means
are computed within source episodes (across retained segments), then averaged
across successful episodes and projected using model.project_z. Longer episodes
receive no additional weight. The saved vector records method, checkpoint SHA256,
latent dimension, reference episode IDs/paths and state counts. A bare tensor is
also accepted at runtime; metadata-bearing task files must match the checkpoint.
Task inference never alters random-z reward-free pretraining.

ROS topics/message types follow the existing scripts/run_sharpa_fb.py interface:
sensor_msgs/Image, sensor_msgs/JointState, and dynamic_biped BfmAction and
RobotHandPosition. Configure configs/runtime/isaac_ros2.yaml and source the ROS2
message packages. Normalized actor output is converted through ActionNormalizer
and the existing fill_messages adapter for physical controller publication.
The canonical joint order is PROPRIO_JOINTS; no privileged state enters the actor.
The task vector is loaded once and reused, with no per-frame resampling. Local
monotonic receive ages/skew include inference latency. Missing observations wait;
stale inputs or competing publishers stop publication. External gateway/teleop
publishers on the control topics must relinquish control. The simulator remains
external; live transport/control authority needs integration validation.

## Offline test evaluation

```bash
python tools/evaluate_from_zarr.py data/zarr_decoupled_v4/orange_left \
  --checkpoint runs/.../last.pt --task-z task_z/sorting_fruit.pt --device cuda:0 \
  --output runs/.../offline_test.json
```

Use `--split validation` to evaluate Validation explicitly. The default Test command
evaluates a fixed checkpoint and bound task Z on held-out observations and reports per-episode and aggregate normalized action MSE, MAE and group MAE against
the recorded actions. It verifies that the test IDs do not appear in checkpoint
training IDs or recorded task references. It reuses the shared cache and the
checkpoint's frozen normalization. The report measures action agreement on logged
observations. Isaac Sim and ROS rollouts use their existing commands.

## Experimental search and diagnostics

```bash
python tools/search_task_z.py --checkpoint runs/.../last.pt --count 32 --output candidates.pt
# External simulator runs each candidate ID and writes {"z-000000": score, ...}.
python tools/search_task_z.py --checkpoint runs/.../last.pt \
  --candidates candidates.pt --scores scores.json --output best_task_z.pt
python tools/visualize_latent_space.py --checkpoint runs/.../last.pt \
  --embeddings task_z/reference_embeddings.pt \
  --task-z task_z/sorting_fruit.pt best_task_z.pt --output diagnostics/latent
```

Search uses model.sample_z, not a new distribution. The Python rank_candidates
API accepts a rollout callback; the CLI accepts externally produced finite scores
for exactly the candidate IDs. Scores are ranked deterministically and the best
vector is saved as a runtime-compatible task file. This is the experimental
alternative; successful-reference inference is primary. No simulator is embedded.

PCA uses NumPy SVD and emits CSV coordinates/metadata and an SVG scatter plot with
source colors and metadata tooltips, without new dependencies. Inputs can combine
random training-distribution z, full B(s), episode means and task/search vectors.
Only known episode/success/source metadata are used. Optional --method umap needs
an existing umap-learn installation; PCA does not require it. Cached embeddings
are checkpoint-bound and avoid duplicate DINO passes during diagnostics.

## Persistent frozen DINO feature cache

Existing canonical Zarr needs no reconversion. RGB uint8 and its Blosc/Zstd
compression remain unchanged. To avoid DINO inference and RGB decompression in
training updates, build a disposable derived cache, then use it in a later process:

```bash
python tools/build_feature_cache.py /path/to/prepared --device cuda:0 --batch-size 32
python tools/train_from_zarr.py /path/to/prepared --device cuda:0
```

Use matching vision configuration for both commands. The builder covers the
entire dataset, including all subsets and outcomes. By default the cache lives
in `feature_cache/` beside the manifest, where training and offline tools find
it automatically. A custom builder `--output` can be reopened with
`--feature-cache` or the `feature_cache` training YAML key. The cache index lists
the content-addressed `episodes/<hash>/` entries. Readers resolve entries by
episode and encoder identity and reuse them across subsets and experiments.
Each entry contains `entry.json` and a memory-mapped `features.npy` of float32
`[unique endpoints, cameras, backbone feature dimension]` (normally 384).
Only frozen CLS features are cached; projections, proprio encoding and fusion
remain trainable. Extraction calls the same encoder/preprocessor as online use.
Adjacent `next_obs`/`obs` share an endpoint only inside a fully validated segment.

Identity includes compressed RGB content through the existing dataset fingerprint,
source episode identity, camera order, observation profile, resolved backbone
configuration/revision/weight hash, image size, preprocessing, implementation and
library versions, float32 dtype and matmul precision settings. Changing these
requires rebuilding; incompatible or damaged caches fail closed. Batching and
trainable projection/fusion sizes do not invalidate frozen features. Small
float32 rounding differences across execution batch sizes/devices are possible;
no mixed-precision storage or training is introduced.

Rerun the builder after adding episodes: unchanged episode entries are validated
and reused; the dataset index is published only after all entries finish. Failed
builds never publish a partial index. Keep canonical input stores static while
building/training. Use a separate output for a different encoder identity.
Local backbone identifiers include their configured path; moving model assets or
changing the vision implementation can conservatively require a rebuild.
Delete a corrupt cache directory and rebuild it; it contains no canonical data.

Cached startup still hashes compressed RGB bytes to detect stale data, but does
not decompress pixels. The model loads its frozen backbone once to verify weight
identity and preserve existing self-contained checkpoints/runtime inference;
training updates and checkpoint reference embeddings use cached features without
DINO forwards. Thus backbone parameter memory remains allocated. When no shared or explicit
cache exists, training uses the existing online RGB path. CPU validation can use `--device cpu --batch-size 1` for the builder.
