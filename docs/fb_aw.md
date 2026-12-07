# Offline FB with advantage weighting

The FB-AW presets use one Forward Network and share the prepared Zarr dataset,
observation encoder, action representation, and frozen DINOv2 feature cache.
The random baseline uses the tuned WIS settings. The future-state and episode
presets use IWIS.

## Training and analysis

From the repository root, give the trainer a prepared dataset directory or its
manifest. It discovers the shared feature cache beside the dataset by default.
Use `--feature-cache /path/to/cache` to select its existing alternate location.

```bash
python tools/train_from_zarr.py "$DATASET" \
  --config configs/fb/fb_aw_random_offline.yaml --validation-interval 10000
python tools/train_from_zarr.py "$DATASET" \
  --config configs/fb/fb_aw_future_state_offline.yaml --validation-interval 10000
python tools/train_from_zarr.py "$DATASET" \
  --config configs/fb/fb_aw_episode_offline.yaml --validation-interval 10000
```

The launcher assigns a fresh run directory to each invocation. Use the generated
run path for analysis or resume. `best` is selected by the existing validation
action MSE. For a run without validation, select `last` explicitly.

```bash
python tools/analyze_experiment.py --run-dir "$RUN" --checkpoint best --device cuda:0
python tools/train_from_zarr.py "$DATASET" --resume "$RUN/last.pt" --steps 310000
```

Episode sampling uses the existing successful-Train episode cache and requires
the shared visual feature cache. Future-state sampling uses each replay row's
own retained trajectory segment. Random latents are sampled independently
of the recorded action and trajectory. The demonstration-conditioned modes
associate the latent with states from a demonstration. In each case the same
latent conditions the FB and actor updates, and its assignment by itself offers
no guarantee that the recorded action has high advantage.

## Global-aligned latent sampling

The global-mixed preset keeps the specified 150,000-step E08 schedule and WIS
settings. It conditions 25% of the batch on the current cached Global Task Z
and the remaining 75% on the existing spherical random latents.

```yaml
train:
  latent_sampling:
    mode: global_mixed
    global_fraction: 0.25
    global_refresh_interval: 1000
```

The sampler draws a full batch of random latents through `model.sample_z()`
and replaces exactly `floor(batch_size * global_fraction + 0.5)` rows. Ties
round up. At batch size 128 and fraction 0.25 this assigns 32 global and 96
random latents. A reproducible stream separate from replay sampling chooses
the rows uniformly without replacement. All rows are eligible regardless of
their episode outcome. The same detached batch conditions the FB update and
the actor update. The fraction accepts values from 0 to 1 inclusive and the
refresh interval must be a positive integer.

The training cache uses only Train episodes explicitly labeled
`success: true`. It runs the current online Backward Network on retained
endpoints, including each retained final observation, in bounded batches.
Visual training uses the dataset's shared frozen DINOv2 feature cache.
If \(E_i\) is the set of retained endpoints in successful episode \(i\), the
sampler computes
\(b_i = |E_i|^{-1} \sum_{s \in E_i} B(s)\), then
\(z_{\mathrm{global}}=\operatorname{proj}(\operatorname{mean}_i b_i)\).
Each episode contributes one unprojected mean, independent of its duration.
The final projection gives the existing radius \(\sqrt{d_z}\). A missing or
unusable successful reference set raises an error.

The cache is initialized after normalization and before the first update.
After each configured number of completed steps, the next update refreshes it.
Refreshes preserve training modes and RNG state. Checkpoints save the sampler
configuration, cached direction, successful reference IDs, refresh step and
duration, cosine drift, and assignment RNG state. Resume restores these values
and refreshes once when the first resumed update is due. Older checkpoints
retain their original sampling modes.

Validation recomputes Global Task Z from successful Train episodes using the
current model. The deterministic action metrics and best-checkpoint criterion
use the same definitions as the baseline. FB diagnostics use an independently
seeded mixture around this freshly computed direction without changing the
training cache. FB diagnostics under different latent distributions estimate
different conditioned objectives. Compare their values within a fixed latent
distribution.
Post-training Task Z construction still uses the selected checkpoint and
the existing analysis commands.

At the normal training log steps, `latent/global_fraction` reports the observed
share of assigned rows. `latent/global_cache_refresh_step` reports the completed
step at which the cached direction was computed. The corresponding
`latent/global_cache_refresh_time` is elapsed wall time in seconds.
`latent/global_cache_drift` reports one minus cosine similarity to the previous
cache and appears after the second refresh. The existing diversity metrics
describe the whole batch. Repeating Global Z can lower variance and effective
rank and increase mean pairwise cosine even when the learned representation
remains diverse.

```bash
python tools/train_from_zarr.py "$DATASET" \
  --config configs/fb/fb_aw_global_mixed_offline.yaml \
  --feature-cache "$DATASET/feature_cache" \
  --device cuda:0 \
  --steps 150000 \
  --batch-size 128 \
  --validation-interval 5000
```

The 75/25 ratio and 1,000-step refresh interval are experimental.
A refresh adds an encoder and Backward Network pass over the successful
Train references. The mixture's effect on policy performance remains to
be measured.

## Forward-Backward representation

The model exposes Forward tensors as `[num_forward_networks, batch, latent_dim]`.
For each head, the online successor score is
\(M_{ij}=F(s_i,a_i,z_i)^\top B(s'_j)\). Its residual subtracts the discounted
target score. The diagonal uses the row's immediate successor and the
off-diagonal columns come from independent replay draws.

For a single head, the target score before duration discount and terminal
masking is \(\bar F(s'_i,a'_i,z_i)^\top\bar B(s'_j)\). With two heads, target
scores use the existing mean minus `fb_pessimism` times the absolute head
disagreement. Nonzero pessimism requires two heads.

The TD objective takes half the mean squared off-diagonal residual and
subtracts the mean diagonal residual for **each** head. The twin version sums
those contributions and applies Backward orthogonality once, just as in the
original trainer. Identical twin residuals therefore contribute twice the
single-head TD loss at the same orthogonality coefficient. Compare absolute FB
loss values and relative regularization strengths with this scaling in mind.
There is one frozen target per Forward head, and the target Backward Network
and target observation fusion continue to use the existing EMA updates.

For actor values, \(Q_z(s,a)=F(s,a,z)^\top z\) for one head. The two-head path
takes the minimum of the two head values. Computing the minimum directly
avoids cancellation in the previous equivalent mean-minus-disagreement form.

## Censored Gaussian policy and advantage weighting

The actor's existing MLP produces the location \(\mu=\tanh(f(s,z))\).
Deterministic inference returns this location. The stochastic policy draws a
fixed-scale Gaussian centered at \(\mu\), then clamps the action to \([-1,1]\).
The location is the deterministic control output. The expectation after
clamping can differ from it.

Recorded interior actions use the Gaussian density. Each exact lower endpoint
uses \(\log\Phi((-1-\mu)/\sigma)\), and each upper endpoint uses
\(\log\Phi((\mu-1)/\sigma)\). These are tail masses. The implementation evaluates
the tail log-CDF with a scaled complementary error function and sums over
action coordinates. Replay overshoots within the existing normalized-action
tolerance \(10^{-5}\) are snapped to the endpoint. An interior value next to
an endpoint remains a density event. Larger overshoots and nonfinite actions
raise an error. The same censored policy draws the bootstrap and advantage
samples. The configured scale must keep rail likelihood gradients representable
in the FP32 actor. Legacy sampling retains its previous clipped-noise behavior.

In the shared-fusion baseline, the actor sees the refreshed observation embedding after the FB update. The
trainer evaluates \(Q_\text{demo}\) at the recorded action and estimates
\(V_\pi\) by averaging Q over `policy_samples` independent stochastic actions
per row. The advantage is \(A_i=Q_\text{demo,i}-V_{\pi,i}\).

The two weighting rules follow the specified equations. [Section 3.2, equations 8 and 9](https://arxiv.org/html/2412.04368#S3.SS2)

- WIS uses \(u_i=A_i/T\) and \(w=\operatorname{softmax}(u)\).
- IWIS uses \(\log v_i=u_i-\operatorname{logsumexp}_{j\ne i}(u_j)\), then
  normalizes with \(w'=\operatorname{softmax}(\log v)\). The implementation
  computes leave-one-out log-sums by prefix and suffix scans.

Both require at least two replay rows. Equal advantages produce uniform
weights. Optional normalization applies a batch mean and population standard
deviation with epsilon \(10^{-8}\) before temperature scaling. It is disabled by
default because it changes weighting relative to the unnormalized rule.

The actor minimizes the negative weighted sum of recorded-action log
likelihoods. Advantages, policy samples used for estimation, Forward scores and
weights are detached. With shared fusion, these gradients reach only the actor MLP.
With separate fusion, they also train the dedicated Actor fusion encoder.
The FB observation fusion remains trainable through the FB loss. Vanilla FB instead
optimizes the sampled action's negative Q and uses its original actor optimizer
path. The order remains FB update, actor update, then target update.

## Settings and ablations

```yaml
model:
  num_forward_networks: 1
  policy_distribution: censored_gaussian
  actor_std: 0.2
train:
  actor_objective: advantage_weighted
  fb_pessimism: 0.0
  advantage_weighting:
    temperature: 1.0
    policy_samples: 8
    weighting: iwis
    normalize_advantage: false
  latent_sampling:
    mode: random
    episode_refresh_interval: 1000
```

These are initial experimental settings. To isolate the weighting objective,
compare `actor_objective: fb` and `advantage_weighted` with the same number of
heads and censored policy. To isolate the effect of the ensemble, change only
`num_forward_networks` to 2. For a legacy Vanilla FB comparison, use
`policy_distribution: legacy` with `actor_objective: fb`. For WIS versus IWIS,
change only `weighting`. Keep the seed and dataset splits fixed and account
for the TD scaling when interpreting single- and twin-head results.

Checkpoints store the resolved model and training settings, target and optimizer
state, and existing RNG and latent sampler state. Older checkpoints default to
two heads, the legacy policy, and the Vanilla FB actor objective. Start a new run
to change a head count, policy distribution, actor objective, or AW settings.
Task Z files remain bound to the exact checkpoint used to generate them, and
runtime inference remains deterministic for both policy types.

## Metrics and experimental scope

TensorBoard and JSONL record these statistics in the `aw/` group.

- `q_demo_mean`, `q_policy_mean`, `advantage_mean`, `advantage_std`,
  `advantage_min`, `advantage_max`, and `advantage_positive_fraction` summarize
  the raw advantage estimate.
- `weight_min`, `weight_max`, `weight_entropy`, `effective_sample_size`, and
  `effective_sample_fraction` describe the weighting distribution.
  ESS is \(1/\sum_i w_i^2\), and its fraction divides by the batch size.
- `log_prob_mean`, `actor_loss`, and `action_mse` summarize likelihood,
  the weighted loss, and the deterministic location's agreement with recorded
  normalized actions. The common actor sample statistics summarize the policy
  samples used for advantage estimation in AW.

Legacy actor loss is a negative Q statistic. AW actor loss is a weighted
negative log likelihood. Their magnitudes are on different scales. The
validation MAE, MSE and group errors retain their existing definitions and the
MSE remains the best-checkpoint criterion.

This adaptation isolates offline advantage weighting in the repository's
existing FB implementation. It uses the existing backward representation and
actor MLP, a configurable one- or two-head Forward Q estimate, a censored
fixed-scale policy and a finite-sample policy-value estimate. The paper's
autoregressive representation machinery and other auxiliary mechanisms are
outside this experiment. Data preparation, the feature cache format, and
deterministic deployment use the existing interfaces.

## Independent Actor fusion and hybrid weighting

The shared visual baseline learns its camera projections, proprioception projection
and fusion MLP through the FB loss. The Actor sees the updated embedding after
the FB step, but its loss has no gradient into that embedding. The baseline also
uses AW from the first update. Q and advantage accuracy early in training, and
the effects on task success, are empirical questions.

For an independent policy representation, set `model.separate_actor_fusion: true`.
The Actor gets a trainable copy of the *entire* fusion module, initialized with
the same weights as FB fusion. Inputs are the same normalized proprioception and
frozen per-camera features. Both modules reuse each observation's features from
the backbone or its existing cache. There is one backbone. The FB optimizer owns
Forward, Backward and FB fusion. The Actor optimizer owns the policy head and,
when enabled, Actor fusion. Gradient clipping covers each optimizer's parameters.

FB predictions and backward embeddings use online FB fusion. For the bootstrap,
the current Actor draws the next action using its online policy representation
under stop-gradient. Target Forward and Backward receive the EMA **FB** embedding.
After the FB update, both demonstration Q and sampled policy Q use the updated
online FB state. The policy samples and recorded-action likelihood use the Actor
state with the same Z. The Actor has no target network. Task Z construction uses
the online Backward map. Offline evaluation, action comparisons and both ROS
execution modes use the policy representation.

### Weights and schedule

Both supported AW rules (WIS and IWIS) already sum to one across the sampled
batch. For N retained transitions the final weights are
`(1 - alpha) / N + alpha * w_AW`. The loss is the negative **sum** of final
weights times joint censored-policy log likelihood. The replay contract supplies
a complete action for every row and rejects invalid actions. There is no
additional mask or outcome filter in this loss.

```yaml
model:
  separate_actor_fusion: true
train:
  actor_objective: advantage_weighted
  advantage_weighting:
    mixture_alpha: 0.3
    warmup_steps: 10000
    transition_steps: 20000
    diagnose_uniform_weights: false
```

These keys can be added to the visual AW preset. `mixture_alpha` defaults to
1 and both durations default to zero. For one-based update number
`t = completed_steps + 1`, the first W updates use zero. The next T updates
use `mixture_alpha * (t - W) / T`. Subsequent updates use the target alpha.
With T=0 the switch is immediate after W. W=0 starts the transition on the
first update. FB and Actor optimize throughout. Checkpoints restore the
absolute step, both optimizers, target networks and latent sampling state.

Alpha 1 uses the original normalized weights directly. Alpha 0 trains the
same Z-conditioned Actor with mean negative demonstration log likelihood and
skips Monte Carlo policy sampling and Q scoring for the Actor objective.
Intermediate values keep a uniform floor under each row's contribution. The
validation MSE checkpoint-selection rule continues to use the successful-Train
Global Task Z. Existing visual checkpoints with missing fields load as shared
fusion with full AW for AW models. Resume requires the saved architecture and
training settings. Changing the experiment requires a fresh run.

### Launch the controlled comparisons

From the repository root, set `DATASET` to the prepared dataset. The following
Bash commands each launch an independent run. The base preset supplies its
300,000-step budget, seed, one Forward Network, WIS settings and random Z.
The common validation interval gives each run the same selection protocol.

```bash
run_fb() {
  python tools/train_from_zarr.py "$DATASET" --config configs/fb/fb_aw_random_offline.yaml \
    --feature-cache "$DATASET/feature_cache" --validation-interval 5000 "$@"
}

run_fb                                                        # Baseline
run_fb --mixture-alpha 0                                      # A
run_fb --separate-actor-fusion                                # B
run_fb --separate-actor-fusion --mixture-alpha 0              # C
run_fb --separate-actor-fusion --mixture-alpha 0.3            # D
run_fb --separate-actor-fusion --mixture-alpha 0.3 \
  --aw-warmup-steps 10000 --aw-transition-steps 20000         # E
```

The first four runs cross fusion ownership and weighting. D isolates partial
weighting and E adds its schedule. The 0.3 target and stage lengths are
experimental. Using the same seed preserves distributions across treatments.
Skipping AW policy samples at zero alpha changes subsequent Torch RNG draws.

All four existing latent modes remain selectable. Random Z is independent of
the recorded action. Uniform imitation with random Z can reward a policy for
ignoring Z. In `global_mixed`, the shared task direction is assigned to random
rows, so it provides no row-specific demonstration target either. For a matched,
demonstration-conditioned comparison, append `--latent-mode future_state` to
**every** run. It conditions each row on a subsequent state from its own segment.
`--latent-mode episode` uses each successful episode's direction for its rows.
Unsuccessful episodes receive a sampled successful-Train direction under the
existing sampler. None of the weighting flags changes these assignments.

### Diagnostics

The training JSONL and TensorBoard records include the following measurements
at logging steps. Validation reports FB and likelihood diagnostics on its
seeded diagnostic batch with the just-completed update's alpha. Its rollout-free
action MAE/MSE still cover the validation subset.

- `fb/forward_gradient_norm`, `fb/backward_gradient_norm`,
  `fb/fusion_gradient_norm`, `actor/head_gradient_norm` and
  `actor/fusion_gradient_norm` are pre-clipping L2 norms. Fusion-specific
  values are present for modules owned by that optimizer. `fb/clip_frequency`
  and `actor/clip_frequency` are cumulative fractions of updates whose total
  norm exceeded the enabled clip bound. Older checkpoints start this count on
  resume because they have no clipping history.
- `fb/prediction_rms`, `fb/td_target_rms` and `fb/td_residual_rms` summarize
  the successor-measure matrices over all rows, columns and online heads.
  `fb/relative_td_residual` divides residual RMS by target RMS floored at 1e-8.
- `aw/uniform_loss`, `aw/original_loss`, `aw/actor_loss` and
  `aw/mixture_alpha` distinguish the two likelihood reductions and their blend.
  The existing weight statistics describe original AW. The `aw/final_` prefix
  gives min, max, entropy, ESS and ESS fraction for the final distribution.
  At zero alpha, unavailable Monte Carlo quantities and original AW metrics are
  omitted. Set `diagnose_uniform_weights: true` to measure these on logging and
  validation batches with isolated random draws.
- `backward/moment_eigen_min`, `backward/moment_eigen_mean` and
  `backward/moment_eigen_max` use the uncentered batch second moment
  `B.T @ B / N`. Effective rank is the exponential entropy of its normalized
  eigenvalues (zero for zero mass). `backward/moment_identity_rms` measures
  elementwise RMS distance to identity. These are finite-batch estimates.
- `validation/actor/z_action_rms` compares deterministic normalized actions on
  identical validation observations under Global Z and the usable successful
  Train episode Z farthest from it by cosine. The validation record identifies
  the episode and pair cosine. A single usable episode or indistinguishable
  directions leave the metric undefined and omitted. Z sensitivity alone does
  not establish task success or zero-shot generalization.
