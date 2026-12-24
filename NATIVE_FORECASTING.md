# Native forecasting path

This opt-in path uses the masked Transformer with native recording times. The
legacy pipeline entry point and existing cached experiments remain separate.
Use Python 3.10+ and install the project's dependencies, including pandas 2,
openpyxl and xlrd. Run from the project root. Keep source data, manifests
containing participant identities and model outputs outside the checkout.

## CPU checks

```sh
export CUDA_VISIBLE_DEVICES=""
python -m unittest discover -s tests
python -m pipeline.native_data "$DATA_ROOT" --stride 12
```

The second command reads raw development recordings and prints aggregate
eligibility, conflicts, a split digest and observation counts. It never starts
training. Stride 12 samples every twelfth eligible origin within each visit
for inspection. Use stride 1 for full enumeration. The digest covers source
roles and development time bounds. It is not a file-content checksum.

## Data contract

* Inventory uses full namespaced participant and recording keys. The three
  small cohorts remain outside development. Preserve supplied source periods
  and T1DEXI directories. Reproduce the other outer loader splits, including
  numeric ID order for Colas and Weinstock. Validation uses a seeded sample of
  roughly 10% of development people per participant-disjoint cohort. In Ohio
  and Tidepool use the last 10% of elapsed training time, at least ten days,
  and build windows independently. No train context crosses the boundary.
* The origin must be measured. Require 24 five-minute or eight 15-minute
  observations in the most recent two hours. Older gaps remain missing.
  Both history and target slots use the nearest measured reading within
  ±120 seconds, including the endpoints. The origin itself stays exact.
  A missing target excludes only that slot. No labels are interpolated.
  Offsets are signed seconds from the nominal target. Equal distances
  favor the earlier reading. To replay a prior configuration, restore its
  saved settings, including any explicit 150-second target tolerance.
  At that boundary a shared reading goes to the primary horizon first.
* Native recordings are assumed available at their timestamp unless the
  source specifies a delay. For 15-minute sensors interpolate only inside a
  regular interval with both endpoints visible. Hide readings first. Sum
  available reported events in right-closed five-minute bins. Never infer
  continuous event coverage from CGM. A gap flag can explicitly disconnect
  an event run. Raw event silence is missing at input.
* Fit one pooled StandardScaler per signal on positive training observations.
  Never use validation or test to learn a clinical vocabulary. Model inputs
  reserve -9 for missing and -6 for masking. A standardized observation
  colliding with either sentinel raises an error. Inside partial patches the
  existing encoder substitutes zero for missing scaled entries.
* Default history is 2,280 slots in 24-slot patches. Settings.seed controls
  participant allocation and masks. Plan.seed controls initialization and
  batch order. Each arm must use the same seeds, window pool and budget.

## Uniform training windows

Use stride 1 for training and evaluation. The stride option in the source
preflight is for inspection only. Shuffle all eligible training origins in
one pool. Each window occurs once per pass, with no participant or cohort
weights. Continue from the previous position after validation and reshuffle
only when the pool is exhausted. Masks depend on the window index and pool
pass, so repeated visits get a fresh draw even within one equivalent epoch.

An equivalent epoch is a validation interval. The default 83,129 batches at
a batch size of 32 give 2,660,128 training draws. Use an explicit
small batches_per_epoch for synthetic checks. Validation covers every
eligible validation origin without random masking. Plan.epochs sets the
schedule horizon in equivalent epochs. Reducing it compresses the schedule.
Keep epochs=100 and lr_interval=2500 for both arms. Each cycle has 665
schedule intervals including 99 warm-up intervals. For the first paired
comparison pass until_update=plan.cycle_updates to fit. This pauses each
arm at 1,662,500 updates, 80 before equivalent epoch 20. Score every
equivalent epoch and at exact cycle ends, just once if they coincide.
Shorter job segments do not introduce extra validation opportunities.

Save any strict improvement in validation score. At the first complete
cycle set the reference to its best score. In subsequent cycles require
a reduction of at least min_delta (default 0.05 mg/dL) relative to that
reference to reset patience and update the reference. This is a compute
threshold only. Stop after patience consecutive stale cycles (default 1,
None disables early stopping), earliest at the end of cycle two. The
absolute ceiling is five complete cycles, 8,312,500 updates in this plan.

Use separate private directories for the arms. latest.pt stores model,
optimizer, scheduler, CPU random states, absolute sampling cursor, validation
history, stopping state and best snapshot. Saves use atomic file replacement
at validation, at the requested limit and every checkpoint_every updates
(default 25,000). Throughput includes any validation in the interval and
excludes checkpoint writes. Peak RSS measures the Linux process in MiB.
Resume from latest.pt with resume=True and a larger absolute until_update,
using the same plan, commit, environment and ordered development inputs.
Steps after the last completed save may need replay after interruption.
Use a clean pinned checkout. The commit check cannot detect uncommitted
edits. These replay checks cover the single-process CPU path only.

## API

```python
from pipeline.native_data import prepare, datasets, DEVELOPMENT
from data.windows import Settings, Windows
from trainers.native import Plan, fit, evaluate, restore
from trainers.native_linear import Linear

blocks, digest = prepare(root, Settings())
data = datasets(blocks)
train, validation = data["train"], data["validation"]
```

To fit explicitly, supply a Plan with epochs, batch_size, learning_rate,
token_size (multiple of 8), encoder_layers, weight_decay and patience. Pass
a **new directory** per arm for the initial call. The function returns the best
restored model (None before the first score) and validation history. It writes best.pt with the plan, window
settings, scaler and clinical support, split digest, Git version, epoch,
aggregate metrics and state dict. It is an inference checkpoint.

```python
model, history = fit(train, validation, plan, directory,
                     digest=digest, expected=DEVELOPMENT, until_update=plan.cycle_updates)
no_events = Windows(validation.series, train.stats, withhold=("bolus", "carbInput"))
report = evaluate(model, no_events, plan.batch_size, expected=DEVELOPMENT)
linear = Linear(train)
linear_report = linear.evaluate(validation)
```

The native plan adds learned per-channel offsets to distinguish simultaneous
masked tokens at the same temporal position. Set channel_tokens=False for
the original positional scheme. include_metadata=False uses five constant
tokens. The native model returns reconstruction, point forecasts, high alarm
logits and low alarm logits. Sum the reconstruction, forecast MSE and two
soft alarm BCE terms with unit coefficients. Gaussian glucose mean and variance
heads are absent. The Gaussian kernel below only concerns event timing.
Legacy configurations keep six outputs. For older checkpoints with Gaussian
heads, use the exact training version that wrote them. Removing the two layers
changes random initialization order, so compare matched shared tensors
explicitly when testing equivalence.

The sustained alarm branch requires three adjacent five-minute
observations. On sparse 15-minute labels only the measured fraction contributes.
Alarm BCE is a training diagnostic and does not select checkpoints.

Full reconstruction uses pointwise measured glucose and local masked event
residuals. The Gaussian defaults to radius 6 and sigma 2 in five-minute slots.
Normalize by kernel energy, merge overlapping neighborhoods and isolate
contiguous runs. Use mode="cgm" to drop only event numerators or mode="none"
to disable reconstruction. All three use identical multimodal inputs.

Only validation RMSE in mg/dL selects the checkpoint. Pool visits, average
participant RMSEs equally by cohort, average cohorts equally, then average
30, 60 and 120 minutes. Missing person-horizons drop out of that horizon
and counts are reported. Missing cohorts or entire horizons fail. A tie keeps
the earlier checkpoint. MAE and alarm BCE are diagnostic.

Linear uses 24 unmasked CGM slots and one regression per output slot, using
available measured targets. Missing left-edge lags use the training mean and
are counted. Slots without any training outcomes remain undefined. Score
the same three horizons. Only global and persistence forecasts apply to the
three held-out cohorts.

Linear and LSTM take the last 24 and 72 processed slots respectively. With
15-minute data, the first two slots of each slice can interpolate from the
preceding measured endpoint at the nominal two- or six-hour boundary.
The native `context_1d` control keeps the full model's origins, training
scaler, mask draws and patch positions. It retains the final 288 five-minute
slots through the origin and removes interpolations using earlier glucose.
The full model continues to use the original recording start and history.

Within the retained day, patches before the first aligned CGM measurement
or visible event are missing. Sensor availability is treated as known even
when training hides a glucose value. A hidden event cannot start a patch.
From the first active patch onward, all sampled channel masks are preserved.
Reconstruction support starts at the first retained pre-mask measurement
or available event, subject to the existing channel gaps. An early hidden
event can therefore still supervise a missing-token query. This control
limits historical inputs while retaining the same clinical metadata.

For a separate frozen evaluation, call prepare with the same settings and
evaluation=True. Check the returned digest against the checkpoint. Pass its
stats to datasets(blocks, frozen=checkpoint["stats"]) and call restore with
the resulting test or holdout dataset and current digest. This path checks
temporal overlap and never refits preprocessing. Load only trusted checkpoints
with torch.load(path, map_location="cpu", weights_only=True).

## Supplementary recorded-event control

Compare `none-off-s42` with `none-off-s42-no_recorded_events` using
`--mode none --alarms off --seed 42 --ablation no_recorded_events`
for the latter arm. Both optimize forecast error only. Both retain the
native architecture, clinical metadata, channel identities, initialization,
draw schedule, training scaler, origins and budget. The canonical input
digest continues to include the original event records.

At training and inference the control removes all recorded bolus and
carbohydrate values. During training it preserves the independent random
mask tokens on all three channels, including on absent event channels
and during event outages. These tokens come from the original patch
draw, independent of event presence. Augmented rows carry a count of
whole patches preceding CGM start. Only this control uses that count,
setting all channels in those patches to missing so earlier events
cannot change padding. The first partially occupied patch, jitter-aligned
readings and subsequent gaps retain their original draws. The resulting
model input matches ordinary forecast-only training on the same records
with the event streams deleted. At inference both event inputs are
entirely missing because there is no random masking.

This comparison measures the contribution of recorded event histories
given CGM and metadata. It does not remove treatment information from
metadata or test the effect of withholding events only at inference.

## Matched model launch settings

Use an explicit expected window count with `matched_pilot.py` via
`--expected-sample-size`. Compute it during preflight as the sum over
validation recordings of `min(16, len(series.origins))` and retain it with
the fixed pack and input digests. The positional arguments to
`matched-pilot.sbatch` are the Python executable, packed input path, split
digest, input digest, expected sample size and optional architecture
(`matched` or `lstm`). Only the timing sample uses the per-visit limit.

For a local LSTM pilot or training run outside Slurm, set
`BG_LOCAL_LSTM_GPU` to the exact approved device name and pass
`--architecture lstm --local-lstm`. Exactly one CUDA device must be
visible. The scheduled comparator path requires a positive numeric
`SLURM_JOB_ID` and one H100. Pass each option only once.

Launch from the trusted `source/` directory with `python -B -m matched_pilot`
or `python -B -m train_matched`. Both check all source files against the
package's `SHA256SUMS` and verify the input against `INPUT_SHA256`. Keep
the source tree free of symlinks and unlisted files, including cached
bytecode.

## Technical timing

The single-device training API defaults to CPU. Pass device="cuda:0" only
within an approved allocation with one visible GPU. This path keeps the
Slurm visibility mask and saves the CUDA RNG alongside CPU state. Use the
same device type, software and settings for continuation. The historical
replay tests cover CPU only. A short diagnostic on one GPU cannot establish
reproducibility across architectures, environments or longer runs.

The synthetic entry point trainers.native_pilot creates artificial time
series without opening any participant files. It tests the matched full
and CGM-only objectives separately at batch size 32 in FP32. Each arm
uses 50 warm-up updates and 50 timed updates, evaluates 512 generated
windows, then checks one resumed step against a fresh 101-step reference.
The warm-up here is for timing. All 101 steps precede the first scheduled
learning rate increase. Pilot models live in temporary storage only.
Record synchronized block times, host batch-fetch times, component values
on the final batch of each block, first checkpoint write, GPU peaks and
replay error. Loader time may overlap GPU work. Validation is timed
separately. Do not infer forecast performance from these results.

For a separately approved development pilot, use the local-only
trainers.development_timing.development_timing function on the paired
datasets from prepare(..., evaluation=False) and datasets(blocks), a
verified split digest and a new private temporary directory. Both arms use
the full eligible training pool, 100 warm-up and 100 timed batches each,
and up to 16 randomly sampled origins per eligible validation visit with
fixed seed 42. Test and holdout partitions are prohibited. This subset is
for cost estimation only. Time full dataset preparation separately. Check
that preprocessing, data storage, memory, quotas, software and a hard
wall limit have been approved before invocation. No development pilot
is part of the synthetic job.

### Development timing entry point

The separate local CLI is available through `python -m trainers.stage_c --help`.
Supply absolute source and fresh private output paths and a preverified split
digest. Repeating the source root acknowledges prior authorization for all
files opened during preparation. Shared tables can contain test rows and
inventory can include held-out metadata, even though only the training and
validation partitions supply windows. Never run on a source root whose
permissions exclude those reads. Restrict the wall time in the scheduler,
and keep temporary checkpoints on private job-local storage. Forced
termination may bypass Python cleanup. Preserve only verified aggregate
timing.json output. Process RSS is cumulative across arms in one process.
