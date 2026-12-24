"""Opt-in single-device trainer. No legacy cache, implicit launch or test selection."""
from contextlib import nullcontext
from copy import copy, deepcopy
from hashlib import sha256
import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from architectures.iTransformerMasked import Model, PeriodicityReshape
from architectures.matched_itransformer import MatchedITransformer
from architectures.native_lstm import NativeLSTM
from trainers.lr_schedule import CosineAnnealingWarmupRestarts
from trainers.native_run import (Selection, atomic_save, input_digest, peak_rss_mib,
                                random_state, restore_random)
from trainers.native_metrics import Metrics, alarm_losses
from data.partitions import HOLDOUT, TEMPORAL
from data.windows import UniformWindowSampler
from trainers.reconstruction import reconstruction_loss


_ZERO_PARAMETERS = {"no_missing_token": "missing_token",
                    "no_channel_embedding": "encoder_model.channel_tokens"}
_ABLATIONS = {"none", "no_diagnosis_treatment", "no_metadata", "context_1d",
              "no_recorded_events", *_ZERO_PARAMETERS}


@dataclass(frozen=True)
class Plan:
    epochs: int
    batch_size: int
    learning_rate: float
    token_size: int
    encoder_layers: int
    weight_decay: float
    patience: int | None = 1  # Complete cycles without meaningful progress
    mode: str = "full"
    radius: int = 6
    sigma: float = 2.
    lr_interval: int = 2500
    include_metadata: bool = True
    channel_tokens: bool = True
    seed: int = 42
    batches_per_epoch: int = 83_129
    min_delta: float = .05
    architecture: str = "native"
    optimize_alarms: bool = True  # Applies only to native models.
    ablation: str = "none"

    @property
    def objective(self):
        if self.architecture != "native":
            return "point-only-v1"
        return ("point-reconstruction-alarms-v1" if self.optimize_alarms
                else "point-reconstruction-no-alarms-v1")

    @property
    def schedule_intervals(self):
        return self.epochs * self.batches_per_epoch // self.lr_interval

    @property
    def cycle_updates(self):
        return max(2, self.schedule_intervals // 5) * self.lr_interval

    @property
    def warmup_intervals(self):
        return int(.03 * self.schedule_intervals)

    @property
    def max_updates(self):
        return min(self.epochs * self.batches_per_epoch, 5 * self.cycle_updates)

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.epochs, self.batch_size, self.lr_interval)):
            raise ValueError("Expected positive integer schedule and batch sizes")
        if self.patience is not None and (type(self.patience) is not int or self.patience < 1):
            raise ValueError("Patience must be a positive number of cycles or None")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("Expected a finite nonnegative stopping threshold")
        if type(self.batches_per_epoch) is not int or self.batches_per_epoch <= 0:
            raise ValueError("Expected a positive integer number of batches per epoch")
        if min(self.epochs, self.batch_size, self.learning_rate, self.token_size, self.encoder_layers,
               self.lr_interval, self.sigma) <= 0 or self.token_size % 8:
            raise ValueError("Invalid plan or attention head width")
        if type(self.optimize_alarms) is not bool:
            raise ValueError("optimize_alarms must be boolean")
        if self.architecture not in {"native", "matched", "lstm", "timexer"}:
            raise ValueError("Unknown architecture")
        if self.ablation not in _ABLATIONS:
            raise ValueError("Unknown native ablation")
        if self.ablation != "none" and (self.architecture != "native" or
                                        not self.include_metadata or not self.channel_tokens):
            raise ValueError("Controlled ablations require the full native architecture")
        if self.ablation == "no_recorded_events" and (
                self.mode != "none" or self.optimize_alarms or type(self.seed) is not int
                or self.seed != 42 or self.include_metadata is not True or self.channel_tokens is not True):
            raise ValueError("Recorded-event control requires native forecast only, seed 42")
        if self.architecture == "timexer" and (
                self.mode != "none" or self.optimize_alarms or self.include_metadata is not True
                or self.channel_tokens is not True):
            raise ValueError("TimeXer requires forecast only, metadata and channel tokens")
        if self.architecture == "matched" and (
                self.mode != "none" or not self.include_metadata or not self.channel_tokens):
            raise ValueError("Matched iTransformer requires mode=none, metadata and channel tokens")
        if self.architecture == "lstm" and (
                self.mode != "none" or self.include_metadata or self.channel_tokens or self.batch_size < 2):
            raise ValueError("LSTM requires forecast only, no metadata/channel tokens and batch size >= 2")
        if self.mode not in {"full", "cgm", "none"} or self.radius < 0:
            raise ValueError("Unknown reconstruction mode or invalid radius")


def checkpoint_plan(fields):
    """Normalize only the fields absent from historical native runs."""
    fields = dict(fields)
    fields.setdefault("architecture", "native")
    fields.setdefault("optimize_alarms", True)
    fields.setdefault("ablation", "none")
    if type(fields["optimize_alarms"]) is not bool:
        raise ValueError("Invalid checkpoint alarm setting")
    return fields


def timexer_plan(base):
    """Keep the shared native draw, mask and validation schedules."""
    return replace(base, architecture="timexer", mode="none", optimize_alarms=False)


def lstm_plan(base):
    """Keep the shared draw and validation schedule, with historical Adam settings."""
    return replace(base, architecture="lstm", mode="none", include_metadata=False,
                   channel_tokens=False, learning_rate=.001, weight_decay=0.)


def lstm_windows(data):
    """Unmasked Windows view. Share arrays, training statistics and sampler order."""
    view = copy(data)
    view.cfg = replace(data.cfg, mask_probability=0.)
    view.series = [copy(s) for s in data.series]
    for series in view.series:
        series.cfg = view.cfg
    return view


def _check_lstm_windows(data):
    if data.cfg.steps < 72 or data.cfg.mask_probability != 0 or any(
            s.cfg != data.cfg for s in data.series):
        raise ValueError("Use lstm_windows with at least 72 unmasked history slots")


class _WithoutDiagnosisTreatment(Model):
    """Use the encoder's support-aware unknown fallback for just these fields."""
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, return_variance=False, metadata=None):
        if metadata is not None:
            metadata = {k: v for k, v in metadata.items()
                        if k not in ("diagnosis_type", "insulin_treatment")}
        return super().forecast(x_enc, x_mark_enc, x_dec, x_mark_dec, return_variance, metadata)


def check_ablation_weights(plan, weights):
    """Reject a checkpoint that would silently undo a fixed zero on load."""
    key = _ZERO_PARAMETERS.get(plan.ablation)
    if key and (key not in weights or torch.count_nonzero(weights[key]).item()):
        raise ValueError("Checkpoint violates the controlled ablation")


def build(data, plan):
    if plan.architecture == "lstm":
        _check_lstm_windows(data)
        return NativeLSTM(history_steps=72)
    if plan.architecture == "timexer":
        # Older source bundles intentionally omit this optional comparison.
        from architectures.timexer import TimeXer
        return TimeXer(steps=data.cfg.steps, support=data.stats.support, patch=data.cfg.patch,
                       width=plan.token_size, layers=plan.encoder_layers)
    if plan.architecture == "matched":
        return MatchedITransformer(steps=data.cfg.steps, support=data.stats.support,
                                   width=plan.token_size, layers=plan.encoder_layers)
    cls = _WithoutDiagnosisTreatment if plan.ablation == "no_diagnosis_treatment" else Model
    model = cls(SimpleNamespace(
        gaussian_forecast=False,
        patch_size=data.cfg.patch, d_model=plan.token_size, n_features=3,
        embed="timeF", freq="h", dropout=.1, include_metadata=plan.include_metadata,
        channel_tokens=plan.channel_tokens, clinical_training_tokens=data.stats.support, factor=1, n_heads=8, d_ff=2048,
        e_layers=plan.encoder_layers, activation="gelu", output_attention=False,
        use_norm=False, reconstruction=plan.mode != "none", forecast_steps=24))
    # Keep all task tokens and projectors, even when their loss is omitted.
    model.optimize_alarms = plan.optimize_alarms
    # Initialize every parameter first. Keep parameter order, optimizer groups,
    # attention masking, and the five metadata positions unchanged.
    model.history_limit = None
    if plan.ablation == "no_recorded_events":
        model.no_recorded_events = True
    elif plan.ablation == "context_1d":
        from trainers.limited_context import DAY
        if data.cfg.patch != 24 or data.cfg.steps <= DAY:
            raise ValueError("One-day control requires longer history in complete 24-slot patches")
        model.history_limit = DAY
    elif plan.ablation == "no_metadata":
        model.encoder_model.include_metadata = False
    elif plan.ablation in _ZERO_PARAMETERS:
        vector = model.get_parameter(_ZERO_PARAMETERS[plan.ablation])
        vector.requires_grad_(False).zero_()
    return model


def on_device(batch, device):
    # Numerical metadata is cast to the embedding dtype/device inside the model.
    if str(device) == "cpu":
        return batch
    moved = batch.copy()
    for key in ("x", "future", "target", "masked", "observed"):
        moved[key] = batch[key].to(device)
    return moved


def _without_recorded_events(batch, patch):
    """Match native augmentation with both source event streams deleted."""
    x = batch["x"].clone()
    # Windows reserves -6 for independent patch draws, even on absent
    # channels and during outages. The local supervision mask does not.
    events = x[:, :, 1:]
    events.masked_fill_(events != -6., -9.)
    if "pre_cgm_patches" in batch:
        count = batch["pre_cgm_patches"]
        if count.shape != (len(x),) or count.dtype != torch.int64:
            raise ValueError("Invalid glucose padding")
        index = torch.arange(x.size(1), device=x.device) // patch
        padded = index < count.to(x.device)[:, None]
        x.masked_fill_(padded.unsqueeze(-1), -9.)
    elif (x == -6.).any():
        raise ValueError("Masked inputs require sensor-only padding")
    return x


def forward(model, batch):
    if isinstance(model, NativeLSTM):
        return None, model(batch["x"]), None, None
    if isinstance(model, MatchedITransformer):
        return None, model(batch["x"], batch["metadata"]), None, None
    if not isinstance(model, Model):
        # Import only after all historical architectures have been handled.
        from architectures.timexer import TimeXer
        if not isinstance(model, TimeXer):
            raise TypeError("Unknown point model")
        forecast = model(batch["x"], batch["metadata"])
        if forecast.shape != (len(batch["x"]), 24) or not torch.isfinite(forecast).all():
            raise ValueError("TimeXer requires 24 finite points per window")
        return None, forecast, None, None
    size = len(batch["x"])
    shape = PeriodicityReshape(model.seq_len)
    x = batch["x"]
    if getattr(model, "no_recorded_events", False):
        x = _without_recorded_events(batch, model.seq_len)
    elif getattr(model, "history_limit", None) is not None:
        from trainers.limited_context import visible_history
        x = visible_history(batch, model.history_limit)
    patches = shape.apply(x, size, 3)
    rec, *heads = model(patches, None, None, None,
                        metadata=batch["metadata"])
    return shape.revert(rec, size, 3), *heads


def losses(model, batch, stats, plan):
    rec, forecast, high, low = forward(model, batch)
    y = (batch["future"] - stats.mean[0]) / stats.scale[0]
    valid = y.isfinite()
    n = valid.sum().clamp_min(1)
    mse = (forecast[valid] - y[valid]).square().sum() / n
    if plan.architecture in {"matched", "lstm", "timexer"}:
        return dict(forecast=mse)

    def alarm(x, high):
        values = alarm_losses(x, batch["future"], high=high)
        return values.sum() / max(1, values.numel())

    parts = dict(forecast=mse)
    if plan.optimize_alarms:
        parts.update(hyper=alarm(high, True), hypo=alarm(low, False))
    args = rec, batch["target"], batch["masked"], batch["observed"]
    if plan.ablation == "context_1d":
        from trainers.limited_context import reconstruction_suffix
        args = reconstruction_suffix(batch, rec, model.history_limit)
    parts["reconstruction"] = reconstruction_loss(
        *args,
        mode=plan.mode, radius=plan.radius, sigma=plan.sigma)
    return parts


@torch.no_grad()
def evaluate(model, data, batch_size, *, expected, prefetch_validation=False):
    if data.augment or data.partition == "train":
        raise ValueError("Require an unaugmented evaluation partition")
    if isinstance(model, NativeLSTM):
        _check_lstm_windows(data)
    model.eval()
    metrics = Metrics()
    device = next(model.parameters()).device
    if type(prefetch_validation) is not bool:
        raise ValueError("Expected a boolean prefetch_validation option")
    if prefetch_validation:
        from trainers.prefetch import validation_batches
        batches = validation_batches(data, batch_size)
    else:
        batches = nullcontext(DataLoader(data, batch_size=batch_size))
    with batches as iterator:
        for batch in iterator:
            batch = on_device(batch, device)
            _, pred, high, low = forward(model, batch)
            logits = (high, low) if getattr(model, "optimize_alarms", False) else None
            metrics.add(batch, pred * data.stats.scale[0] + data.stats.mean[0], logits=logits)
    return metrics.report(expected)


def restore(path, data, digest):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if (checkpoint["split"] != digest or checkpoint["settings"] != asdict(data.cfg)
            or checkpoint["stats"] != data.stats.state()):
        raise ValueError("Split, windows or preprocessing mismatch")
    if "variance_projector.projector.weight" in checkpoint["model"]:
        raise ValueError("Use the pre-removal trainer for Gaussian forecast checkpoints")
    plan = Plan(**checkpoint_plan(checkpoint["plan"]))
    if checkpoint["objective"] != plan.objective:
        raise ValueError("Checkpoint objective does not match plan")
    check_ablation_weights(plan, checkpoint["model"])
    model = build(data, plan)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def _publish_progress(path, *, mode, update, status, history, identity, best_update):
    """Small aggregate sidecar for monitoring. Only latest.pt authorizes resume."""
    if not identity:
        return
    payload = dict(mode=mode, update=update, status=status, package_sha256=identity,
                   validations=len(history), best_update=best_update,
                   validation=history[-1] if history else None)
    tmp = path / "progress.json.tmp"
    tmp.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path / "progress.json")


def _package_identity():
    """Bind checkpoints to the source manifest validated by the batch launcher."""
    source = Path(__file__).resolve().parents[1]
    manifest = source.parent / "SHA256SUMS"
    if source.name != "source" or not manifest.is_file():
        return None
    return sha256(manifest.read_bytes()).hexdigest()


def _version():
    """Tie local artifacts to the checked out implementation when available."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parents[1],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    try:
        return dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, dirty=None)


def _check_separation(train, validation):
    train_ends = {}
    for s in train.series:
        person = s.record.participant_key
        train_ends[person] = max(train_ends.get(person, s.times[-1]), s.times[-1])
    for s in validation.series:
        name, person = s.record.participant_key
        earlier = train_ends.get((name, person))
        if name in HOLDOUT or (earlier is not None and
                              (name not in TEMPORAL or earlier >= s.times[0])):
            raise ValueError("Ineligible or overlapping validation recording")


def fit(train, validation, plan, directory, *, digest, expected,
        until_update=None, resume=False, checkpoint_every=25_000, device="cpu",
        prefetch_training=False, prefetch_validation=False):
    """Pause at an absolute update. Return best weights (None before scoring) and history."""
    if type(prefetch_training) is not bool:
        raise ValueError("Expected a boolean prefetch_training option")
    if type(prefetch_validation) is not bool:
        raise ValueError("Expected a boolean prefetch_validation option")
    if prefetch_training:
        from trainers.prefetch import prefetch, training_segments

    if (train.partition != "train" or validation.partition != "validation" or
            not train.augment or validation.augment or train.cfg != validation.cfg or
            train.stats is not validation.stats or train.withhold or validation.withhold or
            not digest):
        raise ValueError("Require paired development data and split digest")
    if plan.architecture == "lstm":
        _check_lstm_windows(train)
        _check_lstm_windows(validation)
    elif not train.cfg.mask_probability:
        raise ValueError("Transformer training requires nonzero masking")
    _check_separation(train, validation)
    expected = set(expected)
    if any({s.cohort for s in ds.series} != expected for ds in (train, validation)):
        raise ValueError("Incomplete cohort coverage")
    sampler = UniformWindowSampler(train, draws=plan.batch_size * plan.batches_per_epoch,
                                   seed=plan.seed)
    limit = plan.max_updates if until_update is None else until_update
    if type(limit) is not int or not 1 <= limit <= plan.max_updates:
        raise ValueError("Run limit must be an absolute update within the full schedule")
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("Invalid checkpoint interval")
    if device not in ("cpu", "cuda:0"):
        raise ValueError("Expected cpu or a single assigned cuda:0")
    gpu = device == "cuda:0"
    if gpu and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expected exactly one visible GPU")
    inputs = input_digest(train, validation)
    path = Path(directory)
    if not resume:
        path.mkdir(parents=True, exist_ok=False)
    best_path = path / "best.pt"
    latest_path = path / "latest.pt"
    config = dict(objective=plan.objective,
                  plan=asdict(plan), settings=asdict(train.cfg), split=digest,
                  stats=train.stats.state(), train_windows=len(train),
                  validation_windows=len(validation), inputs=inputs,
                  torch_version=str(torch.__version__), numpy_version=str(np.__version__))
    if gpu:
        config.update(device=device, gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
        torch.cuda.manual_seed(plan.seed)
        torch.cuda.reset_peak_memory_stats()
    version = _version()
    identity = _package_identity()
    if identity is not None:
        config["package_sha256"] = identity
    random.seed(plan.seed)
    np.random.seed(plan.seed % 2**32)
    torch.random.default_generator.manual_seed(plan.seed)
    loader = DataLoader(train, batch_size=plan.batch_size, sampler=sampler,
                        generator=torch.Generator().manual_seed(plan.seed))
    model = build(train, plan).to(device)
    if plan.architecture == "lstm":
        # TrainerBasic used fixed-rate Adam on all recurrent and dense parameters.
        optimizer = torch.optim.Adam(model.parameters(), lr=plan.learning_rate,
                                     weight_decay=plan.weight_decay)
        scheduler = None
    else:
        encoder = list(model.encoder_model.parameters())
        if plan.architecture in {"matched", "timexer"}:
            heads = list(model.forecast_projector.parameters())
        else:
            # Preserve the legacy optimizer scope, including fixed missing/mask vectors.
            heads = [p for name, p in model.named_parameters() if "_projector." in name]
            model.mask_token.requires_grad_(False)
            model.missing_token.requires_grad_(False)
        optimizer = torch.optim.Adam([dict(params=encoder, weight_decay=plan.weight_decay),
                                      dict(params=heads)], lr=plan.learning_rate)
        scheduler = CosineAnnealingWarmupRestarts(
            optimizer, first_cycle_steps=plan.cycle_updates // plan.lr_interval, cycle_mult=1,
            max_lr=plan.learning_rate, min_lr=1e-7, warmup_steps=plan.warmup_intervals,
            gamma=1) if plan.schedule_intervals > 1 else None

    update = 0
    history, performance = [], []
    selection = Selection()
    best = None
    if resume:
        state = torch.load(latest_path, weights_only=True, map_location="cpu")
        state["config"]["plan"] = checkpoint_plan(state["config"]["plan"])
        if state["best"] is not None:
            best_config = state["best"]
            best_config["plan"] = checkpoint_plan(best_config["plan"])
            if any(best_config[k] != v for k, v in config.items()):
                raise ValueError("Best checkpoint configuration does not match run")
        if state["config"] != config or state["version"]["commit"] != version["commit"]:
            raise ValueError("Changed plan, source, data, preprocessing or environment")
        update = state["update"]
        selection = Selection(**state["selection"])
        if selection.stopped or limit <= update:
            raise ValueError("Run stopped or requested limit already reached")
        if state["draws"] != update * plan.batch_size:
            raise ValueError("Inconsistent sampling cursor")
        check_ablation_weights(plan, state["model"])
        if state["best"] is not None:
            check_ablation_weights(plan, state["best"]["model"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
        history, performance = state["history"], state["performance"]
        best = state["best"]
        if best is not None:
            # latest.pt is authoritative after a crash between atomic renames.
            atomic_save(best_path, best)
        restore_random(state["rng"])
        del state

    if gpu:
        torch.cuda.synchronize()
    start_update = update
    input_seconds = 0.
    started = time.perf_counter()
    while update < limit and not selection.stopped:
        epoch, batch_offset = divmod(update, plan.batches_per_epoch)
        sampler.set_epoch(epoch, skip=batch_offset * plan.batch_size)
        model.train()
        # Close speculative reads before sampler reuse, including on pause or error.
        if prefetch_training and prefetch_validation:
            batches = training_segments(loader, update=update, cycle_updates=plan.cycle_updates)
        else:
            batches = prefetch(loader) if prefetch_training else nullcontext(iter(loader))
        with batches as iterator:
            for _ in range(batch_offset, plan.batches_per_epoch):
                before_input = time.perf_counter()
                batch = next(iterator)
                input_seconds += time.perf_counter() - before_input
                batch = on_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                parts = losses(model, batch, train.stats, plan)
                loss = sum(parts.values())
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                update += 1
                if scheduler and update % plan.lr_interval == 0:
                    scheduler.step()

                cycle_end = update % plan.cycle_updates == 0
                validate = (cycle_end or update % plan.batches_per_epoch == 0
                            or update == plan.max_updates)
                improved = False
                if validate:
                    report = evaluate(model, validation, plan.batch_size, expected=expected,
                                      prefetch_validation=prefetch_validation)
                    model.train()
                    report.update(update=update, cycle_end=cycle_end)
                    history.append(report)
                    improved = selection.observe(report["score"], update, cycle_end=cycle_end,
                                                 patience=plan.patience, min_delta=plan.min_delta)
                    if improved:
                        best = dict(**config, model=deepcopy(model.state_dict()), version=version,
                                    update=update, draws=update * plan.batch_size,
                                    epoch=epoch, report=report)

                if validate or update == limit or update % checkpoint_every == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = max(time.perf_counter() - started, 1e-9)
                    reason = ("early_stop" if selection.stopped else
                              "complete" if update == plan.max_updates else
                              "paused" if update == limit else "checkpoint")
                    performance.append(dict(
                        update=update, seconds=elapsed, loader_seconds=input_seconds,
                        loss=float(loss.detach()),
                        components={k: float(v.detach()) for k, v in parts.items()},
                        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
                        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if gpu else None,
                        windows_per_second=(update - start_update) * plan.batch_size / elapsed,
                        peak_rss_mib=peak_rss_mib(), next_lr=optimizer.param_groups[0]["lr"]))
                    save_started = time.perf_counter()
                    atomic_save(latest_path, dict(
                        config=config, version=version, update=update, draws=update * plan.batch_size,
                        model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict() if scheduler else None,
                        selection=asdict(selection), best=best, history=history,
                        performance=performance, rng=random_state(device), status=reason))
                    if improved:
                        atomic_save(best_path, best)
                    _publish_progress(path, mode=plan.mode, update=update, status=reason,
                                      history=history, identity=identity,
                                      best_update=selection.best_update)
                    # The completed write duration is available at the next save.
                    performance[-1]["write_seconds"] = time.perf_counter() - save_started
                    start_update = update
                    input_seconds = 0.
                    started = time.perf_counter()
                if selection.stopped or update == limit:
                    break
    return (restore(best_path, validation, digest) if best else None), history
