"""CPU structural audit of an already authenticated, CPU-mapped latest.pt.

Call check_resume_state before fit(resume=True), in the pinned training runtime.
Pass trusted training Windows (lstm_windows for LSTM) and independent arguments.
Also authenticate file hashes, input/package identity and the separate best.pt.
Structural checks cannot authenticate plausible alternative RNG or moment values.
"""
from dataclasses import asdict
import math
import random

import numpy as np
import pandas as pd
import torch

from trainers.frozen_checkpoint import _selection
from trainers.native import Plan, build, check_ablation_weights, checkpoint_plan
from trainers.native_run import Selection


def _check(ok, name):
    if not ok:
        raise ValueError("Invalid resume " + name)


def _same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], v) for k, v in b.items())
    if isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _schedule(plan, update):
    if plan.architecture == "lstm" or plan.schedule_intervals <= 1:
        return plan.learning_rate, None
    ticks = update // plan.lr_interval
    length = plan.cycle_updates // plan.lr_interval
    cycle, pos = divmod(ticks, length)
    warm, low, high = plan.warmup_intervals, 1e-7, plan.learning_rate
    if not ticks:  # init_lr resets even a zero-warmup schedule to its floor
        lr = low
    elif pos < warm:
        lr = (high - low) * pos / warm + low
    else:
        lr = low + (high - low) * (1 + math.cos(math.pi * (pos - warm) / (length - warm))) / 2
    return lr, dict(first_cycle_steps=length, cur_cycle_steps=length, cycle_mult=1,
                    cycle=cycle, step_in_cycle=pos, last_epoch=ticks, gamma=1,
                    base_max_lr=high, max_lr=high, warmup_steps=warm,
                    min_lr=low, base_lrs=[low, low], _step_count=0)


def _rng(state, device, cuda_bytes):
    _check(set(state) == {"torch", "python", "numpy", "cuda"}, "RNG schema")
    py = random.Random(0)
    version, words, spare = state["python"]
    _check(version == 3 and len(words) == 625 and type(words[-1]) is int
           and 0 <= words[-1] <= 624 and any(words[:-1])
           and (spare is None or math.isfinite(spare)), "Python RNG encoding")
    py.setstate(state["python"])
    _check(py.getstate() == state["python"] and math.isfinite(py.random()), "Python RNG")
    npg = np.random.RandomState(0)
    kind, keys, pos, flag, cached = state["numpy"]
    _check(kind == "MT19937" and len(keys) == 624 and any(keys)
           and all(type(k) is int and 0 <= k < 2**32 for k in keys)
           and type(pos) is int and 0 <= pos <= 624 and flag in (0, 1)
           and math.isfinite(cached), "NumPy RNG")
    npg.set_state(state["numpy"])
    _check(math.isfinite(npg.random_sample()), "NumPy RNG")
    gen = torch.Generator(device="cpu")
    for key, size in (("torch", gen.get_state().numel()), ("cuda", cuda_bytes)):
        raw = state[key]
        if key == "cuda" and device == "cpu":
            _check(raw is None, "unexpected CUDA RNG")
            continue
        _check(type(size) is int and size > 0 and type(raw) is torch.Tensor
               and raw.device.type == "cpu" and raw.dtype == torch.uint8
               and raw.is_contiguous() and raw.shape == (size,), "RNG bytes")
    gen.set_state(state["torch"])
    _check(torch.equal(gen.get_state(), state["torch"]), "Torch RNG")
    torch.rand(1, generator=gen)


def _clinical_steps(train, plan, encoder, update):
    # Adam skips unused categorical parameters. Reproduce per-batch presence
    # using only origin counts and metadata. Never construct history windows.
    tokens = encoder.categorical_tokens
    bits = {id(p): 1 << i for i, p in enumerate(tokens.values())}
    _check(len(bits) <= 32, "token layout")
    codes = np.empty(len(train), dtype=np.uint32)
    start = 0
    for s in train.series:
        clinical = s.record.clinical
        cutoff = clinical.available_at
        n = len(s.origins)
        split = 0 if cutoff is None or pd.isna(cutoff) else s.origins.searchsorted(pd.Timestamp(cutoff).value)
        for left, right in ((0, split), (split, n)):
            if right <= left:
                continue
            fields = clinical.tokens(pd.Timestamp(s.origins[left], tz=s.tz))
            mask = 0
            for field, value in fields.items():
                # torch.where builds both branches for numerical fields.
                if (field in ("age", "bmi") or not encoder.include_metadata
                        or (plan.ablation == "no_diagnosis_treatment"
                            and field in ("diagnosis_type", "insulin_treatment"))):
                    value = "unknown_" + field
                mask |= bits.get(id(encoder._clinical_token(field, value)), 0)
            codes[start+left:start+right] = mask
        start += n
    _check(start == len(train), "training index")
    if np.all(codes == codes[0]):
        return {id(p): update if int(codes[0]) & bits[id(p)] else 0
                for key, p in tokens.items() if not key.endswith("_token")}
    # A batch may straddle a pool pass. Match UniformWindowSampler's shuffle.
    batch = plan.batch_size
    draws = update * batch
    seen = np.zeros(update, dtype=np.uint32)
    for epoch, base in enumerate(range(0, draws, start)):
        order = np.arange(start, dtype=np.int32 if start <= 2**31-1 else np.int64)
        np.random.default_rng(np.random.SeedSequence(plan.seed, spawn_key=(epoch,))).shuffle(order)
        for lo in range(0, min(start, draws-base), 1 << 18):
            hi = min(start, draws-base, lo + (1 << 18))
            np.bitwise_or.at(seen, np.arange(base+lo, base+hi) // batch, codes[order[lo:hi]])
    return {id(p): int(np.count_nonzero(seen & bits[id(p)]))
            for key, p in tokens.items() if not key.endswith("_token")}


def _tensor(t, reference):
    return (type(t) is torch.Tensor and t.device.type == "cpu" and t.layout == torch.strided
            and t.dtype == reference.dtype and t.shape == reference.shape and not t.requires_grad
            and t.is_contiguous() and torch.isfinite(t).all().item())


def _weight_storage(state, model, plan, update):
    # fit republishes the embedded best on resume, even when it is older.
    reference = model.state_dict()
    snapshots = [state["model"]]
    best = state["best"]
    if best is not None:
        snapshots.append(best["model"])
    for weights in snapshots:
        _check(isinstance(weights, dict) and weights.keys() == reference.keys()
               and all(_tensor(weights[k], t) for k, t in reference.items()), "weights")
        check_ablation_weights(plan, weights)
    if best is not None and best["update"] == update:
        _check(all(torch.equal(state["model"][k], best["model"][k]) for k in reference),
               "best weights at current update")

    # LSTM parameters can be packed together, but no weight ranges overlap.
    tensors = [t for weights in snapshots for t in weights.values()]
    spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in tensors)
    _check(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "overlapping weights")
    return {t.untyped_storage().data_ptr() for t in tensors}


def _adam(state, model, train, plan, update, lr, scheduled, used_storage):
    names = {id(p): name for name, p in model.named_parameters()}
    sparse = {}
    if plan.architecture == "lstm":
        groups = [dict(params=list(model.parameters()), weight_decay=plan.weight_decay)]
    else:
        encoder = model.encoder_model
        sparse = _clinical_steps(train, plan, encoder, update)
        if plan.architecture == "timexer":
            heads = list(model.forecast_projector.parameters())
            params = [*encoder.parameters(), *heads]
            _check(len(params) == len(names) and {id(p) for p in params} == set(names)
                   and all(p.requires_grad for p in params), "TimeXer optimizer scope")
        else:
            heads = [p for name, p in model.named_parameters() if "_projector." in name]
        groups = [dict(params=list(encoder.parameters()), weight_decay=plan.weight_decay),
                  dict(params=heads)]
    reference = torch.optim.Adam(groups, lr=plan.learning_rate).state_dict()["param_groups"]
    for group in reference:
        if scheduled:
            group["initial_lr"] = plan.learning_rate
        group["lr"] = lr
    opt = state["optimizer"]
    _check(set(opt) == {"state", "param_groups"} and _same(opt["param_groups"], reference),
           "Adam groups or rate")
    slots = opt["state"]
    _check(type(slots) is dict and all(type(i) is int for i in slots), "Adam indices")
    expected = set()
    no_metadata = plan.architecture != "lstm" and not model.encoder_model.include_metadata
    for i, param in enumerate(p for group in groups for p in group["params"]):
        name = names[id(param)]
        if (not param.requires_grad or (not plan.optimize_alarms and name.startswith(
                ("hyperglycemia_projector.", "hypoglycemia_projector.")))
                or (no_metadata and "numerical_embeddings." in name)):
            continue
        steps = sparse.get(id(param), update)
        if not steps:
            continue
        expected.add(i)
        slot = slots[i]
        _check(set(slot) == {"step", "exp_avg", "exp_avg_sq"}
               and _tensor(slot["step"], torch.empty((), dtype=torch.float32))
               and slot["step"].item() == steps, "Adam step")
        _check(_tensor(slot["exp_avg"], param) and _tensor(slot["exp_avg_sq"], param)
               and (slot["exp_avg_sq"] >= 0).all().item(), "Adam moments")
        # Adam mutates steps and both moments in place. Distinct views can
        # share a storage even when their first-element pointers differ.
        for tensor in slot.values():
            storage = tensor.untyped_storage().data_ptr()
            _check(not tensor.is_inference() and storage not in used_storage, "Adam storage")
            used_storage.add(storage)
        if plan.mode == "none" and name.startswith("reconstruction_projector."):
            _check(not slot["exp_avg"].any() and not slot["exp_avg_sq"].any(), "disabled reconstruction")
    _check(set(slots) == expected, "Adam coverage")


def check_resume_state(state, train, *, plan, update, expected, device, cuda_bytes=16):
    """Return the next Adam LR or raise ValueError. Accept only resumable states.

    CUDA RNG is opaque. Supply the independently known serialized byte length
    for the pinned runtime. No CUDA call is made. Caller verifies best.pt.
    """
    try:
        _check(type(plan) is Plan and type(update) is int and 0 < update < plan.max_updates
               and type(state["update"]) is int and state["update"] == update
               and type(state["draws"]) is int and state["draws"] == update * plan.batch_size
               and state["status"] in ("paused", "checkpoint"), "cursor")
        cfg = state["config"]
        expected = set(expected)
        _check(device in ("cpu", "cuda:0") and cfg.get("device", "cpu") == device
               and cfg["torch_version"] == str(torch.__version__)
               and cfg["numpy_version"] == str(np.__version__)
               and cfg["objective"] == plan.objective
               and _same(checkpoint_plan(cfg["plan"]), asdict(plan))
               and train.partition == "train" and train.augment and not train.withhold
               and (plan.architecture == "lstm" or train.cfg.mask_probability > 0)
               and len(train) > 0 and train.cfg.stride == 1 and cfg["train_windows"] == len(train)
               and cfg["stats"] == train.stats.state() and cfg["settings"] == asdict(train.cfg)
               and expected == {s.cohort for s in train.series}, "configuration")
        lr, schedule = _schedule(plan, update)
        saved = state["scheduler"]
        if schedule is not None and "verbose" in saved:
            schedule["verbose"] = False
        _check(_same(saved, schedule), "scheduler")
        perf = state["performance"]
        _check(perf and perf[-1]["update"] == update, "performance cursor")
        last = 0
        for row in perf:
            k = row["update"]
            _check(type(k) is int and last < k <= update and row["next_lr"] == _schedule(plan, k)[0],
                   "rate history")
            last = k
        if update < min(plan.batches_per_epoch, plan.cycle_updates):
            _check(state["history"] == [] and state["best"] is None
                   and state["selection"] == asdict(Selection()), "premature selection")
        else:
            selected = _selection(dict(state, status="paused"), plan, update, expected)
            best = state["best"]
            _check(_same(checkpoint_plan(best["plan"]), asdict(plan))
                   and all(best[key] == value for key, value in cfg.items() if key != "plan")
                   and best["report"] == selected
                   and type(best["update"]) is int and best["update"] == selected["update"]
                   and type(best["epoch"]) is int
                   and best["epoch"] == (best["update"] - 1) // plan.batches_per_epoch
                   and type(best["draws"]) is int
                   and best["draws"] == plan.batch_size * selected["update"], "best cursor")
        _rng(state["rng"], device, cuda_bytes)
        with torch.random.fork_rng(devices=[], device_type="cpu"), torch.device("cpu"):
            model = build(train, plan)
        used_storage = _weight_storage(state, model, plan, update)
        _adam(state, model, train, plan, update, lr, schedule is not None, used_storage)
        return lr
    except (KeyError, TypeError, AttributeError, RuntimeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed resume state") from exc
