"""Explicit first-cycle development training from an approved native pack."""
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    os.umask(0o077)
    summary_fd = os.dup(1)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            os.dup2(sink.fileno(), fd)


def require(condition):
    if not condition:
        raise ValueError("Development check failed")


def validate_history(state, plan, update, expected):
    import numpy as np
    from data.windows import HORIZONS
    from trainers.native_run import Selection

    def metric(x):
        return type(x) in (int, float) and x >= 0

    def vector(values, size=len(HORIZONS)):
        return isinstance(values, list) and len(values) == size and all(map(metric, values))

    def finite(x):
        if isinstance(x, (list, dict)):
            return all(finite(v) for v in (x.values() if isinstance(x, dict) else x))
        if isinstance(x, int):
            return abs(x) <= sys.float_info.max
        return x is None or (isinstance(x, float) and math.isfinite(x))

    history = state["history"]
    checks = set(range(plan.batches_per_epoch, update + 1, plan.batches_per_epoch))
    if update == plan.cycle_updates:
        checks.add(update)
    require([row["update"] for row in history] == sorted(checks) and finite(history))
    selection = Selection()
    trained = plan.architecture == "native" and plan.optimize_alarms
    for row in history:
        cycle = row["update"] == plan.cycle_updates
        cohorts = row.get("cohorts")
        require(row["cycle_end"] is cycle and isinstance(cohorts, dict)
                and cohorts and set(cohorts) == expected)
        for details in cohorts.values():
            require(isinstance(details, dict) and vector(details.get("rmse"))
                    and vector(details.get("mae")))
            for counts in (details.get("people"), details.get("windows")):
                require(isinstance(counts, list) and len(counts) == len(HORIZONS)
                        and all(type(n) is int and n > 0 for n in counts))
            require(all(n <= w for n, w in zip(details["people"], details["windows"])))
        require("alarm_bce" in row)
        require(vector(row["alarm_bce"], 2) if trained else row["alarm_bce"] is None)
        # Match Metrics.report exactly, including sorted cohort order and the two reductions.
        with np.errstate(over="ignore"):
            means = np.mean([cohorts[c]["rmse"] for c in sorted(cohorts)], axis=0)
            score = float(means.mean())
        require(vector(row.get("rmse")) and np.array_equal(means, row["rmse"])
                and metric(row.get("score")) and score == row["score"])
        selection.observe(score, row["update"], cycle_end=cycle,
                          patience=plan.patience, min_delta=plan.min_delta)
    require(state["selection"] == asdict(selection))
    require(state["performance"][-1]["update"] == update and finite(state["performance"]))
    return selection.best_update


def checkpoint(path, plan, update, config, expected, *, final):
    import torch

    def weights(model):
        require(model and all(torch.isfinite(t).all().item() for t in model.values()))

    latest = path / "latest.pt"
    require(latest.is_file() and not latest.is_symlink() and not (path / "best.pt").is_symlink())
    state = torch.load(latest, weights_only=True, map_location="cpu")
    require(state["status"] in (("paused",) if final else ("paused", "checkpoint")))
    require(state["update"] == update and state["draws"] == update * plan.batch_size)
    require(all(state["config"][k] == v for k, v in config.items()))
    best_update = validate_history(state, plan, update, expected)
    weights(state["model"])
    best = state["best"]
    require((best is None) == (best_update == 0))
    # Refuse an interrupted pair before fit can recreate or overwrite best.pt.
    best_path = path / "best.pt"
    if best is None:
        require(not best_path.exists())
    else:
        require(best["update"] == best_update and all(best[k] == v for k, v in config.items()))
        require(best["report"] in state["history"] and best["report"]["update"] == best_update)
        weights(best["model"])
        require(best_path.is_file())
        stored = torch.load(best_path, weights_only=True, map_location="cpu")
        saved_model = stored.pop("model")
        require(stored == {k: v for k, v in best.items() if k != "model"})
        require(saved_model.keys() == best["model"].keys())
        for k, tensor in saved_model.items():
            require(tensor.dtype == best["model"][k].dtype and torch.equal(tensor, best["model"][k]))
    return state["history"]


def run(argv):
    from trainers.stage_c import LauncherParser, check_blocks

    parser = LauncherParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--input-digest", required=True)
    parser.add_argument("--mode", choices=("full", "cgm"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--start", type=int, required=True)
    a = parser.parse_args(argv)
    require(0 <= a.start < a.until <= 1_662_500)
    require(all(re.fullmatch("[a-f0-9]{64}", v) for v in (a.digest, a.input_digest)))
    require(a.pack.is_absolute() and a.pack.is_file() and a.output.is_absolute())
    require(not a.output.is_symlink() and (a.output.is_dir() if a.start else not a.output.exists()))

    import torch
    from data.windows import HORIZONS, STEP, nearest
    from pipeline.native_pack import read_pack
    from pipeline.native_data import datasets, DEVELOPMENT
    from trainers.native import fit
    from trainers.native_pilot import PLAN
    from trainers.native_run import input_digest

    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 4090")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    require(torch.get_default_dtype() == torch.float32)
    plan = replace(PLAN, mode=a.mode)
    require(plan.cycle_updates == 1_662_500)
    blocks = read_pack(a.pack, a.digest)
    check_blocks(blocks)
    data = datasets(blocks)
    train, val = data["train"], data["validation"]
    require(input_digest(train, val) == a.input_digest)
    for role in ("train", "validation"):
        require(len(data[role]) == sum(len(s.origins) for s in blocks[role]) > 0)

    # Full validation coverage, using the frozen 120 s tolerance (< half a step).
    missing = {(c, h) for c in DEVELOPMENT for h in HORIZONS}
    for s in val.series:
        for h in HORIZONS:
            key = (s.cohort, h)
            if key in missing and (nearest(s.times, s.origins + h * STEP,
                                           s.cfg.target_seconds * 1e9) >= 0).any():
                missing.remove(key)
    require(not missing)

    config = dict(plan=asdict(plan), split=a.digest, inputs=a.input_digest,
                  train_windows=len(train), validation_windows=len(val),
                  stats=train.stats.state(), settings=asdict(train.cfg))
    previous = checkpoint(a.output, plan, a.start, config, DEVELOPMENT, final=False) if a.start else []
    _, history = fit(train, val, plan, a.output, digest=a.digest, expected=DEVELOPMENT,
                     until_update=a.until, resume=bool(a.start), checkpoint_every=25_000,
                     device="cuda:0")
    saved = checkpoint(a.output, plan, a.until, config, DEVELOPMENT, final=True)
    require(saved == history and saved[:len(previous)] == previous)
    return dict(mode=a.mode, start=a.start, update=a.until, validations=len(saved),
                train_windows=len(train), validation_windows=len(val))


if __name__ == "__main__":
    try:
        report = run(sys.argv[1:])
        os.write(summary_fd, (json.dumps(report, allow_nan=False) + "\n").encode())
    except BaseException:
        os.write(summary_fd, b"Development run failed. No result accepted.\n")
        sys.exit(1)
