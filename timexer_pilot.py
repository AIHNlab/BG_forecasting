"""Single-use TimeXer development pilot. Only aggregate timings leave scratch."""
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def require(condition):
    if not condition:
        raise ValueError("TimeXer pilot check failed")


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def check_timing(values, expected):
    """Check the complete release allowlist, including on readback."""
    require(set(values) == {
        "warmup_batches", "timed_batches", "validation_windows", "preparation_seconds",
        "fit_seconds", "warmup_seconds", "block_seconds", "loader_seconds", "first_write_s",
        "validation_seconds", "validation_windows_s", "checkpoint_bytes", "peak_rss_mib",
        "peak_allocated_mib", "peak_reserved_mib",
    })
    for name, value in values.items():
        require(number(value) and (name == "loader_seconds" or value > 0))
    for name in ("warmup_batches", "timed_batches", "validation_windows", "checkpoint_bytes"):
        require(type(values[name]) is int)
    require(values["warmup_batches"] == values["timed_batches"] == 100
            and values["validation_windows"] == expected
            and values["loader_seconds"] <= values["block_seconds"]
            and values["warmup_seconds"] + values["block_seconds"] <= values["fit_seconds"]
            and values["peak_allocated_mib"] <= values["peak_reserved_mib"]
            and values["validation_windows_s"] == expected / values["validation_seconds"])


def check_adam(model, optimizer, plan):
    """Adam creates state lazily for clinical categories present in a batch."""
    import torch

    groups, states = optimizer["param_groups"], optimizer["state"]
    parameters = list(model.named_parameters())
    boundary = len(list(model.encoder_model.parameters()))
    require(len(groups) == 2 and 0 < boundary < len(parameters))
    require(groups[0]["params"] == list(range(boundary))
            and groups[1]["params"] == list(range(boundary, len(parameters)))
            and [g["weight_decay"] for g in groups] == [plan.weight_decay, 0.]
            and all(g["lr"] == 1e-7 and g["betas"] == (.9, .999) for g in groups))
    require(set(states) <= set(range(len(parameters))))
    for index, (name, param) in enumerate(parameters):
        categorical = name.startswith("encoder_model.categorical_tokens.")
        if index not in states:
            require(categorical)
            continue
        row = states[index]
        require(set(row) == {"step", "exp_avg", "exp_avg_sq"})
        step = row["step"].item()
        require(1 <= step <= 200 and step == int(step) and (categorical or step == 200))
        for key in ("exp_avg", "exp_avg_sq"):
            moment = row[key]
            require(moment.shape == param.shape and moment.dtype == param.dtype
                    and torch.isfinite(moment).all().item())
        require((row["exp_avg_sq"] >= 0).all().item())


def check_state(state, config, plan, model):
    import torch
    from trainers.native_run import Selection

    require(state["config"] == config and state["update"] == 200
            and state["draws"] == 200 * plan.batch_size and state["status"] == "paused"
            and state["history"] == [] and state["best"] is None
            and state["selection"] == asdict(Selection()))
    # No LR boundary yet. Selection has its original +inf sentinels until validation.
    scheduler = state["scheduler"]
    # Reject nonfinite scalar settings as well as nonfinite weights and moments.
    json.dumps([scheduler, state["optimizer"]["param_groups"], state["performance"]], allow_nan=False)
    require(scheduler["cycle"] == scheduler["step_in_cycle"] == scheduler["last_epoch"] == 0
            and scheduler["base_lrs"] == [1e-7, 1e-7]
            and scheduler["min_lr"] == 1e-7 and scheduler["max_lr"] == plan.learning_rate
            and scheduler["warmup_steps"] == plan.warmup_intervals
            and scheduler["first_cycle_steps"] == plan.cycle_updates // plan.lr_interval)
    warm, timed = state["performance"]
    require([warm["update"], timed["update"]] == [100, 200])
    for row in (warm, timed):
        require(number(row["loss"]) and row["components"] == {"forecast": row["loss"]}
                and row["next_lr"] == 1e-7 and 0 <= row["loader_seconds"] <= row["seconds"]
                and 0 < row["peak_allocated_mib"] <= row["peak_reserved_mib"])
        require(all(number(row[k]) and row[k] > 0 for k in (
            "seconds", "peak_allocated_mib", "peak_reserved_mib", "windows_per_second",
            "peak_rss_mib")))
    for name, tensor in model.state_dict().items():
        saved = state["model"][name]
        require(saved.dtype == tensor.dtype and torch.isfinite(saved).all().item())
    model.load_state_dict(state["model"], strict=True)
    check_adam(model, state["optimizer"], plan)
    return warm, timed


def check_validation(report, sample, expected):
    """Independently verify measured endpoints, including the partial final batch."""
    import numpy as np
    from data.windows import HORIZONS

    require(report["alarm_bce"] is None and number(report["score"])
            and set(report["cohorts"]) == expected)
    counts = {name: np.zeros(3, dtype=int) for name in expected}
    columns = np.array(HORIZONS) - 1
    for series in sample.series:
        for origin in series.origins:
            counts[series.cohort] += np.isfinite(series.targets(origin)[0][columns])
    vectors = [report["rmse"]]
    for name, row in report["cohorts"].items():
        require(row["windows"] == counts[name].tolist() and min(row["windows"]) > 0)
        require(len(row["people"]) == 3 and all(type(n) is int and 0 < n <= w
                                                for n, w in zip(row["people"], row["windows"])))
        vectors.extend([row["rmse"], row["mae"]])
    require(all(len(v) == 3 and all(map(number, v)) for v in vectors))


def benchmark(train, validation, sample, args, work):
    import numpy as np
    import torch
    from pipeline.native_data import DEVELOPMENT
    from trainers.native import build, evaluate, fit, timexer_plan
    from trainers.native_pilot import PLAN

    plan = timexer_plan(PLAN)
    require(plan.architecture == "timexer" and plan.objective == "point-only-v1"
            and plan.batch_size == 32 and plan.seed == 42 and plan.cycle_updates == 1_662_500
            and min(plan.batches_per_epoch, plan.lr_interval) > 200)
    require(torch.get_default_dtype() == torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    config = dict(plan=asdict(plan), objective=plan.objective, settings=asdict(train.cfg),
                  stats=train.stats.state(), train_windows=len(train), validation_windows=len(validation),
                  inputs=args.input_digest, split=args.digest, package_sha256=args.package_sha256,
                  torch_version=str(torch.__version__), numpy_version=str(np.__version__),
                  device="cuda:0", gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    # Preserve the full paired input identity in fit. No scheduled validation in 200 steps.
    start = perf_counter()
    best, history = fit(train, validation, plan, work, digest=args.digest, expected=DEVELOPMENT,
                        device="cuda:0", until_update=200, checkpoint_every=100, resume=False)
    torch.cuda.synchronize()
    fit_seconds = perf_counter() - start
    checkpoint = work / "latest.pt"
    require(best is None and history == [] and not (work / "best.pt").exists()
            and checkpoint.is_file() and not checkpoint.is_symlink())
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = build(train, plan)
    warm, timed = check_state(state, config, plan, model)
    del state
    model.to("cuda:0").eval()
    torch.cuda.synchronize()
    start = perf_counter()
    report = evaluate(model, sample, plan.batch_size, expected=DEVELOPMENT)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    check_validation(report, sample, DEVELOPMENT)
    return dict(warmup_batches=100, timed_batches=100, validation_windows=len(sample),
                fit_seconds=fit_seconds, warmup_seconds=warm["seconds"], block_seconds=timed["seconds"],
                loader_seconds=timed["loader_seconds"], first_write_s=warm["write_seconds"],
                validation_seconds=elapsed, validation_windows_s=len(sample) / elapsed,
                checkpoint_bytes=checkpoint.stat().st_size, peak_rss_mib=timed["peak_rss_mib"],
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)


def private_directory(path):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_dir()
            and path.stat().st_uid == os.getuid() and path.stat().st_mode & 0o7777 == 0o700)


def run(argv):
    from trainers.stage_c import LauncherParser, check_blocks, check_sample, matched_launch

    parser = LauncherParser()
    parser.add_argument("--architecture", choices=("timexer",), required=True)
    parser.add_argument("--expected-sample-size", required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--input-digest", required=True)
    parser.add_argument("--package-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require(re.fullmatch("[1-9][0-9]*", args.expected_sample_size))
    size = int(args.expected_sample_size)
    require(all(re.fullmatch("[a-f0-9]{64}", x)
                for x in (args.digest, args.input_digest, args.package_sha256)))
    allocation = dict(SLURM_JOB_ACCOUNT="gratis", SLURM_JOB_QOS="job_gratis",
                      SLURM_JOB_PARTITION="gpu", SLURM_JOB_NUM_NODES="1", SLURM_NTASKS="1",
                      SLURM_CPUS_PER_TASK="2", SLURM_MEM_PER_NODE="16384", SLURM_GPUS_ON_NODE="1")
    require(all(os.environ.get(k) == v for k, v in allocation.items()))
    require(all(not os.environ.get(k) for k in ("SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"))
            and os.environ.get("SLURM_RESTART_COUNT", "0") == "0")
    args.local_lstm = False  # Never enable the local-device route of matched_launch.
    root, package, archive, _ = matched_launch(__file__, args)
    require(package == args.package_sha256 and str(root) == os.environ["SLURM_SUBMIT_DIR"]
            and (root / "source/architectures/timexer.py").is_file())
    private_directory(root)
    scratch = Path(os.environ["TMPDIR"])
    private_directory(scratch)
    require(re.fullmatch(r"timexer-pilot\.[A-Za-z0-9]{10}", scratch.name)
            and scratch.parent == Path(os.environ.get("SLURM_TMPDIR") or "/tmp")
            and not root.is_relative_to(scratch) and not scratch.is_relative_to(root))
    require(args.pack.is_absolute() and args.pack.is_file() and args.pack.resolve() == args.pack
            and not args.pack.is_relative_to(scratch) and not args.pack.is_relative_to(root / "source"))
    require(args.output == root / "result-timexer")
    args.output.mkdir(mode=0o700, exist_ok=False)

    from data.windows import Settings
    from pipeline.native_data import datasets
    from pipeline.native_pack import read_pack
    from trainers.development_timing import timing_validation
    from trainers.native_run import input_digest

    start = perf_counter()
    with args.pack.open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
        require(h.hexdigest() == archive)
        stream.seek(0)
        blocks = read_pack(stream, args.digest)
    check_blocks(blocks)
    data = datasets(blocks)
    train, validation = data["train"], data["validation"]
    require(train.cfg == validation.cfg == Settings() and train.stats is validation.stats
            and train.augment and not validation.augment and not train.withhold and not validation.withhold
            and input_digest(train, validation) == args.input_digest)
    sample = timing_validation(validation, per_visit=16, seed=42)
    require(check_sample(validation) == len(sample) == size)
    prepared = perf_counter() - start
    with TemporaryDirectory(dir=scratch, prefix="private-") as tmp:
        result = benchmark(train, validation, sample, args, Path(tmp) / "fit")
    values = dict(preparation_seconds=prepared, **result)
    check_timing(values, size)
    partial = args.output / ".partial"
    try:
        with partial.open("x", encoding="utf-8") as stream:
            print(json.dumps(values, allow_nan=False), file=stream)
        partial.rename(args.output / "timing.json")
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.umask(0o077)
    status = os.dup(1)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            os.dup2(sink.fileno(), fd)
    try:
        run(sys.argv[1:])
    except BaseException:
        os.write(status, b"TimeXer pilot failed. No result accepted.\n")
        sys.exit(1)
    os.write(status, b"TimeXer pilot complete.\n")
