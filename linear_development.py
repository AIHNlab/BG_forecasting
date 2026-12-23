"""CPU-only comparison on an approved packed development split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter


def require(ok):
    if not ok:
        raise ValueError("Invalid development comparison")


def measured(data):
    """Independent counts for the native horizons, before fitting or scoring."""
    from data.windows import HORIZONS, STEP, nearest
    from pipeline.native_data import DEVELOPMENT

    require(data.partition in ("train", "validation"))
    counts = {}
    for name in sorted(DEVELOPMENT):
        rows = [s for s in data.series if s.cohort == name]
        windows, people = [], []
        for horizon in HORIZONS:
            n, seen = 0, set()
            for s in rows:
                # Disjoint tolerance bands make this equivalent to Series.targets.
                tol = s.cfg.target_seconds * 1e9
                require(2 * tol < STEP)
                ix = nearest(s.times, s.origins + horizon * STEP, tol)
                hits = int((ix >= 0).sum())
                if hits:
                    seen.add(s.record.person)
                    n += hits
            require(n > 0)
            windows.append(n)
            people.append(len(seen))
        counts[name] = dict(windows=windows, people=people)
    return counts


def validate(metrics, expected):
    for method in ("global", "local", "persistence"):
        details = metrics[method]["cohorts"]
        require(details.keys() == expected.keys())
        for name, counts in expected.items():
            for key, values in counts.items():
                require(details[name][key] == values)


def run(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--pack-sha256", required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--input-digest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args(argv)
    require(all(re.fullmatch("[a-f0-9]{64}", v)
                for v in (a.pack_sha256, a.digest, a.input_digest)))
    require(a.pack.is_absolute() and a.pack.is_file() and not a.pack.is_symlink())
    require(a.output.is_absolute())
    a.output.mkdir(mode=0o700, exist_ok=False)

    import torch
    from data.windows import HORIZONS
    from pipeline.native_data import datasets
    from pipeline.native_pack import read_pack
    from trainers.native_linear import Linear
    from trainers.native_run import input_digest
    from trainers.stage_c import check_blocks

    torch.set_num_threads(1)
    start = perf_counter()
    with a.pack.open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
        require(checksum.hexdigest() == a.pack_sha256)
        stream.seek(0)
        blocks = read_pack(stream, a.digest)
    check_blocks(blocks)
    data = datasets(blocks)
    train, val = data["train"], data["validation"]
    require(train.partition == "train" and val.partition == "validation")
    require(input_digest(train, val) == a.input_digest)
    for role, windows in data.items():
        require(len(windows) == sum(len(s.origins) for s in blocks[role]) > 0)
    training_counts, expected = measured(train), measured(val)
    prepared = perf_counter()
    model = Linear(train, batch_size=4096)
    fitted = perf_counter()
    metrics = model.evaluate(val, batch_size=4096)
    done = perf_counter()
    validate(metrics, expected)
    report = dict(rcond=1e-6, diagnostics=model.diagnostics, split=a.digest, inputs=a.input_digest, pack_sha256=a.pack_sha256,
                  horizons_minutes=[5*h for h in HORIZONS], train_origins=len(train),
                  validation_origins=len(val), train_measured=training_counts,
                  train_filled_lags=model.filled, validation=metrics,
                  preparation_seconds=prepared-start, fit_seconds=fitted-prepared,
                  evaluation_seconds=done-fitted)
    payload = json.dumps(report, allow_nan=False)
    partial = a.output / ".partial"
    try:
        with partial.open("x", encoding="utf-8") as stream:
            print(payload, file=stream)
        partial.rename(a.output / "linear.json")
    finally:
        partial.unlink(missing_ok=True)
    return report


if __name__ == "__main__":
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    status = os.dup(1)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            os.dup2(sink.fileno(), fd)
    try:
        run(sys.argv[1:])
    except BaseException:
        os.write(status, b"Development comparison failed. No result accepted.\n")
        sys.exit(1)
    os.write(status, b"Development comparison complete.\n")
