"""Build a private development pack locally with the original seed-42 split.

python -B -m build_development_pack --root /authorized/root --output /private/new
The parent must exist on a Linux filesystem supporting atomic no-replace rename.
Keep development.npz and receipt.json private. Independently retain the receipt
before reuse. Inventory still covers all source roles for split identity.
"""
import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def _require(condition):
    if not condition:
        raise ValueError("Development pack check failed")


def _ordered_content(blocks, *, packed):
    """Compare every ordered array, including zero-window visits and padding.

    Predict the writer's cohort-relative clocks and pseudonyms independently
    from source order. The ordinary input_digest is meaningful only after
    pseudonymization and Windows filtering.
    """
    from pipeline.native_pack import ROLES, _arrays

    offsets, people, visits = {}, {}, {}
    if not packed:
        for role in ROLES:
            for s in blocks[role]:
                key = s.cohort, s.record.person
                offsets[key] = min(offsets.get(key, s.times[0]), s.times[0])
    h = sha256()
    for role in ROLES:
        for s in blocks[role]:
            r = s.record
            person, visit, shift = r.person, r.visit, 0
            if not packed:
                shift = offsets[s.cohort, r.person]
                ids = people.setdefault(s.cohort, {})
                person = "p" + str(ids.setdefault(r.person, len(ids)))
                names = visits.setdefault((r.dataset, person), {})
                visit = "v" + str(names.setdefault(r.visit, len(names)))
            else:
                _require(s.tz is None)
            h.update(repr((role, r.dataset, person, visit, r.clinical, s.cohort,
                           s.cadence, s.cfg)).encode())
            for name, a in _arrays(s):
                if shift and not name.endswith("values"):
                    a = a - shift
                h.update(repr((name, a.shape, a.dtype.str)).encode())
                h.update(a.tobytes())
    return h.digest()


def _inspect(blocks, *, packed):
    from data.windows import Series, Settings
    from pipeline.native_data import datasets
    from pipeline.native_pack import DATASETS, ROLES
    from trainers.native import _check_separation
    from trainers.stage_c import check_blocks
    from trainers.verified_validation import _scaler

    check_blocks(blocks)
    for role in ROLES:
        for s in blocks[role]:
            _require(type(s) is Series and s.cfg == Settings(seed=42)
                     and s.record.dataset in DATASETS and s.record.clinical.source == s.record.dataset
                     and not any(hasattr(s, k) for k in ("scenario", "scenario_seed",
                                 "_chronos_sample", "_chronos_split", "_chronos_support")))
    data = datasets(blocks)
    train, val = data["train"], data["validation"]
    _check_separation(train, val)
    counts = {role: {"recordings": len(blocks[role]),
                     "eligible_recordings": len(data[role].series),
                     "windows": len(data[role])} for role in ROLES}
    return (_ordered_content(blocks, packed=packed), _scaler(train.stats), counts), data


def _promote(stage, output):
    # Plain rename may replace an empty directory created during the build.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(stage), -100, os.fsencode(output), 1):
        raise OSError(ctypes.get_errno(), "Cannot publish private pack")


def build(root, output):
    from data.windows import Settings
    from pipeline.native_data import prepare
    from pipeline.native_pack import read_pack, write_pack
    from trainers.native_run import input_digest
    from trainers.verified_validation import _validation_digest

    root, output = Path(root).resolve(strict=True), Path(output)
    _require(root.is_dir() and output.name not in ("", "..") and not os.path.lexists(output))
    output = output.parent.resolve(strict=True) / output.name
    _require(root not in output.parents)
    with TemporaryDirectory(dir=output.parent, prefix=".pack-") as private:
        # Publish a child, keeping the temporary cleanup path distinct.
        stage = Path(private) / "bundle"
        stage.mkdir(mode=0o700)
        archive = stage / "development.npz"
        blocks, split = prepare(root, settings=Settings(seed=42), evaluation=False)
        before, original = _inspect(blocks, packed=False)
        write_pack(blocks, split, archive)
        del blocks, original
        with archive.open("rb") as stream:
            h = sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                h.update(chunk)
            stream.seek(0)
            after, data = _inspect(read_pack(stream, split), packed=True)
        _require(before == after)
        train, val = data["train"], data["validation"]
        receipt = dict(seed=42, split=split, archive_sha256=h.hexdigest(),
                       scaler_sha256=after[1], inputs=input_digest(train, val),
                       validation_digest=_validation_digest(val), counts=after[2],
                       train_windows=len(train), validation_windows=len(val))
        with open(stage / "receipt.json", "x", opener=lambda p, f: os.open(p, f, 0o600)) as f:
            json.dump(receipt, f, sort_keys=True, allow_nan=False)
            f.write("\n")
        _promote(stage, output)
    return receipt


def main():
    # Suppress parser, loader and native-library diagnostics containing paths
    # or source fields. Only fixed status lines leave the private process.
    if sys.argv[1:] in (["--help"], ["-h"]):
        print(__doc__)
        return 0
    os.umask(0o077)
    sys.dont_write_bytecode = True
    status = os.dup(1)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            os.dup2(sink.fileno(), fd)
    try:
        parser = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
        parser.add_argument("--root", required=True)
        parser.add_argument("--output", required=True)
        flags = [arg.partition("=")[0] for arg in sys.argv[1:] if arg.startswith("--")]
        _require(len(flags) == len(set(flags)))
        args = parser.parse_args()
        build(args.root, args.output)
    except BaseException:
        os.write(status, b"Development pack build failed.\n")
        return 1
    os.write(status, b"Private development pack and receipt created.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
