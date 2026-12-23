"""Single GPU technical pilot. CLI generates synthetic data exclusively."""
from dataclasses import asdict, replace
import gc
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from data.clinical import Clinical
from data.recordings import Recording
from data.windows import Series, Settings, TrainingStats, Windows
from trainers.native import Plan, build, evaluate, fit


PLAN = Plan(epochs=100, batch_size=32, learning_rate=1e-5, token_size=256,
            encoder_layers=6, weight_decay=1e-4, seed=42)


def synthetic(cfg=Settings(), count=4096):
    def make(role, n, phase):
        t = np.arange(n + cfg.steps + 24)
        frame = pd.DataFrame(dict(
            timestamp=pd.date_range("2020-01-01", periods=len(t), freq="5min"),
            cbg=130 + 41*np.sin(t/42 + phase) + 25*np.cos(t/91),
            bolus=np.where(t % 72 == 0, 1. + (t // 72) % 5, np.nan),
            carbInput=np.where(t % 72 == 1, 20. + (t // 72) % 45, np.nan)))
        clinical = Clinical("synthetic", "type1", True, "pump", True, age=40., bmi=24.)
        record = Recording("Ohio2018", "generated-" + role, role, Path("unused"), clinical)
        s = Series(record, role, frame, cfg)
        # Every synthetic origin has a full history and all forecast targets.
        s.origins = s.origins[(s.origins >= s.times[cfg.steps]) & (s.origins < s.times[-24])]
        if len(s.origins) != n:
            raise RuntimeError("Incorrect synthetic window count")
        return s

    train = make("train", count, 0.)
    val = make("validation", min(count, 512), 1.)
    stats = TrainingStats([train])
    return Windows([train], stats, augment=True), Windows([val], stats)


def read_state(directory):
    return torch.load(directory / "latest.pt", weights_only=True, map_location="cpu")


def benchmark(train, validation, expected, digest, root, *, device="cuda:0",
              plan=PLAN, block=50, replay=True):
    """Two consecutive blocks. The second is used for steady-state timing."""
    gpu = device == "cuda:0"
    if gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Require exactly one assigned GPU")
        if "4090" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Unexpected GPU")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    print(json.dumps(dict(plan=asdict(plan), settings=asdict(train.cfg), split=digest,
                          train=len(train), validation=len(validation),
                          torch=str(torch.__version__), device=device,
                          gpu=torch.cuda.get_device_name() if gpu else None)), flush=True)
    results = []
    for mode in ("full", "cgm"):
        arm = replace(plan, mode=mode)
        directory = root / mode
        args = dict(digest=digest, expected=expected, device=device, checkpoint_every=block)
        if gpu:
            torch.cuda.empty_cache()
        started = time.perf_counter()
        fit(train, validation, arm, directory, until_update=2*block, **args)
        fit_seconds = time.perf_counter() - started
        state = read_state(directory)
        if state["update"] != 2*block or state["status"] != "paused" or state["history"]:
            raise RuntimeError("Invalid pilot boundary")
        perf = state["performance"][-1]
        warm = state["performance"][0]
        if not math.isfinite(perf["loss"]) or not all(
                torch.isfinite(t).all() for t in state["model"].values()):
            raise RuntimeError("Nonfinite synthetic training")
        model = build(train, arm)
        model.load_state_dict(state["model"])
        model.to(device)
        if gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        report = evaluate(model, validation, plan.batch_size, expected=expected)
        if gpu:
            torch.cuda.synchronize()
        validation_time = time.perf_counter() - start
        if not math.isfinite(report["score"]):
            raise RuntimeError("Nonfinite validation")
        del model, state
        result = dict(mode=mode, fit_seconds=fit_seconds, training=perf,
                      first_block_losses=warm["components"],
                      first_write_s=warm["write_seconds"],
                      timed_batches=block, validation_windows_s=len(validation)/validation_time,
                      checkpoint_bytes=(directory / "latest.pt").stat().st_size,
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if gpu else None)
        if replay:
            # Compare the first resumed update to an uninterrupted reference.
            start = time.perf_counter()
            fit(train, validation, arm, directory, until_update=2*block+1, resume=True, **args)
            result["resume_and_one_step_s"] = time.perf_counter() - start
            resumed = read_state(directory)
            reference_dir = root / (mode + "-reference")
            fit(train, validation, arm, reference_dir, until_update=2*block+1, **args)
            ref = read_state(reference_dir)
            for key in ("draws", "update", "scheduler", "selection"):
                if resumed[key] != ref[key]:
                    raise RuntimeError("Replay mismatch in " + key)
            for key in ("torch", "cuda"):
                if resumed["rng"][key] is not None:
                    torch.testing.assert_close(resumed["rng"][key], ref["rng"][key], atol=0, rtol=0)
            for key in ("model", "optimizer"):
                torch.testing.assert_close(resumed[key], ref[key], atol=1e-6, rtol=1e-5)
            result["replay_max_abs_weight_error"] = max(
                (t.double() - ref["model"][k].double()).abs().max().item()
                for k, t in resumed["model"].items() if t.numel())
            del resumed, ref
        results.append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
        gc.collect()
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="synthetic-pilot-") as tmp:
        benchmark(*synthetic(), {"Ohio"}, "synthetic-v1", Path(tmp))
    print("SYNTHETIC_PILOT_PASS")
