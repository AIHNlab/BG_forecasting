"""An actual toy fit through the post-freeze point reader. No real data."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from pipeline.native_data import DEVELOPMENT, datasets
from pipeline.native_pack import read_pack
from trainers.frozen_outer_points import predict_frozen_points
from trainers.native import fit
from test_frozen_outer_points import SMALL, fixture, pin


class ClosedRunTests(unittest.TestCase):
    def check_run(self, epochs, patience, status):
        # A deliberately unreachable improvement threshold makes the second
        # completed cycle stale. At the cap, early_stop takes precedence.
        plan = replace(SMALL, epochs=epochs, batches_per_epoch=2, lr_interval=1,
                       patience=patience, min_delta=1e6, batch_size=8)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, val, rows, kw = fixture(root, plan=plan)
            data = datasets(read_pack(root / "generated.npz", kw["split"]))
            path = root / "actual"
            with patch("trainers.native._package_identity", return_value=kw["package_sha256"]):
                fit(data["train"], data["validation"], plan, path,
                    digest=kw["split"], expected=DEVELOPMENT)
            latest = path / "latest.pt"
            state = torch.load(latest, map_location="cpu", weights_only=True)
            self.assertEqual(state["status"], status)
            self.assertEqual(state["update"], 4)
            kw.update(update=4, best_update=state["best"]["update"],
                      latest_sha256=pin(latest), best_sha256=pin(path / "best.pt"))
            out = predict_frozen_points(path, val, rows, **kw)
            out.reverify(out.prediction_sha256)
            # Even knowing the new file hash, a mismatched stop reason or
            # optimizer steps after a valid stop cannot pass selection replay.
            for reason in {"complete", "paused", "early_stop", "checkpoint"} - {status}:
                torch.save(dict(state, status=reason), latest)
                with self.subTest(wrong_reason=reason), self.assertRaisesRegex(
                        ValueError, "segment boundary"):
                    predict_frozen_points(path, val, rows, **dict(kw, latest_sha256=pin(latest)))
            if epochs == 3:
                state.update(update=5, draws=5 * plan.batch_size)
                state["performance"][-1]["update"] = 5
                torch.save(state, latest)
                with self.assertRaisesRegex(ValueError, "after early stop"):
                    predict_frozen_points(path, val, rows, **dict(kw, update=5,
                                          latest_sha256=pin(latest)))

    def test_early(self):
        self.check_run(3, 1, "early_stop")

    def test_completed(self):
        self.check_run(2, None, "complete")

    def test_stopped_at_cap(self):
        self.check_run(2, 1, "early_stop")
