from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from trainers.native_pilot import benchmark, synthetic, PLAN
from data.windows import Settings


class PilotTests(unittest.TestCase):
    def test_generated_pilot_and_resume(self):
        train, val = synthetic(Settings(steps=48), count=32)
        plan = replace(PLAN, batch_size=4, token_size=16, encoder_layers=1)
        with tempfile.TemporaryDirectory() as tmp:
            results = benchmark(train, val, {"Ohio"}, "test", Path(tmp),
                                device="cpu", plan=plan, block=2)
        self.assertEqual([r["mode"] for r in results], ["full", "cgm"])
        for result in results:
            self.assertEqual(result["replay_max_abs_weight_error"], 0)
            self.assertGreater(result["validation_windows_s"], 0)

    def test_no_cpu_fallback(self):
        with patch("torch.cuda.is_available", return_value=False), self.assertRaises(RuntimeError):
            benchmark(None, None, set(), "test", Path("unused"))
