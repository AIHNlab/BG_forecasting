from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from trainers.native import _package_identity


class TestSourceBinding(TestCase):
    def test_packaged_identity_changes_with_manifest(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            filename = base / "source" / "trainers" / "native.py"
            with patch("trainers.native.__file__", str(filename)):
                self.assertIsNone(_package_identity())
                manifest = base / "SHA256SUMS"
                manifest.write_bytes(b"manifest one")
                value = _package_identity()
                self.assertEqual(value, sha256(b"manifest one").hexdigest())
                manifest.write_bytes(b"manifest two")
                self.assertNotEqual(value, _package_identity())

    def test_progress_overwrites_only_on_finite_aggregate(self):
        import json
        from trainers.native import _publish_progress
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            kw = dict(mode="full", update=3, status="paused", best_update=0)
            _publish_progress(path, identity=None, history=[], **kw)
            self.assertFalse((path / "progress.json").exists())
            _publish_progress(path, identity="a"*64, history=[], **kw)
            with self.assertRaises(ValueError):
                _publish_progress(path, identity="a"*64, history=[{"score": float("nan")}], **kw)
            saved = json.loads((path / "progress.json").read_text())
            self.assertEqual(saved["update"], 3)
            self.assertIsNone(saved["validation"])
