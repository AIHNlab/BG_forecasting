"""Generated table and empty XML placeholders. No actual paper or legacy data."""
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data.recordings import inventory


class OhioPaperTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pdf = self.root / "mock.pdf"
        self.content = b"synthetic paper"
        self.pdf.write_bytes(self.content)
        self.lines = []
        self.files = {}
        self.names = ["Ohio2018", "Ohio2020"]
        for dataset, folder in zip(self.names, ("Ohio_XML", "Ohio2020_XML")):
            for i in range(6):
                key = f"{len(self.lines):03d}"
                fields = "female 20–29" if i % 2 else "male 30-39"
                device = "Empatica" if i % 2 else "Basis"
                self.lines.append(f"{key}  {fields}  000G {device} {dataset[-4:]}")
                for period in ("training", "testing"):
                    base = self.root / "Ohio Data" / folder / ("OhioT1DM-" + period)
                    base.mkdir(parents=True, exist_ok=True)
                    path = base / f"{key}-ws-{period}.xml"
                    path.touch()
                    self.files.setdefault((dataset, period), []).append(path)
        self.start(patch.dict(os.environ, OHIO_METADATA_PDF=str(self.pdf)))
        self.start(patch("data.recordings._OHIO_PDF_SHA256", hashlib.sha256(self.content).hexdigest()))
        self.run_pdf = self.start(patch("data.recordings.subprocess.run"))
        self.run_pdf.return_value.stdout = "\n".join(self.lines).encode()

    def start(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def read(self):
        return inventory(self.root, self.names)

    def test_contract_and_baselines(self):
        records = list(self.read().values())
        self.assertEqual(len(records), 24)
        for i, record in enumerate(records):
            self.assertEqual(record.clinical.age, 24.5 if i % 2 else 34.5)
            self.assertEqual(record.clinical.sex, "female" if i % 2 else "male")
            self.assertEqual(record.clinical.bmi, -1)
            self.assertEqual(record.clinical.diagnosis, "type1")
            self.assertEqual(record.clinical.delivery, "pump")
        self.run_pdf.assert_called_once()
        args, kwargs = self.run_pdf.call_args
        self.assertEqual(args[0], ["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"])
        self.assertEqual(kwargs["input"], self.content)
        self.assertEqual(kwargs["env"]["LC_ALL"], "C")
        self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
        self.assertTrue(kwargs["check"])
        self.assertTrue(0 < kwargs["timeout"] <= 30)

    def test_fail_before_extraction(self):
        self.pdf.write_bytes(b"changed")
        for value in ("", "relative.pdf", str(self.root), str(self.pdf), str(self.root / "missing")):
            with patch.dict(os.environ, OHIO_METADATA_PDF=value), self.assertRaises(ValueError):
                self.read()
        self.run_pdf.assert_not_called()

    def test_extraction_errors(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("mock", 1),
                      subprocess.CalledProcessError(1, "mock")):
            self.run_pdf.side_effect = error
            with self.assertRaises(ValueError):
                self.read()
        self.run_pdf.side_effect = None
        self.run_pdf.return_value.stdout = b"\xff"
        with self.assertRaises(ValueError):
            self.read()

    def test_invalid_table_even_for_unrequested_year(self):
        lines = self.lines
        for last in ("", lines[-1] + "\n" + lines[-1], lines[-1].replace("female", "unknown"),
                     lines[-1].replace("20–29", "29–20"), lines[-1].replace("2020", "2018"),
                     lines[0].replace("2018", "2020")):
            self.run_pdf.return_value.stdout = "\n".join(lines[:-1] + [last]).encode()
            with self.assertRaises(ValueError):
                inventory(self.root, self.names[:1])

    def test_exact_join(self):
        for paths in self.files.values():
            path = paths[0]
            path.unlink()
            with self.assertRaises(ValueError):
                self.read()
            path.touch()
            for name in ("extra.xml", path.stem.split("-")[0] + ".xml", "extra-" + path.name):
                extra = path.with_name(name)
                extra.touch()
                with self.assertRaises(ValueError):
                    self.read()
                extra.unlink()

    def test_legacy_fallback_only_when_unset(self):
        del os.environ["OHIO_METADATA_PDF"]
        rows = {line.split()[0]: {} for line in self.lines}
        with patch("data.recordings._legacy_ohio", return_value=rows) as legacy:
            self.assertEqual(len(self.read()), 24)
            self.assertEqual(legacy.call_count, 2)
        self.run_pdf.assert_not_called()
