"""Source inventory before any split, resampling, normalization or caching."""
from dataclasses import dataclass
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
import pandas as pd

from data.clinical import Clinical, baseline


@dataclass(frozen=True)
class Recording:
    dataset: str
    person: str
    visit: str
    path: Path
    clinical: Clinical

    @property
    def participant_key(self):
        return self.dataset, self.person

    @property
    def key(self):
        return self.dataset, self.person, self.visit

    @property
    def cadence(self):
        return 15 if self.dataset.startswith("Shanghai_") or self.dataset == "AI4Food" else 5

    def inputs(self, partition, origin, *, steps, hidden=(), jitter_seconds=0):
        """Use only a time slice of this recording within one partition."""
        from data.history import history
        return (history(partition, origin, cadence=self.cadence, steps=steps,
                        hidden=hidden, jitter_seconds=jitter_seconds),
                self.clinical.tokens(origin))

    def read(self):
        from dataloaders.native_sources import read_native
        if self.dataset.startswith("Glucobench_"):
            return read_native(self.dataset, self.path, participant_id=self.person)
        return read_native(self.dataset, self.path)


def _indexed(frame, key):
    if frame[key].isna().any() or frame[key].astype(str).duplicated().any():
        raise ValueError("Missing or duplicate metadata key")
    return frame.assign(**{key: frame[key].astype(str)}).set_index(key).to_dict("index")


def _tidepool(root, dataset):
    group = dataset.split("_")[1]
    for period in ("train", "test"):
        folder = root / "Tidepool Data" / f"Tidepool-JDRF-{group}-{period}"
        summaries = sorted(folder.glob(f"**/{group}-{period}*-metadata-summary.csv"))
        if not summaries:
            raise FileNotFoundError("Missing Tidepool metadata")
        rows = _indexed(pd.concat([pd.read_csv(f) for f in summaries]), "file_name")
        paths = sorted(folder.glob(f"**/{period}-data/*.csv"))
        if not paths or set(rows) != {p.name for p in paths}:
            raise ValueError("Tidepool files and metadata do not match")
        for path in paths:
            if not path.stem.startswith(period + "_"):
                raise ValueError("Unexpected Tidepool filename")
            person = path.stem.removeprefix(period + "_")
            yield Recording(dataset, person, period, path, baseline(dataset, rows[path.name]))


_GLUCOBENCH = {
    "Broll": ("iglu", []),
    "Colas": ("colas", ["age", "gender", "BMI"]),
    "Dubosson": ("dubosson", []),
    "Hall": ("hall", ["Age", "BMI"]),
    "Weinstock": ("weinstock", ["Weight", "Height", "Gender", "InsDeliveryMethod"]),
}


def _dubosson_exclusions(ids):
    """Recover the fixed release membership, not a clinical eligibility rule.

    Count source rows before cleaning, including conflicts and duplicates.
    The exact prepared source and resulting split must be pinned separately.
    """
    counts = ids.value_counts(sort=False, dropna=False)
    if len(counts) != 9:
        raise ValueError("Unexpected Dubosson participant count")
    numeric = set()
    for key in counts.index:
        if not isinstance(key, str) or not re.fullmatch(r"[0-9]+(?:\.0+)?", key):
            raise ValueError("Invalid Dubosson key")
        value = int(key.partition(".")[0])
        if value <= 0 or value in numeric:
            raise ValueError("Invalid or aliased Dubosson key")
        numeric.add(value)
    ordered = counts.sort_values()
    if ordered.iloc[1] == ordered.iloc[2]:
        raise ValueError("Ambiguous Dubosson release membership")
    return frozenset(ordered.index[:2])


def _glucobench(root, dataset):
    source, fields = _GLUCOBENCH[dataset.split("_")[1]]
    path = root / "Glucobench" / (source + ".csv")
    frame = pd.read_csv(path, usecols=["id", *fields], dtype={"id": str})
    if frame.id.isna().any():
        raise ValueError("Missing participant key")
    # Validate stability instead of choosing the first value across visits.
    excluded = _dubosson_exclusions(frame.id) if dataset == "Glucobench_Dubosson" else ()
    for person, rows in frame.groupby("id"):
        if person in excluded:
            continue
        if (rows[fields].nunique(dropna=False) > 1).any():
            raise ValueError(f"{dataset} requires visit-specific metadata")
        yield Recording(dataset, person, "source", path, baseline(dataset, rows.iloc[0]))


_OHIO_PDF_SHA256 = "4c966cd6a9fddb8ce650bb94c21842e1136fc969914d92f5ac6337a5e1df028a"
_OHIO_ROW = re.compile(
    r"\b(\d{3})\s+(male|female)\s+(\d{2})[–-](\d{2})\s+\d{3}G\s+"
    r"(?:Empatica|Basis)\s+(2018|2020)\b", re.ASCII)


def _legacy_ohio(folder, dataset):
    # Keep the existing dataset lookup when no metadata file is configured.
    from dataloaders.dataloader_ohio import DataloaderOhio
    loader = DataloaderOhio(str(folder))
    return loader._get_2018_dict() if dataset == "Ohio2018" else loader._get_2020_dict()


def _ohio_table(path):
    path = Path(path)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("OHIO_METADATA_PDF must name an absolute regular file")
    try:
        pdf = path.read_bytes()
    except OSError:
        raise ValueError("Cannot read Ohio paper") from None
    if hashlib.sha256(pdf).hexdigest() != _OHIO_PDF_SHA256:
        raise ValueError("Unexpected Ohio paper SHA256")
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"], input=pdf,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15,
            check=True, env={**os.environ, "LC_ALL": "C", "LANG": "C"})
        text = result.stdout.decode("utf-8")
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise ValueError("Ohio paper extraction failed") from None
    table = {"Ohio2018": {}, "Ohio2020": {}}
    seen = set()
    for person, sex, lower, upper, year in _OHIO_ROW.findall(text):
        if person in seen or not 0 < int(lower) <= int(upper):
            raise ValueError("Invalid or duplicate Ohio table row")
        seen.add(person)
        table["Ohio" + year][person] = dict(
            biological_sex=sex, age=(int(lower) + int(upper)) / 2, bmi=None)
    if any(len(rows) != 6 for rows in table.values()):
        raise ValueError("Incomplete or unexpected Ohio table")
    return table


def _ohio(folder, dataset, table):
    rows = _legacy_ohio(folder, dataset) if table is None else table[dataset]
    for period in ("training", "testing"):
        seen = set()
        suffix = "-ws-" + period
        for path in sorted((folder / f"OhioT1DM-{period}").glob("*.xml")):
            person = path.stem.removesuffix(suffix)
            if table is not None and (not path.stem.endswith(suffix) or not path.is_file()
                                      or person not in rows or person in seen):
                raise ValueError("Invalid Ohio recording or table match")
            seen.add(person)
            yield Recording(dataset, person, period, path, baseline(dataset, rows[person]))
        if table is not None and seen != set(rows):
            raise ValueError("Ohio table and source period do not match")


def _individual(root, dataset):
    if dataset == "T1DEXI":
        folder = root / "T1DEXI"
        rows = json.loads((folder / "metadata_t1dexi.json").read_text())
        paths = (folder / "TIDEXI_processed").glob("*.csv")
    elif dataset in ("Shanghai_T1DM", "Shanghai_T2DM"):
        folder = root / "Shanghai"
        summary = pd.read_excel(folder / (dataset + "_Summary.xlsx"), sheet_name=dataset[-4:])
        rows = _indexed(summary, "Patient Number")
        paths = (folder / dataset).glob("*.xls*")
    elif dataset == "AI4Food":
        folder = root / "AI4FoodDB"
        rows = _indexed(pd.read_csv(folder / "participant_information.csv"), "id")
        paths = (folder / "DS4_Biomarkers/glucose_levels").glob("*.csv")
    else:
        raise ValueError("Unknown dataset")
    for path in sorted(paths):
        if path.name.startswith("~$"):
            continue
        key = path.stem.removesuffix("_glucose_levels") if dataset == "AI4Food" else path.stem
        person = key if dataset == "AI4Food" else key.split("_")[0]
        if key not in rows:
            raise ValueError(f"{dataset} recording lacks a unique baseline match")
        yield Recording(dataset, person, key, path, baseline(dataset, rows[key]))


def inventory(root, datasets):
    """Return namespaced records. The source period is not a split assignment."""
    records = {}
    pdf = os.environ.get("OHIO_METADATA_PDF")
    table = None
    for dataset in datasets:
        if dataset in ("Tidepool_HCL150", "Tidepool_SAP100"):
            source = _tidepool(Path(root), dataset)
        elif dataset.startswith("Glucobench_"):
            source = _glucobench(Path(root), dataset)
        elif dataset in ("Ohio2018", "Ohio2020"):
            if pdf is not None and table is None:
                table = _ohio_table(pdf)
            folder = "Ohio_XML" if dataset == "Ohio2018" else "Ohio2020_XML"
            source = _ohio(Path(root) / "Ohio Data" / folder, dataset, table)
        else:
            source = _individual(Path(root), dataset)
        before = len(records)
        for record in source:
            if not record.person.strip() or record.key in records:
                raise ValueError("Empty or duplicate recording key")
            records[record.key] = record
        if before == len(records):
            raise ValueError(f"No recordings in {dataset}")
    return records
