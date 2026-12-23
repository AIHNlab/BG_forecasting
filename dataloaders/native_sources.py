"""One recording at native resolution. No resampling, imputation, or caching."""

import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


_GLUCOBENCH = {f"Glucobench_{name}" for name in
               ("Broll", "Colas", "Hall", "Dubosson", "Weinstock")}
_SIGNALS = ["cbg", "bolus", "carbInput"]


def _ohio(path):
    root = ET.parse(path).getroot()
    rows = []
    for tag, field, signal in (("glucose_level", "value", "cbg"),
                               ("meal", "carbs", "carbInput"),
                               ("bolus", "dose", "bolus")):
        for group in root.iter(tag):
            for event in group:
                attrs = event.attrib
                start = attrs["ts_begin" if tag == "bolus" else "ts"]
                end = attrs["ts_end"] if tag == "bolus" else start
                rows.append({"timestamp": start, "available_at": end, signal: attrs[field]})
    return pd.DataFrame(rows, columns=["timestamp", "available_at", *_SIGNALS])


def _tidepool(path, sap):
    fields = {"time", "type", "value", "units", "normal", "extended", "duration", "carbInput"}
    raw = pd.read_csv(path, low_memory=False, usecols=lambda c: c in fields)
    glucose = raw["type"].eq("cbg")
    insulin = raw["type"].eq("bolus")
    # Native Tidepool glucose is mmol/L unless explicitly labelled mg/dL.
    values = pd.to_numeric(raw.loc[glucose, "value"], errors="raise")
    if "units" in raw:
        units = raw.loc[glucose, "units"].fillna("mmol/L").str.lower()
        if not units.isin(["mmol/l", "mg/dl"]).all():
            raise ValueError("Unknown Tidepool glucose unit")
        values = values.where(units.eq("mg/dl"), values * 18)
    else:
        values = values * 18
    frame = pd.DataFrame({"timestamp": raw["time"], "cbg": values,
                          "bolus": raw["normal"].where(insulin)})
    if sap:
        frame["carbInput"] = raw["carbInput"]

    # Split dual-wave deliveries so the normal component stays at its own time.
    if "extended" in raw:
        mask = insulin & pd.to_numeric(raw["extended"], errors="raise").gt(0)
        if mask.any():
            duration = pd.to_numeric(raw.loc[mask, "duration"], errors="raise")
            if not duration.gt(0).all():
                raise ValueError("Extended bolus requires a positive duration in ms")
            extra = raw.loc[mask, ["time", "extended"]].rename(
                columns={"time": "timestamp", "extended": "bolus"})
            # Add elapsed time only after normalizing all clock offsets together.
            extra["_elapsed"] = pd.to_timedelta(duration, unit="ms")
            frame = pd.concat([frame, extra], ignore_index=True)
    return frame


def _shanghai(path):
    raw = pd.read_excel(path)
    fields = {str(c).strip().lower(): c for c in raw}
    # Two T2DM workbooks omit the unit suffix on every column. Use
    # the Shanghai cohort units for the bare sensor header, never CBG.
    glucose = fields.get("cgm (mg / dl)", fields.get("cgm"))
    if glucose is None:
        raise ValueError("Shanghai requires sensor CGM in mg/dL")
    frame = pd.DataFrame({"timestamp": raw[fields["date"]], "cbg": raw[glucose]})
    for key, col in fields.items():
        if "bolus insulin" in key:
            frame["bolus"] = raw[col]
            break
    return frame


def read_native(dataset: str, path, *, participant_id=None) -> pd.DataFrame:
    """Read a single recording from a path or file-like object.

    Keep coincident events separate. Use available_at (when present) to gate
    history, never timestamp alone. Timezone-aware inputs retain their instants.
    The Tidepool time field uses UTC. A supplied T1DEXI available_at field
    must be complete on rows containing positive measurements or events.
    Select exactly one participant from shared Glucobench tables.
    """
    ohio = dataset in {"Ohio2018", "Ohio2020"}
    if ohio:
        frame = _ohio(path)
    elif dataset in {"Tidepool_SAP100", "Tidepool_HCL150"}:
        frame = _tidepool(path, sap=dataset == "Tidepool_SAP100")
    elif dataset in {"Shanghai_T1DM", "Shanghai_T2DM"}:
        frame = _shanghai(path)
    elif dataset == "T1DEXI":
        required = {"timestamp", *_SIGNALS}
        frame = pd.read_csv(path, usecols=lambda c: c in required or c == "available_at")
        if not required.issubset(frame):
            raise ValueError("Missing T1DEXI measurement column")
    elif dataset == "AI4Food":
        frame = pd.read_csv(path, usecols=["timestamp", "glucose_value_in_mg_dl"])
        frame = frame.rename(columns={"glucose_value_in_mg_dl": "cbg"})
    elif dataset in _GLUCOBENCH:
        frame = path if isinstance(path, pd.DataFrame) else pd.read_csv(
            path, usecols=lambda c: c in {"time", "gl", "id"}, dtype={"id": str})
        if participant_id is not None:
            frame = frame.loc[frame.id == participant_id]
            if frame.empty:
                raise ValueError("Glucobench participant missing")
        if "id" in frame and frame["id"].nunique(dropna=False) > 1:
            raise ValueError("Split Glucobench by id before reading one recording")
        frame = frame[["time", "gl"]].rename(columns={"time": "timestamp", "gl": "cbg"})
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    for signal in _SIGNALS:
        values = pd.to_numeric(frame.get(signal, pd.Series(index=frame.index, dtype=float)),
                               errors="coerce")
        frame[signal] = values.where(values.gt(0) & np.isfinite(values))
    frame = frame.dropna(subset=_SIGNALS, how="all").copy()
    columns = ["timestamp", *_SIGNALS]
    for key in ("timestamp", "available_at"):
        if key in frame:
            times = pd.to_datetime(frame[key], format="mixed", dayfirst=ohio,
                                   utc=dataset.startswith("Tidepool_"))
            if times.dtype == object:  # mixed UTC offsets across a DST boundary
                times = pd.to_datetime(frame[key], format="mixed", utc=True)
            if times.isna().any():
                raise ValueError(f"Missing {key} for a native measurement or event")
            frame[key] = times
    if "_elapsed" in frame:
        frame["available_at"] = frame["timestamp"] + frame["_elapsed"].fillna(pd.Timedelta(0))
    if "available_at" in frame:
        frame["available_at"] = frame["available_at"].clip(lower=frame["timestamp"])
        columns.append("available_at")
    return frame[columns].sort_values("timestamp", kind="stable", ignore_index=True)
