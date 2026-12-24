"""Optional adapter for the externally supplied De Bois CG-EGA implementation.

Run in an isolated trusted environment with an unmodified archive of cg_ega at
https://github.com/dotXem/CG-EGA/tree/d4a88987c1292e9b0b23d8d799be3e24f3070642
on PYTHONPATH, with MPLBACKEND=Agg. No dependency code is distributed here.
This is descriptive forecast evaluation against sensor observations only.
"""
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_NAMES = ("cg_ega", "p_ega", "r_ega", "tools/derivatives", "tools/filters", "tools/misc")
_MANIFEST = "004b699545ad489b346a0e3d917c2f0d469efc0bf185c6757ba996652ed93494"
LABELS = ("AP", "BE", "EP", "ambiguous", "nonpositive")
RANGES = ("le70", "gt70_le180", "gt180")


def _require(ok):
    if not ok:
        raise ValueError("Unexpected continuous glucose error-grid input or backend")


def _backend():
    """Drift check for a trusted source tree, not an import sandbox."""
    spec = find_spec("cg_ega")
    _require(spec is not None and spec.origin is None)
    roots = {Path(path).resolve() for path in spec.submodule_search_locations}
    _require(len(roots) == 1)
    root = roots.pop()
    files = {name: root / (name + ".py") for name in _NAMES}
    _require(set(root.rglob("*.py")) == set(files.values()))
    manifest = "".join(f"{sha256(path.read_bytes()).hexdigest()}  cg_ega/{name}.py\n"
                       for name, path in files.items())
    _require(sha256(manifest.encode()).hexdigest() == _MANIFEST)
    from cg_ega.cg_ega import CG_EGA
    from cg_ega.tools import filters
    for name, path in files.items():
        if name != "tools/derivatives":
            _require(Path(sys.modules["cg_ega." + name.replace("/", ".")].__file__).resolve()
                     == path.resolve())
    # Align the region-specific point columns used by CG_EGA.full(). Use
    # the dependency's published cell assignments. No boundary rounding.
    table = np.full((3, 8, 5), -1, np.int8)
    for region, (suffix, columns) in enumerate((("hypo", [0, 3, 4]), ("eu", [0, 1, 2]),
                                                 ("hyper", [0, 1, 2, 3, 4]))):
        masks = np.array([getattr(filters, f"filter_{name}_{suffix}") for name in LABELS[:3]])
        _require(masks.shape == (3, 8, len(columns)) and np.isin(masks, (0, 1)).all()
                 and np.all(masks.sum(axis=0) == 1))
        table[region][:, columns] = masks.argmax(axis=0)
    table.flags.writeable = False
    return CG_EGA, table


def _resolve(regions, points, rates, table, raw):
    """Collapse identical memberships, distinguish conflicting ones."""
    n = len(regions)
    _require(points.shape == (n, 5) and rates.shape == (n, 8)
             and points.dtype == rates.dtype == np.dtype(bool))
    rows, rate, point = np.nonzero(rates[:, :, None] & points[:, None, :])
    codes = table[regions[rows], rate, point]
    ok = codes >= 0  # Region-specific point columns only.
    rows, codes = rows[ok], codes[ok]
    _require(np.all(np.bincount(rows, minlength=n) > 0))
    original = np.bincount(regions[rows]*3 + codes, minlength=9)
    _require(np.array_equal(original, raw))
    low, high = np.full(n, 3, np.int8), np.full(n, -1, np.int8)
    np.minimum.at(low, rows, codes)
    np.maximum.at(high, rows, codes)
    # Distinguish B/D boundary overlap even if both map to the same category.
    return np.where(low == high, low, 3), np.bincount(rows, minlength=n) > 1


def _counts(batch, backend):
    """Return range x label counts and a separate overlapping-cell audit."""
    actual = np.asarray(batch.actual, dtype=np.float64)
    pred = np.asarray(batch.forecast, dtype=np.float64)
    n = len(actual)
    cadence = batch.cadence_minutes
    _require(cadence in (5, 15) and actual.shape == pred.shape == (n, 2)
             and np.isfinite(actual).all() and (actual > 0).all() and np.isfinite(pred).all())
    regions = np.searchsorted([70., 180.], actual[:, 1], side="left")
    labels = np.full(n, 4, np.int8)
    multiple = np.zeros(n, bool)
    keep = (pred > 0).all(axis=1)
    if keep.any():
        grid, table = backend
        a, p = actual[keep], pred[keep]
        # Each pair has its own predecessor. The NaN separator invalidates
        # both the separator and the following pair's first derivative.
        rows = np.full((len(a), 3, 2), np.nan)
        rows[:, :2, 0], rows[:, :2, 1] = a, p
        frame = pd.DataFrame(rows.reshape(-1, 2), columns=["y_true", "y_pred"])
        g = grid(frame, cadence)
        calculated = g.results.dropna().to_numpy()
        expected = np.column_stack([a[:, 1], p[:, 1], np.diff(a) / cadence, np.diff(p) / cadence])
        _require(np.array_equal(calculated, expected))
        labels[keep], multiple[keep] = _resolve(
            regions[keep], g.p_ega, g.r_ega, table, g.simplified(count=True))
    counts = np.bincount(regions*5 + labels, minlength=15).reshape(3, 5)
    _require(counts.sum() == n)
    return counts, np.bincount(regions[multiple], minlength=3)
