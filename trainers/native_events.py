"""CPU event evaluation for ONE recording, ONE direction and ONE threshold.

evaluate_events(times_ns, glucose, scores, *, direction, threshold,
                cadence_minutes=5, sensitivity=False, strict=False) -> EventResult

Inputs are aligned 1-D arrays: strictly increasing integer nanoseconds, measured
mg/dL, and causal scores in [0,1] (NaN where no forecast was available).
Callers define the issue-time risk set. For advance warnings, supply NaN
at readings already below 70 for low scores or above 180 for high scores.
Equality stays eligible. This mask must depend only on the present or past.
Do not pass resampled readings, logits, or concatenate visits. Each consecutive pair
must be within two minutes (inclusive) of the nominal native interval.
Use strict=True for exact cadence. No rounding, interpolation or sample reuse.
Missing/nonpositive glucose and out-of-tolerance gaps break runs.
No timezone, date, ID, trainer, threshold selection or calibration is involved.

A segment starting abnormal is left-censored until sustained recovery. A normal
first reading starts at risk. Onset/recovery refer to the FIRST reading in a
confirmed run. Recovery None means right-censored. Issuance excludes confirmed
active events and starts again at recovery confirmation. Pending abnormalities
do not retroactively suppress alarms. Refractory time persists across gaps.

Scoring requires a continuous segment through the first reading at or after
60 elapsed minutes plus n-1 further readings, even for an early hit. A new
event is evaluable with at least one such at-risk forecast in the preceding
hour. Each exposed opportunity contributes the elapsed interval to the next
reading, including refractory slots. Sparse forecasts therefore change both
exposure and event ascertainment.
The earliest unused warning can match an onset even if a previous onset
intervened. This chronological assignment can credit a reminder sent
before an earlier episode to a later episode within the same hour.
Pool counts and exposure across visits before computing pooled rates.
"""
from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np


MINUTE = 60_000_000_000


@dataclass(frozen=True)
class EventResult:
    """All positions are input row indices. Matches are (issue, onset) pairs."""
    episodes: tuple
    issued: tuple
    scored: tuple
    eligible_onsets: tuple
    matches: tuple
    lead_minutes: tuple
    segments: int
    left_censored: int
    opportunities: int
    suppressed: int
    exposed_slots: int
    cadence_minutes: int
    exposure_ns: int
    # Preserve scoring equality across policies. Pairing checks this separately.
    reference_digest: str = field(default="", repr=False, compare=False)

    # Keep the scorer's original immutable tuples by reference. This makes
    # accidental dataclass edits detectable without hashing every cutoff in
    # the validation sweep or retaining the source time series.
    _receipt: tuple = field(default=(), repr=False, compare=False)
    _outer_digest: str = field(default="", repr=False, compare=False)

    @classmethod
    def _scored(cls, *values, reference_digest):
        return cls(*values, reference_digest=reference_digest,
                   _receipt=(*values, reference_digest))

    def _check_scored(self):
        fields = (self.episodes, self.issued, self.scored, self.eligible_onsets,
                  self.matches, self.lead_minutes, self.segments, self.left_censored,
                  self.opportunities, self.suppressed, self.exposed_slots,
                  self.cadence_minutes, self.exposure_ns, self.reference_digest)
        if (not self.reference_digest or type(self._receipt) is not tuple
                or len(fields) != len(self._receipt)
                or any(a is not b and (type(a) is not type(b) or repr(a) != repr(b))
                       for a, b in zip(fields, self._receipt))):
            raise ValueError("Changed alarm result or reference")

    def summary(self):
        hits = len(self.matches)
        alarms, events = len(self.scored), len(self.eligible_onsets)
        minutes = self.exposure_ns / MINUTE
        return dict(segments=self.segments, left_censored=self.left_censored,
                    confirmed_onsets=len(self.episodes), eligible_onsets=events,
                    censored_onsets=len(self.episodes) - events,
                    unrecovered=sum(end is None for _, end in self.episodes),
                    opportunities=self.opportunities, exposed_slots=self.exposed_slots,
                    censored_slots=self.opportunities - self.exposed_slots,
                    exposure_minutes=minutes, refractory_suppressed=self.suppressed,
                    issued=len(self.issued), scored_alarms=alarms,
                    censored_alarms=len(self.issued) - alarms, matched=hits,
                    missed=events - hits, false_alarms=alarms - hits,
                    sensitivity=hits / events if events else None,
                    precision=hits / alarms if alarms else None,
                    false_per_day=(alarms - hits) * 1440 / minutes if minutes else None)


def _reference_digest(t, y, measured, available, direction, cadence, sensitivity, strict):
    """Bind paired evaluations to the same reference, independent of scores and cutoff."""
    digest = sha256(b"native-events-v1\0")
    digest.update(direction.encode("ascii"))
    digest.update(bytes((cadence, sensitivity, strict)))
    digest.update(len(t).to_bytes(8, "little"))
    # Fixed-width, little-endian vectors in row order. Canonicalize NaN payloads.
    digest.update(np.ascontiguousarray(t, dtype="<i8"))
    digest.update(np.ascontiguousarray(measured, dtype="u1"))
    digest.update(np.ascontiguousarray(np.where(np.isnan(y), np.nan, y), dtype="<f8"))
    digest.update(np.ascontiguousarray(available, dtype="u1"))
    return digest.hexdigest()


def _segments(times, measured, step, tolerance):
    indices = np.flatnonzero(measured)
    if len(indices):
        delta = np.diff(times[indices])
        cuts = np.flatnonzero((np.diff(indices) != 1) |
                              (delta < step - tolerance) | (delta > step + tolerance))
        for group in np.split(indices, cuts + 1):
            yield int(group[0]), int(group[-1]) + 1


def evaluate_events(times_ns, glucose, scores, *, direction, threshold,
                    cadence_minutes=5, sensitivity=False, strict=False):
    """Use 'low' (<70) or 'high' (>180). Issue on score >= threshold.

    Five-minute runs require 3 readings (4 in the sensitivity analysis);
    15-minute runs always require 2. The same rule applies to recovery.
    The earliest unmatched alarm gets the earliest unmatched onset in
    (issue, issue + 60 min]. Duplicate unmatched alarms count as false.
    """
    t = np.asarray(times_ns)
    y, p = np.asarray(glucose, dtype=float), np.asarray(scores, dtype=float)
    if (t.ndim != 1 or t.shape != y.shape or t.shape != p.shape or
            (t.size and t.dtype.kind != "i") or np.any(t[1:] <= t[:-1])):
        raise ValueError("Expected aligned vectors and increasing signed integer nanoseconds")
    t = t.astype(np.int64, copy=False)
    if (direction not in ("low", "high") or cadence_minutes not in (5, 15)
            or not isinstance(sensitivity, bool) or not isinstance(strict, bool)
            or not 0 <= threshold <= 1
            or np.any((p < 0) | (p > 1))):
        raise ValueError("Invalid direction, cadence, sensitivity, strict flag, probability or threshold")
    cadence_minutes = int(cadence_minutes)
    n = 2 if cadence_minutes == 15 else (4 if sensitivity else 3)
    tolerance = 0 if strict else 2 * MINUTE
    abnormal = y < 70 if direction == "low" else y > 180
    available = np.isfinite(p)
    measured = np.isfinite(y) & (y > 0)
    reference = _reference_digest(t, y, measured, available, direction, cadence_minutes,
                                  sensitivity, strict)
    trigger = p >= threshold
    episodes, issued, scored, eligible, matches, leads = [], [], [], [], [], []
    segments = left = opportunities = suppressed = exposed = 0
    exposure_ns = 0
    at_risk = np.zeros(len(t), dtype=bool)
    last_issue = None
    for first, stop in _segments(t, measured, cadence_minutes * MINUTE, tolerance):
        segments += 1
        active = bool(abnormal[first])
        left += int(active)
        streak = 0
        onset = None
        first_episode = len(episodes)
        cursor = len(scored)  # no matching across segment boundaries
        # The last n-1 samples are reserved for confirming a late onset.
        # This bound affects scoring only, never the refractory clock.
        cutoff = int(t[stop - n]) - 60 * MINUTE if stop - first >= n else None
        for i in range(first, stop):
            streak = streak + 1 if abnormal[i] != active else 0
            if streak == n:
                active = not active
                streak = 0
                start = i - n + 1
                if active:
                    onset = start
                elif onset is not None:
                    episodes.append((onset, start))
                    onset = None
            if active or not available[i]:
                continue
            opportunities += 1
            # Only the causal state and wall-clock refractory govern issue.
            fire = bool(trigger[i])
            if fire and last_issue is not None and int(t[i]) - last_issue < 30 * MINUTE:
                suppressed += 1
                fire = False
            if fire:
                issued.append(i)
                last_issue = int(t[i])
            if cutoff is not None and int(t[i]) <= cutoff:
                exposure_ns += int(t[i + 1]) - int(t[i])
                exposed += 1
                at_risk[i] = True
                if fire:
                    scored.append(i)
        if onset is not None:
            episodes.append((onset, None))

        # Match within this segment; a pending onset can coincide with an
        # issue, so eligibility must use strictly earlier opportunities.
        lo = first
        for start, _ in episodes[first_episode:]:
            while int(t[start]) - int(t[lo]) > 60 * MINUTE:
                lo += 1
            if not at_risk[lo:start].any():
                continue
            eligible.append(start)
            while cursor < len(scored) and scored[cursor] < lo:
                cursor += 1
            if cursor < len(scored) and scored[cursor] < start:
                matches.append((scored[cursor], start))
                leads.append((int(t[start]) - int(t[scored[cursor]])) / MINUTE)
                cursor += 1
    return EventResult._scored(
        tuple(episodes), tuple(issued), tuple(scored), tuple(eligible), tuple(matches),
        tuple(leads), segments, left, opportunities, suppressed, exposed, cadence_minutes,
        exposure_ns, reference_digest=reference)
