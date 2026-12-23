"""Baseline metadata. Use only verified enrollment or recording-start fields."""
from dataclasses import dataclass
import math
import pandas as pd


def number(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return -1.
    return x if math.isfinite(x) and x > 0 else -1.


@dataclass(frozen=True)
class Clinical:
    source: str
    diagnosis: str = "unknown_diagnosis_type"
    insulin: bool | None = None
    delivery: str | None = None
    automated: bool | None = None
    sex: str = "unknown_biological_sex"
    age: float = -1.
    bmi: float = -1.
    available_at: pd.Timestamp | None = None  # None means verified baseline

    def treatment(self):
        if self.delivery not in (None, "pump", "injections"):
            raise ValueError("Invalid delivery method")
        if self.automated is not None and self.delivery != "pump":
            raise ValueError("Automation requires a pump")
        if self.delivery and self.insulin is not True:
            raise ValueError("Delivery conflicts with insulin use")
        if self.insulin is None:
            return "unknown_insulin_treatment"
        if not self.insulin:
            return "no_insulin"
        if self.delivery is None:
            return "insulin_unspecified"
        if self.delivery == "injections":
            return "injections"
        return {None: "pump_unspecified", True: "hybrid_closed_loop",
                False: "open_loop"}[self.automated]

    def tokens(self, origin):
        if pd.isna(origin):
            raise ValueError("Missing forecast origin")
        if self.available_at is not None and (
                pd.isna(self.available_at) or self.available_at > pd.Timestamp(origin)):
            return Clinical("unavailable").tokens(origin)
        return dict(diagnosis_type=self.diagnosis, biological_sex=self.sex,
                    insulin_treatment=self.treatment(), age=self.age, bmi=self.bmi)


def baseline(dataset, row):
    """Allowlist per source. Do not pass cached diagnoses or device codes through."""
    age, bmi = number(row.get("age")), number(row.get("bmi"))
    sex = row.get("biological_sex")
    diagnosis, insulin, delivery, automated = "unknown_diagnosis_type", None, None, None
    if dataset.startswith("Ohio"):
        diagnosis, insulin, delivery = "type1", True, "pump"
    elif dataset.startswith("Tidepool_"):
        age, bmi, sex = number(row.get("ageStart")), -1., row.get("biologicalSex")
        if row.get("diagnosisType") in ("type1", "type2"):
            diagnosis = row["diagnosisType"]
        insulin, delivery = True, "pump"
        # Preserve mode uncertainty until confirmed for the recording.
    elif dataset == "T1DEXI":
        diagnosis, insulin = "type1", True
    elif dataset.startswith("Shanghai_"):
        diagnosis = {"Shanghai_T1DM": "type1", "Shanghai_T2DM": "type2"}[dataset]
        sex = {1: "female", 2: "male"}.get(row.get("Gender (Female=1, Male=2)"))
        age, bmi = number(row.get("Age (years)")), number(row.get("BMI (kg/m2)"))
    elif dataset == "AI4Food":
        sex = row.get("sex")
        w, h = number(row.get("usual_weight_kg")), number(row.get("height_cm"))
        bmi = w / (h / 100)**2 if min(w, h) > 0 else -1.
    elif dataset == "Glucobench_Broll":
        diagnosis, insulin = "type2", False
    elif dataset == "Glucobench_Colas":
        # T2DM indicates incident disease after enrollment.
        diagnosis, insulin = "no_known_diabetes", False
        sex = {0: "male", 1: "female"}.get(row.get("gender"))
        bmi = number(row.get("BMI"))
    elif dataset == "Glucobench_Dubosson":
        diagnosis = "type1"
    elif dataset == "Glucobench_Hall":
        age, bmi = number(row.get("Age")), number(row.get("BMI"))
        # No time of availability for diagnosis or glucose-derived summaries.
    elif dataset == "Glucobench_Weinstock":
        sex = {"M": "male", "F": "female"}.get(row.get("Gender"))
        w, h = number(row.get("Weight")), number(row.get("Height"))
        bmi = 703 * w / h**2 if min(w, h) > 0 else -1.
        diagnosis, insulin = "type1", True
        delivery = {"Pump": "pump", "Injections": "injections"}.get(row.get("InsDeliveryMethod"))
    else:
        raise ValueError("Unsupported clinical source")
    sex = str(sex).lower()
    if sex not in ("male", "female", "other"):
        sex = "unknown_biological_sex"
    return Clinical(dataset, diagnosis, insulin, delivery, automated, sex, age, bmi)
