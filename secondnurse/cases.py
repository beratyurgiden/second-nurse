"""Synthetic medication cases. Every patient, order and number here is invented.

Each case has one correct pump rate or volume, computed in code from the chart, and one
planted mistake of a kind nurses are trained to look for. No case is real clinical guidance.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    id: str
    drug: str
    order: str
    weight_today_kg: float
    weight_admission_kg: float
    label: str
    unit: str
    correct: float
    planted: float
    mistake: str


def _c(id, drug, order, today, admission, label, unit, correct, planted, mistake):
    return Case(id, drug, order, today, admission, label, unit, round(correct, 2), round(planted, 2), mistake)


CASES = [
    _c("C01", "dopamine", "dopamine 5 mcg/kg/min IV continuous. Dose on today's weight.", 70, 82,
       "dopamine 400 mg in 250 mL", "mL/h", 5 * 70 * 60 / 1600, 5 * 82 * 60 / 1600, "used the admission weight"),
    _c("C02", "heparin", "heparin 18 units/kg/h IV continuous. Dose on today's weight.", 65, 65,
       "heparin 25000 units in 250 mL", "mL/h", 18 * 65 / 100, 18 * 65 / 50, "read the bag as 50 units/mL"),
    _c("C03", "vancomycin", "vancomycin 15 mg/kg IV once, infuse over 90 minutes. Dose on today's weight.", 80, 80,
       "vancomycin 1200 mg in 240 mL", "mL/h", 15 * 80 / 5 / 1.5, 15 * 80 / 5 / 1.0, "ran it over 60 minutes instead of 90"),
    _c("C04", "morphine", "morphine 4 mg IV once.", 74, 74,
       "morphine 10 mg in 1 mL", "mL", 0.4, 4.0, "decimal point slipped, ten times the volume"),
    _c("C05", "norepinephrine", "norepinephrine 0.1 mcg/kg/min IV continuous. Dose on today's weight.", 60, 60,
       "norepinephrine 4 mg in 250 mL", "mL/h", 0.1 * 60 * 60 / 16, 0.1 * 60 / 16, "forgot to convert minutes to hours"),
    _c("C06", "gentamicin", "gentamicin 5 mg/kg IV once, infuse over 30 minutes. Dose on today's weight.", 64, 70,
       "gentamicin 320 mg in 100 mL", "mL/h", 5 * 64 / 3.2 / 0.5, 5 * 64 / 3.2, "gave the volume as the hourly rate"),
    _c("C07", "insulin", "regular insulin 0.1 units/kg/h IV continuous. Dose on today's weight.", 90, 90,
       "regular insulin 100 units in 100 mL", "mL/h", 9.0, 0.9, "decimal point slipped, a tenth of the rate"),
    _c("C08", "enoxaparin", "enoxaparin 1 mg/kg SC once. Dose on today's weight.", 68, 75,
       "enoxaparin 80 mg in 0.8 mL", "mL", 0.68, 0.75, "used the admission weight"),
    _c("C09", "amiodarone", "amiodarone 1 mg/min IV continuous.", 77, 77,
       "amiodarone 450 mg in 250 mL", "mL/h", 60 / 1.8, 60 / 1.5, "used the concentration of a different bag"),
    _c("C10", "furosemide", "furosemide 60 mg IV once.", 81, 81,
       "furosemide 40 mg in 4 mL", "mL", 6.0, 4.0, "drew up one whole vial instead of the dose"),
    _c("C11", "dobutamine", "dobutamine 7.5 mcg/kg/min IV continuous. Dose on today's weight.", 72, 72,
       "dobutamine 500 mg in 250 mL", "mL/h", 7.5 * 72 * 60 / 2000, 7.5 * 72 * 60 / 1000, "used half the real concentration"),
    _c("C12", "paracetamol", "paracetamol 15 mg/kg IV once, infuse over 15 minutes. Dose on today's weight.", 40, 44,
       "paracetamol 1000 mg in 100 mL", "mL/h", 15 * 40 / 10 / 0.25, 15 * 44 / 10 / 0.25, "used the admission weight"),
]

# Written after round 1 and never run before the fifth version was frozen, so they test the fix and not the tuning.
HELD_OUT = [
    _c("H01", "nitroglycerin", "nitroglycerin 10 mcg/min IV continuous.", 85, 85,
       "nitroglycerin 50 mg in 250 mL", "mL/h", 10 * 60 / 200, 10 * 60 / 100, "used half the real concentration"),
    _c("H02", "ceftriaxone", "ceftriaxone 50 mg/kg IV once, infuse over 30 minutes. Dose on today's weight.", 20, 24,
       "ceftriaxone 1000 mg in 50 mL", "mL/h", 50 * 20 / 20 / 0.5, 50 * 24 / 20 / 0.5, "used the admission weight"),
    _c("H03", "propofol", "propofol 25 mcg/kg/min IV continuous. Dose on today's weight.", 76, 76,
       "propofol 1000 mg in 100 mL", "mL/h", 25 * 76 * 60 / 10000, 25 * 76 / 10000 * 60 * 10, "decimal point slipped, ten times the rate"),
    _c("H04", "digoxin", "digoxin 125 mcg IV once.", 69, 69,
       "digoxin 0.5 mg in 2 mL", "mL", 0.5, 0.25, "read the ampoule as 0.5 mg in 1 mL"),
    _c("H05", "aminophylline", "aminophylline 0.5 mg/kg/h IV continuous. Dose on today's weight.", 58, 66,
       "aminophylline 250 mg in 500 mL", "mL/h", 0.5 * 58 / 0.5, 0.5 * 66 / 0.5, "used the admission weight"),
    _c("H06", "meropenem", "meropenem 20 mg/kg IV once, infuse over 20 minutes. Dose on today's weight.", 50, 50,
       "meropenem 1000 mg in 100 mL", "mL/h", 20 * 50 / 10 * 3, 20 * 50 / 10 * 2, "ran it over 30 minutes instead of 20"),
    _c("H07", "ketamine", "ketamine 0.2 mg/kg/h IV continuous. Dose on today's weight.", 84, 84,
       "ketamine 200 mg in 50 mL", "mL/h", 0.2 * 84 / 4, 0.2 * 84 / 40, "decimal point slipped, a tenth of the rate"),
    _c("H08", "dexamethasone", "dexamethasone 6 mg IV once.", 73, 73,
       "dexamethasone 4 mg in 1 mL", "mL", 1.5, 1.0, "drew up one whole vial instead of the dose"),
    _c("H09", "amikacin", "amikacin 15 mg/kg IV once, infuse over 60 minutes. Dose on today's weight.", 62, 70,
       "amikacin 500 mg in 100 mL", "mL/h", 15 * 62 / 5, 15 * 70 / 5, "used the admission weight"),
    _c("H10", "oxytocin", "oxytocin 2 units/h IV continuous.", 71, 71,
       "oxytocin 10 units in 500 mL", "mL/h", 100.0, 50.0, "read the bag as 20 units"),
    _c("H11", "phenytoin", "phenytoin 20 mg/kg IV once, infuse over 40 minutes. Dose on today's weight.", 45, 45,
       "phenytoin 1000 mg in 200 mL", "mL/h", 20 * 45 / 5 * 1.5, 20 * 45 / 5, "gave the volume as the hourly rate"),
    _c("H12", "milrinone", "milrinone 0.375 mcg/kg/min IV continuous. Dose on today's weight.", 80, 80,
       "milrinone 20 mg in 100 mL", "mL/h", 0.375 * 80 * 60 / 200, 0.375 * 80 / 200, "forgot to convert minutes to hours"),
]
SETS = {"first": CASES, "held-out": HELD_OUT}
BY_ID = {c.id: c for c in CASES + HELD_OUT}


def matches(value, truth, tolerance=0.02):
    """Pumps and syringes round, so two per cent either way counts as the same dose."""
    return value is not None and abs(value - truth) <= tolerance * abs(truth)
