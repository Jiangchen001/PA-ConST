"""Strict patient-level cross-validation and calibration splits (zero data leakage)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PatientFold:
    fold_id: int
    train_patients: tuple[str, ...]
    cal_patients: tuple[str, ...]
    test_patients: tuple[str, ...]
    train_slides: tuple[str, ...]
    cal_slides: tuple[str, ...]
    test_slides: tuple[str, ...]

    def verify_no_leakage(self) -> None:
        p_tr, p_ca, p_te = set(self.train_patients), set(self.cal_patients), set(self.test_patients)
        s_tr, s_ca, s_te = set(self.train_slides), set(self.cal_slides), set(self.test_slides)
        assert p_tr.isdisjoint(p_ca), f"Patient overlap train/cal: {p_tr & p_ca}"
        assert p_tr.isdisjoint(p_te), f"Patient overlap train/test: {p_tr & p_te}"
        assert p_ca.isdisjoint(p_te), f"Patient overlap cal/test: {p_ca & p_te}"
        assert s_tr.isdisjoint(s_ca), f"Slide overlap train/cal: {s_tr & s_ca}"
        assert s_tr.isdisjoint(s_te), f"Slide overlap train/test: {s_tr & s_te}"
        assert s_ca.isdisjoint(s_te), f"Slide overlap cal/test: {s_ca & s_te}"
        assert len(s_tr) > 0 and len(s_ca) > 0 and len(s_te) > 0, "Empty split detected"


def make_patient_lopo_splits(
    slide_to_patient: dict[str, str],
    n_cal_patients: int = 1,
) -> list[PatientFold]:
    """Leave-One-Patient-Out CV with a disjoint held-out calibration patient per fold.

    For ``P`` patients (e.g., 8 in HER2ST or 4 in cSCC):
      - Test: patient ``i`` (all slides belonging to patient ``i``)
      - Calibration: next ``n_cal_patients`` patients cyclically (disjoint from train & test)
      - Train: remaining ``P - 1 - n_cal_patients`` patients

    Guarantees strict patient-level separation for both model training and conformal calibration.
    """
    patients = sorted(set(slide_to_patient.values()))
    n_p = len(patients)
    if n_p < 3:
        raise ValueError(f"Need at least 3 patients for train/cal/test split, got {n_p}")
    if n_cal_patients < 1 or n_cal_patients > n_p - 2:
        raise ValueError(f"Invalid n_cal_patients={n_cal_patients} for {n_p} patients")

    patient_to_slides: dict[str, list[str]] = {p: [] for p in patients}
    for sid, p in sorted(slide_to_patient.items()):
        patient_to_slides[p].append(sid)

    folds: list[PatientFold] = []
    for i in range(n_p):
        test_p = [patients[i]]
        cal_p = [patients[(i + 1 + j) % n_p] for j in range(n_cal_patients)]
        train_p = [p for p in patients if p not in test_p and p not in cal_p]

        train_s = [s for p in train_p for s in patient_to_slides[p]]
        cal_s = [s for p in cal_p for s in patient_to_slides[p]]
        test_s = [s for p in test_p for s in patient_to_slides[p]]

        fold = PatientFold(
            fold_id=i,
            train_patients=tuple(train_p),
            cal_patients=tuple(cal_p),
            test_patients=tuple(test_p),
            train_slides=tuple(train_s),
            cal_slides=tuple(cal_s),
            test_slides=tuple(test_s),
        )
        fold.verify_no_leakage()
        folds.append(fold)
    return folds
