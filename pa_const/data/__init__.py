"""Dataset loaders and patient-level CV splits for spatial transcriptomics cohorts."""

from .datasets import SlideRecord, load_cscc_cohort, load_her2st_cohort, prepare_cohort_matrices
from .splits import PatientFold, make_patient_lopo_splits

__all__ = [
    "SlideRecord",
    "load_her2st_cohort",
    "load_cscc_cohort",
    "prepare_cohort_matrices",
    "PatientFold",
    "make_patient_lopo_splits",
]
