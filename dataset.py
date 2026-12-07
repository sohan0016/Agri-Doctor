"""
evaluation/dataset.py

Small evaluation dataset with ground-truth labels for Agri Doctor.

Each entry represents one test case:
  - image_id       : unique identifier (no actual image stored — hash only)
  - image_hash     : SHA-256 of the test image (placeholder values for unit tests)
  - crop_type      : e.g. "Tomato"
  - true_disease   : canonical disease name (ground-truth label)
  - true_pathogen  : expected pathogen type ("fungal" / "bacterial" / "viral")
  - severity       : "Low" / "Medium" / "High"
  - should_identify: True if the system is expected to identify a disease (not "unknown")

These labels are used only by automated tests (never shown to end users as real scores).
When the system runs in production, there are NO ground-truth labels — precision/recall
are marked N/A in the dashboard for real sessions.

Source: representative disease cases from FAO plant disease field guides and
        standard agricultural pathology references (no proprietary data).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EvalCase:
    """One ground-truth labelled evaluation case."""
    image_id: str
    image_hash: str                 # SHA-256 placeholder (not a real image)
    crop_type: str
    true_disease: str               # canonical label
    true_pathogen: str              # "fungal" | "bacterial" | "viral" | "unknown"
    severity: str                   # "Low" | "Medium" | "High"
    should_identify: bool = True    # False for cases expected to return "unknown"
    # Tokens in the canonical disease name (used for fuzzy match)
    label_tokens: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.label_tokens:
            self.label_tokens = [t.lower() for t in self.true_disease.split()
                                 if len(t) > 2]


# ── 10 representative disease cases ──────────────────────────────────────────
# These cover the most common crop diseases in sub-Saharan Africa and Asia.
# All image hashes are placeholder values (sha256 of the string label).

EVAL_DATASET: list[EvalCase] = [
    EvalCase(
        image_id="eval_001",
        image_hash="a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2",
        crop_type="Tomato",
        true_disease="Late Blight",
        true_pathogen="fungal",
        severity="High",
    ),
    EvalCase(
        image_id="eval_002",
        image_hash="b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3",
        crop_type="Tomato",
        true_disease="Early Blight",
        true_pathogen="fungal",
        severity="Medium",
    ),
    EvalCase(
        image_id="eval_003",
        image_hash="c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4",
        crop_type="Maize",
        true_disease="Gray Leaf Spot",
        true_pathogen="fungal",
        severity="Medium",
    ),
    EvalCase(
        image_id="eval_004",
        image_hash="d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5",
        crop_type="Maize",
        true_disease="Northern Corn Leaf Blight",
        true_pathogen="fungal",
        severity="Medium",
    ),
    EvalCase(
        image_id="eval_005",
        image_hash="e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6",
        crop_type="Wheat",
        true_disease="Wheat Rust",
        true_pathogen="fungal",
        severity="High",
    ),
    EvalCase(
        image_id="eval_006",
        image_hash="f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1",
        crop_type="Rice",
        true_disease="Rice Blast",
        true_pathogen="fungal",
        severity="High",
    ),
    EvalCase(
        image_id="eval_007",
        image_hash="a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8",
        crop_type="Cassava",
        true_disease="Cassava Mosaic Disease",
        true_pathogen="viral",
        severity="Medium",
    ),
    EvalCase(
        image_id="eval_008",
        image_hash="b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9",
        crop_type="Pepper",
        true_disease="Bacterial Wilt",
        true_pathogen="bacterial",
        severity="High",
    ),
    EvalCase(
        image_id="eval_009",
        image_hash="c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0",
        crop_type="Potato",
        true_disease="Powdery Mildew",
        true_pathogen="fungal",
        severity="Low",
    ),
    EvalCase(
        image_id="eval_010",
        image_hash="d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1f2a7b8c9d0e1",
        crop_type="Tomato",
        true_disease="unknown",
        true_pathogen="unknown",
        severity="Low",
        should_identify=False,
    ),
]


def get_dataset() -> list[EvalCase]:
    """Return the full evaluation dataset."""
    return list(EVAL_DATASET)


def get_case(image_id: str) -> Optional[EvalCase]:
    """Return a single case by image_id, or None if not found."""
    for case in EVAL_DATASET:
        if case.image_id == image_id:
            return case
    return None
