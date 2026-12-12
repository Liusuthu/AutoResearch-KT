"""Fixed ASSISTments 2009 split and seven aggregate comparison scores."""

import json
from pathlib import Path


SCORES = Path(__file__).with_name("scores.json")


def fixed_data() -> dict:
    """Cohort sizes and checksums from the reference evaluation."""
    return json.loads(SCORES.read_text(encoding="utf-8"))["data"]


def references() -> list[dict]:
    """Return both validation and test AUC in descending test order."""
    rows = json.loads(SCORES.read_text(encoding="utf-8"))["methods"]
    return sorted(rows, key=lambda row: row["test_auc"], reverse=True)
