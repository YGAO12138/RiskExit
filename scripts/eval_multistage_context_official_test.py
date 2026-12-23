"""Official split validation shared by the dynamic evaluator.

This compatibility adapter follows the original baseline's
validate_test_invalid_report and exposes the later evaluator's interface.
"""

import json
from pathlib import Path


def validate_official_test_bbox_report(
    report_path: Path, expected_total_records: int
) -> list[int]:
    """Reject unexpected rows instead of silently filtering the official split."""
    with Path(report_path).open("r", encoding="utf-8") as fp:
        report = json.load(fp)
    if report.get("split") != "test":
        raise ValueError("Expected a test-split bounding box report.")
    if int(report.get("total_records", -1)) != expected_total_records:
        raise ValueError("The number of test records does not match the report.")
    invalid_count = report.get("invalid_records", report.get("invalid_count", -1))
    if int(invalid_count) != 0 or report.get("records"):
        raise RuntimeError("The official test split must have zero invalid boxes.")
    return []
