import subprocess
import sys
from pathlib import Path

import pytest

from verify_paper_results import check, metrics

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/verify_paper_results.py"


def test_paper_verifier_cli_exists():
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "--dataset-dir" in result.stdout


def test_missing_question_files_fail_before_verification(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--dataset-dir", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "Missing paper question files" in result.stderr
    assert "musique.json" in result.stderr
    assert "5ec05b38deecc3318bb432c69865959c56058990" in result.stderr


def test_recalculation_deduplicates_and_detects_changed_scores():
    measured = metrics(["a", "b"], ["a", "a", "b"])
    assert measured["Recall@1"] == 0.5
    assert measured["Recall@2"] == 1.0
    assert measured["AllEvidence@2"] == 1.0
    with pytest.raises(ValueError, match="Metric differs"):
        check(measured, {**measured, "Recall@2": 0.5}, "changed record")
