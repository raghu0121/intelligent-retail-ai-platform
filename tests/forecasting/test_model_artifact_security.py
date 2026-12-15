
"""Security regression tests for forecasting model persistence."""

from unittest.mock import patch

import joblib
import pandas as pd
import pytest

from src.forecasting import final_model_refit as refit


@pytest.fixture
def local_artifact(tmp_path, monkeypatch):
    """Create an isolated trusted synthetic model artifact."""

    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"

    model_dir.mkdir()
    report_dir.mkdir()

    manifest_path = tmp_path / "selection_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(refit, "MODEL_DIR", model_dir)
    monkeypatch.setattr(refit, "REPORT_DIR", report_dir)
    monkeypatch.setattr(refit, "MANIFEST_PATH", manifest_path)

    frequency = "D"

    artifact = {
        "schema_version": refit.SCHEMA_VERSION,
        "frequency": frequency,
        "selection_manifest_sha256": (
            refit.calculate_hash(manifest_path)
        ),
        "model": "SyntheticTestModel",
    }

    model_path = refit.get_model_path(frequency)

    joblib.dump(artifact, model_path)

    expected_hash = refit.calculate_hash(model_path)

    summary_path = (
        report_dir / "final_model_refit_summary.csv"
    )

    pd.DataFrame([
        {
            "Frequency": frequency,
            "ArtifactSHA256": expected_hash,
            "Status": "PASSED",
        }
    ]).to_csv(summary_path, index=False)

    return {
        "frequency": frequency,
        "artifact": artifact,
        "model_path": model_path,
        "summary_path": summary_path,
        "expected_hash": expected_hash,
    }


def test_valid_artifact_loads(local_artifact):
    """A valid fingerprint permits normal model loading."""

    restored = refit.load_model_artifact("D")

    assert restored == local_artifact["artifact"]


def test_corrupted_artifact_rejected_before_loading(
    local_artifact,
):
    """Modified model bytes must never reach Joblib."""

    local_artifact["model_path"].write_bytes(
        b"corrupted synthetic artifact"
    )

    with patch.object(refit.joblib, "load") as loader:

        with pytest.raises(
            ValueError,
            match="fingerprint mismatch",
        ):
            refit.load_model_artifact("D")

        loader.assert_not_called()


def test_missing_model_rejected(local_artifact):
    """A missing model must not be deserialized."""

    local_artifact["model_path"].unlink()

    with patch.object(refit.joblib, "load") as loader:

        with pytest.raises(FileNotFoundError):
            refit.load_model_artifact("D")

        loader.assert_not_called()


def test_missing_summary_rejected(local_artifact):
    """Existing models require a checksum reference."""

    local_artifact["summary_path"].unlink()

    with patch.object(refit.joblib, "load") as loader:

        with pytest.raises(FileNotFoundError):
            refit.load_model_artifact("D")

        loader.assert_not_called()


@pytest.mark.parametrize(
    "invalid_hash",
    [
        "",
        "invalid",
        "z" * 64,
        "0" * 63,
        "0" * 65,
    ],
)
def test_invalid_fingerprint_rejected(
    local_artifact,
    invalid_hash,
):
    """Malformed fingerprints must prevent deserialization."""

    with patch.object(refit.joblib, "load") as loader:

        with pytest.raises(ValueError):
            refit.load_model_artifact(
                "D",
                expected_hash=invalid_hash,
            )

        loader.assert_not_called()


def test_duplicate_fingerprint_records_rejected(
    local_artifact,
):
    """Ambiguous checksum references must be rejected."""

    path = local_artifact["summary_path"]

    summary = pd.read_csv(path)

    pd.concat(
        [summary, summary],
        ignore_index=True,
    ).to_csv(path, index=False)

    with patch.object(refit.joblib, "load") as loader:

        with pytest.raises(ValueError):
            refit.load_model_artifact("D")

        loader.assert_not_called()


def test_failed_refit_status_rejected(local_artifact):
    """Only successfully validated artifacts may be loaded."""

    path = local_artifact["summary_path"]

    summary = pd.read_csv(path)
    summary["Status"] = "FAILED"
    summary.to_csv(path, index=False)

    with patch.object(refit.joblib, "load") as loader:

        with pytest.raises(ValueError):
            refit.load_model_artifact("D")

        loader.assert_not_called()


def test_fresh_refit_without_existing_summary(
    local_artifact,
):
    """Fresh refitting must work before summary generation."""

    local_artifact["summary_path"].unlink()

    restored = refit.load_model_artifact(
        "D",
        expected_hash=local_artifact["expected_hash"],
    )

    assert restored == local_artifact["artifact"]


def test_incorrect_explicit_fingerprint_rejected(
    local_artifact,
):
    """A supplied but incorrect checksum must be rejected."""

    with patch.object(refit.joblib, "load") as loader:

        with pytest.raises(
            ValueError,
            match="fingerprint mismatch",
        ):
            refit.load_model_artifact(
                "D",
                expected_hash="0" * 64,
            )

        loader.assert_not_called()


def test_selection_manifest_change_rejected(
    local_artifact,
):
    """Existing selection integrity validation is preserved."""

    refit.MANIFEST_PATH.write_text(
        '{"modified": true}',
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="selection fingerprint mismatch",
    ):
        refit.load_model_artifact("D")
