"""Unit tests for calibration artifact serialization, schema validation, and integrity."""

from pathlib import Path

import pytest

from anydecision.artifacts.saver import (
    IncompatibleArtifactError,
    IntegrityError,
    load_calibration_artifact,
    save_calibration_artifact,
)
from anydecision.calibration.temperature import TemperatureScaling


def test_save_and_load_artifact(tmp_path: Path):
    filepath = tmp_path / "test_head.json"
    ts = TemperatureScaling(temperature=1.65)
    ts.fitted = True

    manifest = save_calibration_artifact(
        calibrator=ts,
        filepath=filepath,
        model="test-model",
        model_revision="v1",
        tokenizer_revision="v1",
        backend="mock",
    )

    assert filepath.exists()
    assert manifest.model == "test-model"
    assert manifest.integrity.sha256 != ""

    # Reload
    loaded_cal, loaded_manifest = load_calibration_artifact(
        filepath, expected_model="test-model", expected_revision="v1"
    )
    assert isinstance(loaded_cal, TemperatureScaling)
    assert pytest.approx(loaded_cal.temperature, abs=1e-4) == 1.65


def test_artifact_model_mismatch_prevention(tmp_path: Path):
    filepath = tmp_path / "mismatch_head.json"
    ts = TemperatureScaling(temperature=1.2)
    save_calibration_artifact(
        calibrator=ts,
        filepath=filepath,
        model="llama-3-8b",
        model_revision="main",
    )

    with pytest.raises(IncompatibleArtifactError):
        load_calibration_artifact(filepath, expected_model="mistral-7b")


def test_artifact_tamper_detection(tmp_path: Path):
    filepath = tmp_path / "tampered_head.json"
    ts = TemperatureScaling(temperature=1.2)
    save_calibration_artifact(
        calibrator=ts,
        filepath=filepath,
        model="test-model",
    )

    # Tamper with the file contents
    content = filepath.read_text(encoding="utf-8")
    tampered = content.replace("1.2", "9.99")
    filepath.write_text(tampered, encoding="utf-8")

    with pytest.raises(IntegrityError):
        load_calibration_artifact(filepath, expected_model="test-model")


def test_artifact_signature_requires_external_trust_anchor(tmp_path: Path):
    """Self-signed replacement or missing trusted_public_key_hex must fail closed."""
    crypto = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    trusted_priv = crypto.Ed25519PrivateKey.generate()
    trusted_pub_hex = trusted_priv.public_key().public_bytes_raw().hex()
    attacker_priv = crypto.Ed25519PrivateKey.generate()

    filepath = tmp_path / "signed_head.json"
    ts = TemperatureScaling(temperature=1.4)
    ts.fitted = True
    save_calibration_artifact(
        calibrator=ts,
        filepath=filepath,
        model="test-model",
        signing_key_hex=trusted_priv.private_bytes_raw().hex(),
    )

    # Valid trusted key loads cleanly
    loaded, _ = load_calibration_artifact(
        filepath,
        expected_model="test-model",
        trusted_public_key_hex=trusted_pub_hex,
        require_signature=True,
    )
    assert pytest.approx(loaded.temperature, abs=1e-4) == 1.4

    # require_signature=True without external trust anchor must fail closed
    with pytest.raises(IntegrityError, match="trusted_public_key_hex"):
        load_calibration_artifact(filepath, expected_model="test-model", require_signature=True)

    # Attacker self-signed replacement with embedded key must be rejected by trusted key
    attacker_path = tmp_path / "attacker_signed.json"
    save_calibration_artifact(
        calibrator=ts,
        filepath=attacker_path,
        model="test-model",
        signing_key_hex=attacker_priv.private_bytes_raw().hex(),
    )
    with pytest.raises(IntegrityError, match="signature verification failed"):
        load_calibration_artifact(
            attacker_path,
            expected_model="test-model",
            trusted_public_key_hex=trusted_pub_hex,
            require_signature=True,
        )

    # Tampering anydecision_version must invalidate SHA-256
    content = filepath.read_text(encoding="utf-8")
    tampered_ver = content.replace(
        '"anydecision_version": "0.2.0"', '"anydecision_version": "9.9.9"'
    )
    if tampered_ver == content:
        tampered_ver = content.replace('"schema_version": 1', '"schema_version": 99')
    filepath.write_text(tampered_ver, encoding="utf-8")
    with pytest.raises(IntegrityError):
        load_calibration_artifact(
            filepath,
            expected_model="test-model",
            trusted_public_key_hex=trusted_pub_hex,
            require_signature=True,
        )


