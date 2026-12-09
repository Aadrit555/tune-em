"""Artifact serialization, safe loading, and tamper detection.

SHA-256 provides tamper *detection*, not cryptographic *authenticity*.
Authenticity requires an Ed25519 signature verified against a trusted public
key; see sign_artifact() / verify flow in load_calibration_artifact().
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from anydecision.artifacts.schema import ArtifactManifest, IntegrityBlock
from anydecision.calibration.base import BaseCalibrator
from anydecision.calibration.isotonic import IsotonicCalibration
from anydecision.calibration.platt import PlattScaling
from anydecision.calibration.temperature import TemperatureScaling
from anydecision.calibration.vector import VectorScaling


class IncompatibleArtifactError(ValueError):
    """Raised when an artifact cannot be safely loaded due to model or version mismatch."""

    pass


class IntegrityError(ValueError):
    """Raised when an artifact checksum does not match its payload."""

    pass


def _compute_payload_hash(payload_dict: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hash of dict payload."""
    canonical_json = json.dumps(payload_dict, sort_keys=True)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def sign_payload_hash(payload_hash_hex: str, private_key_hex: str) -> str:
    """Sign a hex payload hash with an Ed25519 private key (hex). Requires 'cryptography'."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError as e:
        raise ImportError(
            "Ed25519 signing requires the 'cryptography' package. "
            "Install it via: pip install cryptography"
        ) from e
    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private_key_hex))
    signature = priv.sign(bytes.fromhex(payload_hash_hex))
    return signature.hex()


def verify_payload_signature(
    payload_hash_hex: str, signature_hex: str, public_key_hex: str
) -> bool:
    """Verify an Ed25519 signature over a hex payload hash. Requires 'cryptography'."""
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as e:
        raise ImportError(
            "Ed25519 verification requires the 'cryptography' package. "
            "Install it via: pip install cryptography"
        ) from e
    pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
    try:
        pub.verify(bytes.fromhex(signature_hex), bytes.fromhex(payload_hash_hex))
        return True
    except InvalidSignature:
        return False


def _canonical_payload(
    *,
    schema_version: int,
    anydecision_version: str,
    model: str,
    model_revision: str,
    tokenizer_revision: str,
    question_schema: str,
    backend: str,
    head: str,
    calibration: dict[str, Any],
    training_data_hash: str,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "anydecision_version": anydecision_version,
        "model": model,
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "question_schema": question_schema,
        "backend": backend,
        "head": head,
        "calibration": calibration,
        "training_data_hash": training_data_hash,
    }


def save_calibration_artifact(
    calibrator: BaseCalibrator,
    filepath: str | Path,
    model: str,
    model_revision: str = "main",
    tokenizer_revision: str = "main",
    backend: str = "transformers",
    question_schema: str = "generic",
    training_data_hash: str = "0000000000000000",
    signing_key_hex: str | None = None,
) -> ArtifactManifest:
    """Safely serialize a trained calibration head to a versioned JSON artifact.

    Always records a SHA-256 tamper-detection hash over model, tokenizer,
    calibration data, configuration, schema, and package version fields.
    Pass signing_key_hex (Ed25519 private key) to additionally attach an
    authenticity signature; without it the artifact is tamper-evident but
    NOT authenticated.
    """
    cal_dict = calibrator.to_dict()
    head_type = cal_dict.get("type", "unknown")

    # Construct payload without integrity block to compute hash
    manifest = ArtifactManifest(
        model=model,
        model_revision=model_revision,
        tokenizer_revision=tokenizer_revision,
        question_schema=question_schema,
        backend=backend,
        head=head_type,
        calibration=cal_dict,
        training_data_hash=training_data_hash,
        integrity=IntegrityBlock(sha256=""),
    )
    payload = _canonical_payload(
        schema_version=manifest.schema_version,
        anydecision_version=manifest.anydecision_version,
        model=model,
        model_revision=model_revision,
        tokenizer_revision=tokenizer_revision,
        question_schema=question_schema,
        backend=backend,
        head=head_type,
        calibration=cal_dict,
        training_data_hash=training_data_hash,
    )
    sha256 = _compute_payload_hash(payload)

    signature: str | None = None
    public_key: str | None = None
    if signing_key_hex is not None:
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        except ImportError as e:
            raise ImportError(
                "Ed25519 signing requires the 'cryptography' package. "
                "Install it via: pip install cryptography"
            ) from e
        priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(signing_key_hex))
        signature = priv.sign(bytes.fromhex(sha256)).hex()
        public_key = priv.public_key().public_bytes_raw().hex()

    manifest.integrity = IntegrityBlock(
        sha256=sha256,
        ed25519_signature=signature,
        ed25519_public_key=public_key,
    )

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(manifest.model_dump_json(indent=2))

    return manifest


def load_calibration_artifact(
    filepath: str | Path,
    expected_model: str | None = None,
    expected_revision: str | None = None,
    verify_integrity: bool = True,
    trusted_public_key_hex: str | None = None,
    require_signature: bool = False,
) -> tuple[BaseCalibrator, ArtifactManifest]:
    """Safely load and validate a calibration artifact.

    Validates schema, SHA-256 tamper-detection hash, and model compatibility.
    When require_signature is True (or trusted_public_key_hex is given with a
    signed artifact), additionally verifies the Ed25519 authenticity signature
    against the trusted public key.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Calibration artifact not found at {path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    manifest = ArtifactManifest.model_validate(data)

    # 1. Tamper-detection (SHA-256) check — NOT authenticity on its own.
    computed_sha: str | None = None
    if verify_integrity:
        payload = _canonical_payload(
            schema_version=manifest.schema_version,
            anydecision_version=manifest.anydecision_version,
            model=manifest.model,
            model_revision=manifest.model_revision,
            tokenizer_revision=manifest.tokenizer_revision,
            question_schema=manifest.question_schema,
            backend=manifest.backend,
            head=manifest.head,
            calibration=manifest.calibration,
            training_data_hash=manifest.training_data_hash,
        )
        computed_sha = _compute_payload_hash(payload)
        if computed_sha != manifest.integrity.sha256:
            raise IntegrityError(
                f"Artifact integrity compromised! Expected {manifest.integrity.sha256} but computed {computed_sha}"
            )

    # 1b. Authenticity check: Ed25519 signature strictly against an external trust anchor.
    if require_signature:
        if not trusted_public_key_hex:
            raise IntegrityError(
                "require_signature=True requires an explicit trusted_public_key_hex trust anchor."
            )
        if not manifest.integrity.ed25519_signature:
            raise IntegrityError("Artifact lacks an Ed25519 signature but one was required.")
    if trusted_public_key_hex:
        if not manifest.integrity.ed25519_signature:
            raise IntegrityError("Artifact lacks an Ed25519 signature.")
        ok = verify_payload_signature(
            manifest.integrity.sha256,
            manifest.integrity.ed25519_signature,
            trusted_public_key_hex,
        )
        if not ok:
            raise IntegrityError("Artifact Ed25519 signature verification failed.")

    # 2. Model compatibility check
    if expected_model and manifest.model != expected_model:
        raise IncompatibleArtifactError(
            f"Model mismatch! Artifact was fitted for '{manifest.model}', but current model is '{expected_model}'."
        )

    if expected_revision and manifest.model_revision != expected_revision:
        raise IncompatibleArtifactError(
            f"Revision mismatch! Artifact was fitted for revision '{manifest.model_revision}', "
            f"but current model revision is '{expected_revision}'."
        )

    # 3. Instantiate calibrator
    cal_dict = manifest.calibration
    head_type = manifest.head

    if head_type == "temperature_scaling":
        calibrator: BaseCalibrator = TemperatureScaling.from_dict(cal_dict)
    elif head_type == "vector_scaling":
        calibrator = VectorScaling.from_dict(cal_dict)
    elif head_type == "isotonic_calibration":
        calibrator = IsotonicCalibration.from_dict(cal_dict)
    elif head_type == "platt_scaling":
        calibrator = PlattScaling.from_dict(cal_dict)
    else:
        raise ValueError(f"Unknown calibration head type: {head_type}")

    return calibrator, manifest
