"""Verify and serve a trusted local Phase 3 candidate release."""
from __future__ import annotations

from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from typing import Any

from src.inference.predict import local_path
from src.utils.phase2_common import ROOT, sha256


class CandidatePredictor:
    """Load a pinned bundle without network access or model fitting."""

    def __init__(self, directory: Path, filename: str, expected_sha256: str, model_version: str, configuration: str) -> None:
        manifest_path = local_path(directory, filename)
        if sha256(manifest_path) != expected_sha256:
            raise ValueError('Candidate manifest checksum changed')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (manifest['bundle_version'], manifest['selected_configuration']) != (model_version, configuration):
            raise ValueError('Candidate release identity changed')
        expected = set(manifest['files_sha256']) | {filename}
        actual = {file.relative_to(directory).as_posix() for file in directory.rglob('*') if file.is_file()}
        if actual != expected:
            raise ValueError('Candidate bundle file set changed')
        for name, checksum in manifest['files_sha256'].items():
            file = local_path(directory, name)
            if (directory / name).is_symlink() or sha256(file) != checksum:
                raise ValueError('Candidate file integrity check failed')
        for name in manifest['compatibility_sources']:
            if sha256(local_path(ROOT, name)) != manifest['files_sha256'][name]:
                raise ValueError('Candidate runtime source is incompatible')
        for package, required_version in manifest['runtime_dependencies'].items():
            if version(package) != required_version:
                raise ValueError('Candidate runtime dependency is incompatible')

        import joblib
        from sentence_transformers import SentenceTransformer

        payload = joblib.load(local_path(directory, manifest['estimator']))
        self.features = payload['features']
        self.model = payload['estimator']
        self.preprocessing = payload['preprocessing']
        self.labels = {int(key): label for key, label in manifest['labels'].items()}
        if (self.model.classes_.tolist() != sorted(self.labels)
                or asdict(self.features.recipe) != manifest['recipe']
                or self.preprocessing != manifest['preprocessing']):
            raise ValueError('Candidate class or feature contract changed')
        weights = local_path(directory, manifest['encoder_directory'])
        self.encoder = SentenceTransformer(
            str(weights), device='cpu', local_files_only=True, trust_remote_code=False,
            model_kwargs={'use_safetensors': True},
        )
        self.manifest = manifest

    def predict_batch(self, records: list[dict[str, str]]) -> list[dict[str, Any]]:
        """Return labels using the same feature computation as training."""
        from src.models.phase3.semantic_features import clean_inputs, semantic_blocks

        if not records:
            raise ValueError('Expected a nonempty list of records')
        cleaned = clean_inputs(records, self.preprocessing)
        blocks = semantic_blocks(
            cleaned, self.encoder, self.features.settings, use_question=self.features.recipe.question,
        )
        predictions = self.model.predict(self.features.transform(cleaned, blocks))
        return [{'class_id': int(value), 'quality_label': self.labels[int(value)]} for value in predictions]

    def predict_one(self, record: dict[str, str]) -> dict[str, Any]:
        """Predict one record through the shared candidate feature pipeline."""
        return self.predict_batch([record])[0]
