"""Provision private prediction-drift baselines from the verified training cohort."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.api.app import read_settings
from src.api.model_runtime import load_predictor
from src.models.phase3.candidate_bundle import CandidatePredictor
from src.utils.phase2_common import load_params, write_json

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Bind approved production or demonstration versions to train-only references."""
    from src.monitoring.references import (
        bind_model_reference, load_reference, load_reference_settings, load_training_cohort,
        prepare_reference, save_reference, sha256_identifier,
    )
    from src.monitoring.schemas import PredictionEvent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog', type=Path)
    parser.add_argument('monitoring_params', type=Path)
    args = parser.parse_args()
    params = load_params()
    logging.basicConfig(level=params['base']['log_level'])
    settings = read_settings()
    catalog = json.loads(args.catalog.read_text(encoding='utf-8-sig'))
    if catalog['scope'] not in {'production', 'demo'}:
        raise ValueError('Unknown monitoring catalog scope')
    reference_settings = load_reference_settings(args.monitoring_params)
    cohort = load_training_cohort(reference_settings)
    vocabulary, reference = prepare_reference(reference_settings)
    if reference.cohort_digest != cohort.cohort_digest or vocabulary.vocabulary_digest != cohort.vocabulary.vocabulary_digest:
        raise ValueError('Verified monitoring cohort and reference differ')
    directory = reference_settings.reference_dir
    bindings_path = directory / 'reference-bindings.json'
    bindings = json.loads(bindings_path.read_text(encoding='utf-8')) if bindings_path.is_file() else {}
    for item in catalog['models']:
        if item['approval_status'] != 'approved':
            continue
        version = item['model_version']
        if version == settings.expected_version:
            checksum = settings.expected_manifest_sha256
            predictor = load_predictor(settings.bundle, settings.manifest_filename, checksum,
                                       settings.expected_version, settings.expected_configuration)
        else:
            checksum = item['digest']
            predictor = CandidatePredictor(
                (args.catalog.parent / item['path']).resolve(), settings.manifest_filename,
                checksum, version, item['configuration_id'],
            )
            if catalog['scope'] == 'production' and predictor.manifest['approval_status'] != 'approved':
                raise ValueError('Candidate is not approved for production reference provisioning')
        if checksum in bindings:
            sha256_identifier(bindings[checksum])
            previous = load_reference(directory / (bindings[checksum] + '.json'), expected_reference_id=bindings[checksum])
            if (previous.cohort_digest != reference.cohort_digest or previous.runtime_manifest_sha256 != checksum
                    or previous.model_version != version or previous.predictions is None
                    or previous.vocabulary_digest != reference.vocabulary_digest):
                raise ValueError('Existing binding does not match the verified runtime and cohort')
            LOGGER.info('Verified existing monitoring reference for %s', version)
            continue
        events = []
        for row, features in zip(cohort.records, reference.features, strict=True):
            started = perf_counter()
            result = predictor.predict_one({column: row[column] for column in predictor.preprocessing['required_columns']})
            milliseconds = (perf_counter() - started) * 1000
            events.append(PredictionEvent(
                **features.to_dict(), prediction_id=str(uuid4()), timestamp=datetime.now(timezone.utc).isoformat(),
                model_version=version, predicted_quality=result['quality_label'], latency_ms=milliseconds,
                source='simulation_normal', scenario=None, batch_id=None, ground_truth=None, status='success',
                error_code=None,
            ))
        bound = bind_model_reference(reference, model_version=version, runtime_manifest_sha256=checksum,
                                     prediction_events=events)
        save_reference(bound, directory)
        bindings[checksum] = bound.reference_id
        write_json(bindings_path, bindings)
        LOGGER.info('Verified private monitoring reference for %s (%d training predictions)', version, len(events))


if __name__ == '__main__':
    main()
