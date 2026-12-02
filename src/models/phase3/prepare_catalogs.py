"""Build separate reviewed local catalogs for production and the isolated demo."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import re
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.phase3.evaluate_frozen import read
from src.utils.phase2_common import ROOT, load_params, output_path, sha256, write_json

LOGGER = logging.getLogger(__name__)


def summary(version: str, split: str, identifier: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Translate aggregate evidence into the agreed model evaluation summary."""
    return {
        'model_version': version, 'evaluation_split': split, 'dataset_split_id': identifier,
        **{key: metrics[key] for key in ('accuracy', 'macro_f1', 'weighted_f1', 'balanced_accuracy', 'confusion_matrix')},
        'per_class_metrics': [{'quality_class': name, **values} for name, values in metrics['per_class'].items()],
        'wandb_run_url': None,
    }


def main() -> None:
    """Prepare B0-only production approvals and a separately scoped demo catalog."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--registry-receipts', type=Path, help='Directory containing reviewed candidate Registry receipts')
    args = parser.parse_args()
    params = load_params()
    logging.basicConfig(level=params['base']['log_level'])
    cfg = params['phase3_training']
    directory = output_path(output_path(ROOT, cfg['output_root']) / cfg['runs_directory'], args.run)
    frozen = read(directory / 'frozen-evidence.json')
    reused = read(directory / 'reused-test-results.json')
    validation = {'1.0.0': frozen['baseline'], **{c['version']: c['validation'] for c in frozen['candidates']}}
    models = []
    for version, metrics in validation.items():
        row: dict[str, Any] = {'model_version': version, 'approval_status': 'candidate'}
        row['items'] = [
            summary(version, 'validation', frozen['validation_sha256'], metrics),
            summary(version, 'test', reused['test_sha256'], reused['models'][version]),
        ]
        if version != '1.0.0':
            receipt = read(directory / version / 'bundle-verification.json')
            bundle = directory / version / params['phase2_final']['bundle_directory']
            manifest = bundle / params['phase2_final']['bundle_manifest_filename']
            if sha256(manifest) != receipt['manifest_sha256']:
                raise ValueError('Candidate bundle changed after verification')
            release = read(manifest)
            registry_artifact = None
            if args.registry_receipts is not None:
                published = read(args.registry_receipts / release['selected_configuration'].lower() / 'registry-receipt.json')
                registry_artifact = published['registry_artifact']
                baseline = params['phase2_retrieval']['registry_reference']
                collection = baseline.rsplit(':', 1)[0]
                if (published['application_version'] != version
                        or published['configuration_id'] != release['selected_configuration']
                        or published['manifest_sha256'] != receipt['manifest_sha256']
                        or not published['offline_inference_verified']
                        or registry_artifact == baseline
                        or not re.fullmatch(re.escape(collection) + r':v[0-9]+', registry_artifact)
                        or 'production' in published['aliases']):
                    raise ValueError('Candidate Registry receipt changes the reviewed identity or scope')
            row.update({
                'configuration_id': release['selected_configuration'], 'algorithm': release['algorithm'],
                'digest': receipt['manifest_sha256'], 'path': bundle.relative_to(directory).as_posix(),
                'registry_artifact': registry_artifact,
            })
        else:
            row['approval_status'] = 'approved'
        models.append(row)
    write_json(directory / 'production-catalog.json', {'scope': 'production', 'models': models})
    write_json(directory / 'demo-catalog.json', {
        'scope': 'demo',
        'models': [{**row, 'approval_status': 'approved'} if row['model_version'] == '2.0.0' else row for row in models],
    })
    LOGGER.info('Prepared separate production and demonstration catalogs')


if __name__ == '__main__':
    main()
