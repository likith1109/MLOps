"""Prepare and verify revision-pinned public encoder assets."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download

from src.utils.phase2_common import sha256, write_json

LOGGER = logging.getLogger(__name__)
RECEIPT = 'asset-receipt.json'


def prepare_encoder(directory: Path, spec: dict[str, str], allowed_files: list[str]) -> None:
    """Fetch only reviewed paths and record their exact bytes for offline use."""
    if (directory / RECEIPT).is_file():
        verify_encoder(directory, spec)
        return
    info = HfApi().model_info(spec['repository'], revision=spec['revision'], token=False)
    if info.sha != spec['revision'] or info.card_data is None or info.card_data.license != spec['license']:
        raise ValueError('Encoder revision or licensing differs from approved metadata')
    available = {item.rfilename for item in (info.siblings or [])}
    approved = sorted(available & set(allowed_files))
    if 'model.safetensors' not in approved or 'modules.json' not in approved:
        raise ValueError('Encoder release is missing required safe weights or modules')
    snapshot_download(
        repo_id=spec['repository'], revision=spec['revision'], allow_patterns=approved,
        local_dir=directory, token=False,
    )
    write_json(directory / RECEIPT, {'source': spec, 'files': {name: sha256(directory / name) for name in approved}})
    LOGGER.info('Verified public encoder revision %s', spec['revision'])


def verify_encoder(directory: Path, spec: dict[str, str]) -> dict[str, Any]:
    """Validate the recorded identity and checksums before loading any weights."""
    receipt = json.loads((directory / RECEIPT).read_text(encoding='utf-8'))
    files = receipt['files']
    if receipt['source'] != spec or 'model.safetensors' not in files:
        raise ValueError('Encoder receipt does not identify the approved release')
    for name, digest in files.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha256(path) != digest:
            raise ValueError('Encoder file checksum mismatch')
    return receipt
