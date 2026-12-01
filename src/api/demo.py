"""Run the explicitly isolated, loopback-only Phase 3 model demonstration."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.api.app import create_app
from src.utils.phase2_common import load_params


def main() -> None:
    """Start a separate demo process and database using an explicitly scoped catalog."""
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog', type=Path)
    args = parser.parse_args()
    params = load_params()
    logging.basicConfig(level=params['base']['log_level'])
    config = params['phase3_governance']
    if config['demo_host'] not in {'127.0.0.1', '::1'} or config['demo_port'] == params['phase2_api']['port']:
        raise ValueError('Demo requires a separate loopback port')
    uvicorn.run(create_app(_demo_catalog=args.catalog), host=config['demo_host'], port=config['demo_port'], access_log=False)


if __name__ == '__main__':
    main()
