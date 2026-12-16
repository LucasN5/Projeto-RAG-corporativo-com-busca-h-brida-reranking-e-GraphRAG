"""Wait until Qdrant and/or Neo4j accept connections (CI service containers start async).

uv run python -m scripts.wait_for_services qdrant neo4j
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable

from qdrant_client import QdrantClient

from src.config import Settings, get_settings
from src.graph_db import make_driver

TIMEOUT_S = 180.0
INTERVAL_S = 3.0


def qdrant_ready(settings: Settings) -> None:
    QdrantClient(url=settings.qdrant_url, timeout=5).get_collections()


def neo4j_ready(settings: Settings) -> None:
    with make_driver(settings) as driver:
        driver.verify_connectivity()


CHECKS: dict[str, Callable[[Settings], None]] = {"qdrant": qdrant_ready, "neo4j": neo4j_ready}


def wait_for(name: str, settings: Settings) -> bool:
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        try:
            CHECKS[name](settings)
        except Exception as exc:  # any connection error means "not yet"
            if time.monotonic() > deadline:
                print(f"{name}: not ready after {TIMEOUT_S:.0f}s ({exc})")
                return False
            time.sleep(INTERVAL_S)
        else:
            print(f"{name}: ready")
            return True


def main(argv: list[str]) -> int:
    unknown = [n for n in argv if n not in CHECKS]
    if not argv or unknown:
        print(f"usage: wait_for_services {{{','.join(CHECKS)}}}...")
        return 2
    settings = get_settings()
    return 0 if all(wait_for(name, settings) for name in argv) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
