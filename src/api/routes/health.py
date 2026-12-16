"""GET /health: liveness for the container healthcheck.

Answers as soon as the app is up. It checks no dependency: Neo4j may be down (graph
retrieval is then skipped) and Qdrant errors already surface on /ask.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


@router.get("/health")
def health() -> HealthResponse:
    return HealthResponse()
