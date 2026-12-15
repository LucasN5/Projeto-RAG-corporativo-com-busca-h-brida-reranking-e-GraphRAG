"""Contract of POST /ask."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.config import get_settings
from src.generation.answer import Answer, Citation

__all__ = ["AskRequest", "AskResponse", "Citation"]

_settings = get_settings()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=_settings.retrieval_k, ge=1, le=_settings.retrieval_k_max)


class AskResponse(Answer):
    """answer (with [doc_id] citations), citations (doc_id, snippet) and confidence."""
