"""POST /ask: retrieve chunks, generate a grounded answer, return it with citations."""

from __future__ import annotations

from typing import Annotated, Protocol

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.schemas import AskRequest, AskResponse
from src.costs import BudgetExceededError
from src.embeddings import EmbeddingsRateLimitError
from src.generation.answer import Answer

router = APIRouter()


class AskService(Protocol):
    def ask(self, question: str, k: int) -> Answer: ...


def get_service(request: Request) -> AskService:
    service: AskService = request.app.state.ask_service
    return service


@router.post("/ask")
def ask(body: AskRequest, service: Annotated[AskService, Depends(get_service)]) -> AskResponse:
    try:
        answer = service.ask(body.question, body.k)
    except BudgetExceededError as e:
        raise HTTPException(status_code=429, detail=str(e)) from e
    except EmbeddingsRateLimitError as e:
        raise HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "60"}) from e
    return AskResponse.model_validate(answer.model_dump())
