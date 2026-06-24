from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.retrieval import RetrievalEngine


logger = logging.getLogger(__name__)


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    law_ids: list[str] = Field(default_factory=list)
    levels: list[str] = Field(default_factory=list)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.engine = await RetrievalEngine.create()
    try:
        yield
    finally:
        await app.state.engine.close()


app = FastAPI(
    title="HyperExtract Legal Retrieval API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    engine: RetrievalEngine = request.app.state.engine
    return await engine.health()


@app.post("/v1/retrieve")
async def retrieve(payload: RetrieveRequest, request: Request) -> dict[str, Any]:
    engine: RetrievalEngine = request.app.state.engine
    try:
        return await engine.retrieve(
            payload.question,
            top_k=payload.top_k,
            law_ids=payload.law_ids,
            levels=payload.levels,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Retrieval failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Retrieval failed. Check the API server logs.",
        ) from exc
