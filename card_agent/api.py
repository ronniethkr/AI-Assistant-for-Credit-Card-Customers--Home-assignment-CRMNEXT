"""FastAPI POST /ask (MASTER s5, s16: synchronous def endpoint).

customer_id comes from the X-Customer-Id header (the authenticated session in a
real deployment; a forgeable header here, documented in docs/security.md). It is
NEVER read from the question or the model.

    uvicorn card_agent.api:create_app --factory --port 8000
"""
from __future__ import annotations

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from card_agent.pipeline import Orchestrator


class AskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str


def create_app(orchestrator: Orchestrator | None = None) -> FastAPI:
    if orchestrator is None:
        from card_agent.runtime import runtime_from_env  # composition root only when served
        orchestrator = runtime_from_env().orchestrator
    app = FastAPI(title="Grounded Card Service Agent", docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(RequestValidationError)
    def _invalid(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        # Generic 422: never echo the submitted body (it may contain PII).
        return JSONResponse(status_code=422, content={"error": "invalid_request"})

    @app.post("/ask")
    def ask(body: AskBody, x_customer_id: str | None = Header(default=None)) -> JSONResponse:
        if not x_customer_id:
            return JSONResponse(status_code=401, content={"error": "missing X-Customer-Id"})
        response = orchestrator.handle(x_customer_id, body.question)
        return JSONResponse(status_code=200, content=response.model_dump(mode="json"))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
