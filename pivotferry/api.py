"""Local, single-process HTTP adapter for simulation clients."""

from dataclasses import asdict
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .session import Backpressure, BadSequence, Sessions, UnknownSession

Index = Annotated[int, Field(strict=True, ge=0, lt=2**31)]


class Open(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: Index


class Frame(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tick: Index
    state: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]


def app_for(sessions: Sessions) -> FastAPI:
    app = FastAPI(title="PivotFerry simulation control", version="1")

    def busy(error: Exception) -> HTTPException:
        return HTTPException(429, str(error), headers={"Retry-After": "1"})

    @app.get("/health")
    def health():
        return sessions.stats()

    @app.post("/v1/episodes", status_code=201)
    def create(payload: Open):
        try:
            return {"id": sessions.create(payload.seed), "next": 0}
        except Backpressure as error:
            raise busy(error) from error

    @app.post("/v1/episodes/{key}/step")
    def step(key: str, payload: Frame):
        try:
            return asdict(sessions.step(key, payload.tick, np.array(payload.state)))
        except UnknownSession as error:
            raise HTTPException(404, "unknown or expired episode") from error
        except BadSequence as error:
            raise HTTPException(409, str(error)) from error
        except Backpressure as error:
            raise busy(error) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except FloatingPointError as error:
            raise HTTPException(503, "policy rejected frame; episode unchanged") from error

    @app.delete("/v1/episodes/{key}", status_code=204)
    def close(key: str):
        try:
            sessions.close(key)
            return Response(status_code=204)
        except Backpressure as error:
            raise busy(error) from error

    return app
