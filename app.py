from __future__ import annotations

import os
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from model_runtime import ModelRuntime


class ClassificationInput(BaseModel):
    mes_num: int = Field(ge=1, le=12)
    dia_semana_num: int = Field(ge=1, le=7)
    hora_decimal: float = Field(ge=0, lt=24)
    es_fin_semana: int = Field(ge=0, le=1)
    tipo_pedido: str = Field(min_length=1, max_length=80)
    cantidad_items: int = Field(ge=1, le=200)
    zona_entrega: str = Field(min_length=1, max_length=150)
    carga_trabajo: int = Field(ge=0, le=500)


class RegressionInput(BaseModel):
    mes_num: int = Field(ge=1, le=12)
    dia_semana_num: int = Field(ge=1, le=7)
    es_fin_semana: int = Field(ge=0, le=1)
    pizzas_dia_anterior: float = Field(ge=0)
    pizzas_hace_7_dias: float = Field(ge=0)
    promedio_7_dias: float = Field(ge=0)


class RecommendationInput(BaseModel):
    productos_carrito: list[str] = Field(min_length=1, max_length=50)
    maximo: int = Field(default=5, ge=1, le=10)


def require_token(
    x_ml_token: str | None = Header(default=None),
) -> None:
    expected = os.getenv("ML_SERVICE_TOKEN", "").strip()

    if expected and x_ml_token != expected:
        raise HTTPException(
            status_code=401,
            detail="Token del servicio ML inválido.",
        )


runtime = ModelRuntime()

app = FastAPI(
    title="Pizza Mya ML Service",
    version=runtime.version,
    description=(
        "Servicio que carga los artefactos reales generados por "
        "las libretas de Pizza Mya."
    ),
)


@app.on_event("startup")
def startup() -> None:
    runtime.load_all()


@app.get("/health")
def health() -> dict[str, Any]:
    return runtime.health()


@app.get("/metadata", dependencies=[Depends(require_token)])
def metadata() -> dict[str, Any]:
    return runtime.metadata()


@app.post(
    "/predict/classification",
    dependencies=[Depends(require_token)],
)
def predict_classification(
    payload: ClassificationInput,
) -> dict[str, Any]:
    return runtime.predict_classification(
        payload.model_dump()
    )


@app.post(
    "/predict/regression",
    dependencies=[Depends(require_token)],
)
def predict_regression(
    payload: RegressionInput,
) -> dict[str, Any]:
    return runtime.predict_regression(
        payload.model_dump()
    )


@app.post(
    "/recommend",
    dependencies=[Depends(require_token)],
)
def recommend(
    payload: RecommendationInput,
) -> dict[str, Any]:
    return runtime.recommend(
        payload.productos_carrito,
        payload.maximo,
    )
