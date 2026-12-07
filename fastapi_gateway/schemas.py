from pydantic import BaseModel, Field
from typing import Literal


VALID_ZONES = Literal[
    "Centro",
    "Villa de Alvarez",
    "Residencial Esmeralda",
    "Lomas de Circunvalacion",
    "Zona Industrial"
]


class TelemetryInput(BaseModel):

    meter_id: str = Field(..., min_length=4, max_length=20)

    zone: VALID_ZONES

    voltage_v: float = Field(..., gt=50.0, lt=260.0)

    power_kw: float = Field(..., ge=0.0, le=500.0)

    ambient_temp_c: float = Field(..., ge=10.0, le=55.0)


class ConsumptionPredictInput(BaseModel):

    zone: VALID_ZONES

    power_kw: float = Field(..., gt=0.0, le=100.0)

    ambient_temp_c: float = Field(..., ge=10.0, le=55.0)