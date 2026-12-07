from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from schemas import TelemetryInput, ConsumptionPredictInput


app = FastAPI(title="SmartGrid Colima MOCK API")


# Configuración de CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/")
def home():
    return {
        "project": "SmartGrid Colima",
        "message": "Bienvenido a SmartGrid Colima MOCK API",
        "status": "ONLINE",
        "docs": "/docs"
    }

# Endpoint 1: Estado del clúster
@app.get("/api/v1/cluster/status")
def status():
    return {
        "project": "SmartGrid Colima",
        "spark_master": "MOCK",
        "alive_workers": 3,
        "active_cores": 6,
        "cached_iot_records": 5000000,
        "status": "ONLINE"
    }


# Endpoint 2: Resumen de las zonas
@app.get("/api/v1/zones/summary")
def zones():
    return [
        {
            "zone": "Zona Industrial",
            "readings_count": 1000000,
            "avg_voltage_v": 119.2,
            "peak_power_kw": 19.9,
            "avg_power_kw": 11.4,
            "anomaly_count": 142000
        },
        {
            "zone": "Centro",
            "readings_count": 1000000,
            "avg_voltage_v": 118.5,
            "peak_power_kw": 19.8,
            "avg_power_kw": 10.6,
            "anomaly_count": 151000
        }
    ]


# Endpoint 3: Predicción de consumo
@app.post("/api/v1/predict/consumption")
def predict(payload: ConsumptionPredictInput):

    kwh = round(
        (payload.power_kw * 180) +
        ((payload.ambient_temp_c - 22) * 25),
        2
    )

    return {
        "zone": payload.zone,
        "predicted_monthly_kwh": kwh,
        "dac_tariff_risk": kwh > 2500,
        "overload_probability": min(
            round(payload.power_kw / 20.0, 2),
            0.99
        )
    }


# Endpoint 4: Recepción de telemetría
@app.post("/api/v1/telemetry/ingest")
def ingest(payload: TelemetryInput):

    anomaly = (
        payload.voltage_v < 108.0 or
        payload.voltage_v > 132.0 or
        payload.power_kw > 15.0
    )

    return {
        "accepted": True,
        "meter_id": payload.meter_id,
        "anomaly_detected": anomaly,
        "alert_message":
            "CRITICAL TRANSFORMER LOAD / VOLTAGE ANOMALY"
            if anomaly else "NORMAL OPERATION"
    }