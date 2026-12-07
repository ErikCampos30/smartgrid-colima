import os
import json

from pathlib import Path
from datetime import datetime
from urllib.request import urlopen
from threading import Lock
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel

from schemas import TelemetryInput, ConsumptionPredictInput


# 1. Configuracion

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

SPARK_MASTER = os.getenv("SPARK_MASTER")
MASTER_IP = os.getenv("MASTER_IP")
DRIVER_IP = os.getenv("DRIVER_IP", MASTER_IP)
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "Z:")

PARQUET_PATH = f"{OUTPUT_DIR}/data/smartgrid_colima.parquet"

MODEL_PATH = f"{OUTPUT_DIR}/models/consumption_lr_model"

anomaly_audit_log = []
anomaly_lock = Lock()


# 2. SparkSession persistente

@asynccontextmanager
async def lifespan(app: FastAPI):

    spark = SparkSession.builder \
        .appName("SmartGrid_Colima_Production_API") \
        .master(SPARK_MASTER) \
        .config("spark.driver.host", DRIVER_IP) \
        .config("spark.driver.bindAddress", DRIVER_IP) \
        .config("spark.executor.memory", "1500m") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    try:
        print("Cargando dataset Parquet...")

        df_iot = spark.read.parquet(PARQUET_PATH).cache()

        cached_count = df_iot.count()

        print(f"Registros cargados: {cached_count:,}")

        print("Cargando modelo MLlib...")

        ml_model = PipelineModel.load(MODEL_PATH)

        app.state.spark = spark
        app.state.df_iot = df_iot
        app.state.cached_count = cached_count
        app.state.ml_model = ml_model

        print("SmartGrid Colima API lista")

        yield

    finally:
        spark.stop()


# 3. Crear aplicacion FastAPI

app = FastAPI(
    title="SmartGrid Colima Distributed BI API",
    version="1.0.0",
    lifespan=lifespan
)


# 4. Configuracion CORS

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# 5. Estado real del cluster

@app.get("/api/v1/cluster/status")
def get_cluster_status():

    try:
        url = f"http://{MASTER_IP}:8080/json/"

        with urlopen(url, timeout=5) as response:
            cluster = json.load(response)

        return {
            "project": "SmartGrid Colima",
            "spark_master": SPARK_MASTER,
            "alive_workers": cluster["aliveworkers"],
            "active_cores": cluster["cores"],
            "cached_iot_records": app.state.cached_count,
            "status": "ONLINE"
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="No fue posible consultar el Master de Spark"
        )


# 6. Resumen de las zonas

@app.get("/api/v1/zones/summary")
def get_zones_summary():

    df_iot = app.state.df_iot

    summary_df = df_iot.groupBy("zone").agg(

        F.count("meter_id").alias("readings_count"),

        F.round(
            F.avg("voltage_v"), 2
        ).alias("avg_voltage_v"),

        F.round(
            F.max("power_kw"), 2
        ).alias("peak_power_kw"),

        F.round(
            F.avg("power_kw"), 2
        ).alias("avg_power_kw"),

        F.sum(
            F.when(
                (F.col("voltage_v") < 108.0) |
                (F.col("voltage_v") > 132.0),
                1
            ).otherwise(0)
        ).alias("anomaly_count")

    ).orderBy(F.desc("avg_power_kw"))

    return [
        row.asDict()
        for row in summary_df.collect()
    ]


# 7. Prediccion de consumo con MLlib

@app.post("/api/v1/predict/consumption")
def predict_consumption(payload: ConsumptionPredictInput):

    spark = app.state.spark
    ml_model = app.state.ml_model

    input_df = spark.createDataFrame(
        [
            (
                payload.zone,
                payload.power_kw,
                payload.ambient_temp_c
            )
        ],
        [
            "zone",
            "power_kw",
            "ambient_temp_c"
        ]
    )

    prediction_df = ml_model.transform(input_df)

    result = prediction_df.select("prediction").first()

    kwh = round(max(0.0, float(result["prediction"])), 2)

    overload = min(
        round(payload.power_kw / 20.0, 2),
        0.99
    )

    return {
        "zone": payload.zone,
        "predicted_monthly_kwh": kwh,
        "dac_tariff_risk": kwh > 2500,
        "overload_probability": overload
    }


# 8. Recepcion de telemetria

@app.post("/api/v1/telemetry/ingest")
def ingest_telemetry(payload: TelemetryInput):

    anomaly = (
        payload.voltage_v < 108.0 or
        payload.voltage_v > 132.0 or
        payload.power_kw > 15.0
    )

    alert_message = (
        "CRITICAL TRANSFORMER LOAD / VOLTAGE ANOMALY"
        if anomaly else "NORMAL OPERATION"
    )

    if anomaly:

        alert = {
            "timestamp": datetime.now().isoformat(),
            "meter_id": payload.meter_id,
            "zone": payload.zone,
            "voltage_v": payload.voltage_v,
            "power_kw": payload.power_kw,
            "ambient_temp_c": payload.ambient_temp_c,
            "alert_message": alert_message
        }

        with anomaly_lock:
            anomaly_audit_log.append(alert)

            if len(anomaly_audit_log) > 100:
                anomaly_audit_log.pop(0)

    return {
        "accepted": True,
        "meter_id": payload.meter_id,
        "anomaly_detected": anomaly,
        "alert_message": alert_message
    }


# 9. Historial de anomalias recientes

@app.get("/api/v1/anomalies/recent")
def get_recent_anomalies():

    with anomaly_lock:
        return list(reversed(anomaly_audit_log))